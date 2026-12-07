# LittleBit kernels: derived from SamsungLabs/LittleBit (CC BY-NC 4.0) through
# the littlebit-mlx port. They are not covered by this project's MIT license.

"""Metal kernels for LittleBit layers: matmuls on 1-bit packed sign matrices.

Packed format: uint32 words, 32 columns per word, least significant bit
first, bit 1 means -1 and bit 0 means +1.
"""

import mlx.core as mx

__all__ = [
    "MAX_GEMV_ROWS",
    "binary_gemv",
    "binary_gemv_sum",
    "binary_gemm",
]

# Above this row count, the tiled GEMM is faster than the GEMVs.
MAX_GEMV_ROWS = 8

_UNROLL_HEADER = """
#define UNROLL _Pragma("clang loop unroll(full)")
"""

# One SIMD group computes one output row for all rows of x.
_GEMV_SOURCE = r"""
    const uint n = thread_position_in_grid.x / 32;
    const uint lane = thread_position_in_grid.x % 32;
    const uint g = thread_position_in_grid.y;
    if (n >= N) {
        return;
    }

    float acc[M];
    UNROLL for (int m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }

    const device uint* wrow = w + ((size_t)g * N + n) * KW;
    const device T* xg = x + (size_t)g * M * K;

    uint wi = 0;
    // Main loop: four words per step, all fully inside K.
    for (; (wi + 4) * 32 <= K; wi += 4) {
        uint b0 = wrow[wi], b1 = wrow[wi + 1], b2 = wrow[wi + 2], b3 = wrow[wi + 3];
        float s0 = ((b0 >> lane) & 1u) ? -1.0f : 1.0f;
        float s1 = ((b1 >> lane) & 1u) ? -1.0f : 1.0f;
        float s2 = ((b2 >> lane) & 1u) ? -1.0f : 1.0f;
        float s3 = ((b3 >> lane) & 1u) ? -1.0f : 1.0f;
        uint k = wi * 32 + lane;
        UNROLL for (int m = 0; m < M; ++m) {
            const device T* xm = xg + (size_t)m * K + k;
            acc[m] += s0 * float(xm[0]) + s1 * float(xm[32]) + s2 * float(xm[64]) + s3 * float(xm[96]);
        }
    }
    // Tail: remaining words, last one possibly partial.
    for (; wi < KW; ++wi) {
        uint k = wi * 32 + lane;
        if (k < K) {
            float s = ((wrow[wi] >> lane) & 1u) ? -1.0f : 1.0f;
            UNROLL for (int m = 0; m < M; ++m) {
                acc[m] += s * float(xg[(size_t)m * K + k]);
            }
        }
    }

    UNROLL for (int m = 0; m < M; ++m) {
        float r = simd_sum(acc[m]);
        if (lane == 0) {
            out[((size_t)g * M + m) * N + n] = r;
        }
    }
"""

# One SIMD group computes one output row for all branches, applies the
# per-branch scale and sums the branches.
_GEMV_SUM_SOURCE = r"""
    const uint n = thread_position_in_grid.x / 32;
    const uint lane = thread_position_in_grid.x % 32;
    if (n >= N) {
        return;
    }

    float total[M];
    UNROLL for (int m = 0; m < M; ++m) {
        total[m] = 0.0f;
    }

    UNROLL for (uint g = 0; g < G; ++g) {
        const device uint* wrow = w + ((size_t)g * N + n) * KW;
        const device T* xg = x + (size_t)g * M * K;

        float acc[M];
        UNROLL for (int m = 0; m < M; ++m) {
            acc[m] = 0.0f;
        }
        uint wi = 0;
        for (; (wi + 4) * 32 <= K; wi += 4) {
            uint b0 = wrow[wi], b1 = wrow[wi + 1], b2 = wrow[wi + 2], b3 = wrow[wi + 3];
            float s0 = ((b0 >> lane) & 1u) ? -1.0f : 1.0f;
            float s1 = ((b1 >> lane) & 1u) ? -1.0f : 1.0f;
            float s2 = ((b2 >> lane) & 1u) ? -1.0f : 1.0f;
            float s3 = ((b3 >> lane) & 1u) ? -1.0f : 1.0f;
            uint k = wi * 32 + lane;
            UNROLL for (int m = 0; m < M; ++m) {
                const device T* xm = xg + (size_t)m * K + k;
                acc[m] += s0 * float(xm[0]) + s1 * float(xm[32]) + s2 * float(xm[64]) + s3 * float(xm[96]);
            }
        }
        for (; wi < KW; ++wi) {
            uint k = wi * 32 + lane;
            if (k < K) {
                float s = ((wrow[wi] >> lane) & 1u) ? -1.0f : 1.0f;
                UNROLL for (int m = 0; m < M; ++m) {
                    acc[m] += s * float(xg[(size_t)m * K + k]);
                }
            }
        }
        const float sc = float(wscale[(size_t)g * N + n]);
        UNROLL for (int m = 0; m < M; ++m) {
            total[m] += simd_sum(acc[m]) * sc;
        }
    }

    if (lane == 0) {
        UNROLL for (int m = 0; m < M; ++m) {
            out[(size_t)m * N + n] = total[m];
        }
    }
"""

_GEMM_HEADER = """
#include <metal_simdgroup_matrix>
#define UNROLL _Pragma("clang loop unroll(full)")
"""

# 64x64 output tile per threadgroup on simdgroup_matrix units. Each packed
# word is unpacked once into threadgroup memory for all rows of the tile.
_GEMM_SOURCE = r"""
    constexpr int BM = 64, BN = 64, BK = BKT;        // BK divides 32: a word spans 32/BK steps
    constexpr int LDX = BK + 8;                      // Xs: [BM][BK], row-major; rows 16-byte aligned
    constexpr int LDW = BN + 4;                      // Ws: [BK][BN], k-major (B frags, no transpose)
    threadgroup T Xs[BM * LDX];
    threadgroup T Ws[BK * LDW];
    threadgroup float Os[4 * 64];                    // output staging, one 8x8 per SIMD group

    const uint M = params[0];
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;  // 0..3
    const uint sg_m = sg / 2, sg_n = sg % 2;
    const uint n0 = threadgroup_position_in_grid.x * BN;
    const uint m0 = threadgroup_position_in_grid.y * BM;
    const uint gz = threadgroup_position_in_grid.z;
    const uint g_begin = SUMG ? 0 : gz, g_end = SUMG ? G : gz + 1;

    // weight-tile role: column n0 + wr, BK/2 bits of the current word slice
    const uint wr = tid % BN, wh = tid / BN;          // wh in 0..1
    constexpr uint WB = BK / 2;
    const bool w_row_ok = (n0 + wr) < N;
    // x-tile role (scalar path): 128/BK rows per pass, BK consecutive k per row
    const uint xc = tid % BK, xr = tid / BK;
    constexpr uint XR = 128 / BK;

    simdgroup_matrix<float, 8, 8> acc[4][4];
    UNROLL for (int i = 0; i < 4; ++i)
        UNROLL for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = g_begin; g < g_end; ++g) {
        auto xg = x + (XSHARED ? 0 : (size_t)g * M * K);   // auto: MLX may pass small inputs as constant
        auto xs = xscale + (size_t)g * K;
        auto wrow = w + ((size_t)g * N + n0 + wr) * KW;
        const float wsc = w_row_ok ? float(wscale[(size_t)g * N + n0 + wr]) : 0.0f;

        const uint steps = (K + BK - 1) / BK;
        for (uint st = 0; st < steps; ++st) {
            const uint k0 = st * BK;
            const uint wi = k0 / 32, boff = k0 % 32;
            if (VEC) {
                // 16-byte vector loads: each thread copies VW consecutive elements of one row
                constexpr uint VW = 16 / sizeof(T);
                constexpr uint PER_ROW = BK / VW;
                for (uint e = tid; e < BM * PER_ROW; e += 128) {
                    uint r = e / PER_ROW, c = (e % PER_ROW) * VW;
                    uint m = m0 + r;
                    uint4 v = uint4(0);
                    thread T* vt = (thread T*)&v;
                    if (m < M && k0 + c + VW <= K) {
                        v = *(const device uint4*)(&xg[(size_t)m * K + k0 + c]);
                    } else if (m < M) {
                        for (uint q = 0; q < VW; ++q)
                            vt[q] = (k0 + c + q < K) ? xg[(size_t)m * K + k0 + c + q] : T(0);
                    }
                    if (HAS_XSCALE) {
                        for (uint q = 0; q < VW; ++q)
                            if (k0 + c + q < K) vt[q] = T(float(vt[q]) * float(xs[k0 + c + q]));
                    }
                    *(threadgroup uint4*)(&Xs[r * LDX + c]) = v;
                }
            } else {
                const uint k = k0 + xc;
                const float sk = (HAS_XSCALE && k < K) ? float(xs[k]) : 1.0f;
                for (uint r = xr; r < BM; r += XR) {
                    uint m = m0 + r;
                    T v = (m < M && k < K) ? xg[(size_t)m * K + k] : T(0);
                    Xs[r * LDX + xc] = HAS_XSCALE ? T(float(v) * sk) : v;
                }
            }
            {
                uint bits = w_row_ok ? wrow[wi] : 0u;
                UNROLL for (uint b = 0; b < WB; ++b) {
                    uint c = wh * WB + b;
                    bool valid = w_row_ok && (k0 + c < K);
                    // consecutive threads -> consecutive n: conflict-free stores
                    Ws[c * LDW + wr] = valid ? T(((bits >> (boff + c)) & 1u) ? -wsc : wsc) : T(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            UNROLL for (uint kk = 0; kk < BK; kk += 8) {
                simdgroup_matrix<T, 8, 8> a[4], bm[4];
                UNROLL for (int i = 0; i < 4; ++i)
                    simdgroup_load(a[i], &Xs[(sg_m * 32 + i * 8) * LDX + kk], LDX);
                UNROLL for (int j = 0; j < 4; ++j)
                    simdgroup_load(bm[j], &Ws[kk * LDW + sg_n * 32 + j * 8], LDW);
                UNROLL for (int i = 0; i < 4; ++i)
                    UNROLL for (int j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Epilogue: stage each fragment in fp32, convert to OT, bounds-checked writes.
    device OT* og = out + (SUMG ? 0 : (size_t)gz * M * N);
    threadgroup float* stage = &Os[sg * 64];
    const uint lane = thread_index_in_simdgroup;
    UNROLL for (int i = 0; i < 4; ++i) {
        UNROLL for (int j = 0; j < 4; ++j) {
            uint mr = m0 + sg_m * 32 + i * 8, nc = n0 + sg_n * 32 + j * 8;
            simdgroup_store(acc[i][j], stage, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint e = lane; e < 64; e += 32) {
                uint rr = mr + e / 8, cc = nc + e % 8;
                if (rr < M && cc < N) og[(size_t)rr * N + cc] = OT(stage[e]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_kernels = {}


def _kernel(name, inputs, source, header):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=["out"],
            source=source,
            header=header,
        )
    return _kernels[name]


def binary_gemv(x: mx.array, w: mx.array, k: int) -> mx.array:
    """x (G, M, K) times sign matrices w (G, N, ceil(K/32)) -> (G, M, N) float32."""
    G, M, K = x.shape
    Gw, N, KW = w.shape
    if K != k or Gw != G or KW != (K + 31) // 32 or M > MAX_GEMV_ROWS:
        raise ValueError(f"Bad shapes for binary_gemv: x {x.shape}, w {w.shape}")
    kernel = _kernel("littlebit_gemv", ["x", "w"], _GEMV_SOURCE, _UNROLL_HEADER)
    return kernel(
        inputs=[x, w],
        template=[("T", x.dtype), ("M", M), ("N", N), ("K", K), ("KW", KW)],
        grid=(32 * N, G, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(G, M, N)],
        output_dtypes=[mx.float32],
    )[0]


def binary_gemv_sum(
    x: mx.array, w: mx.array, k: int, scale: mx.array
) -> mx.array:
    """sum over g of (x[g] @ sign(w[g])^T) * scale[g] -> (M, N) float32."""
    G, M, K = x.shape
    Gw, N, KW = w.shape
    if (
        K != k
        or Gw != G
        or KW != (K + 31) // 32
        or M > MAX_GEMV_ROWS
        or scale.shape != (G, N)
    ):
        raise ValueError(
            f"Bad shapes for binary_gemv_sum: x {x.shape}, w {w.shape}, "
            f"scale {scale.shape}"
        )
    kernel = _kernel(
        "littlebit_gemv_sum", ["x", "w", "wscale"], _GEMV_SUM_SOURCE, _UNROLL_HEADER
    )
    return kernel(
        inputs=[x, w, scale],
        template=[("T", x.dtype), ("M", M), ("N", N), ("K", K), ("KW", KW), ("G", G)],
        grid=(32 * N, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float32],
    )[0]


def binary_gemm(
    x: mx.array,
    w: mx.array,
    k: int,
    in_scale: mx.array = None,
    out_scale: mx.array = None,
    sum_branches: bool = False,
    out_dtype=mx.float32,
) -> mx.array:
    """out[g, m, n] = out_scale[g, n] * sum_k x[g, m, k] * in_scale[g, k] * S[g, n, k].

    x is (G, M, K), or (M, K) for all branches. With sum_branches the result
    is (M, N), else (G, M, N).
    """
    shared = x.ndim == 2
    M, K = x.shape[-2:]
    G, N, KW = w.shape
    if K != k or KW != (K + 31) // 32 or (not shared and x.shape[0] != G):
        raise ValueError(f"Bad shapes for binary_gemm: x {x.shape}, w {w.shape}")
    has_in_scale = in_scale is not None
    if in_scale is None:
        in_scale = mx.zeros((G, 1), dtype=x.dtype)
    if out_scale is None:
        out_scale = mx.ones((G, N), dtype=mx.float32)
    bk = 32
    kernel = _kernel(
        "littlebit_gemm",
        ["x", "w", "xscale", "wscale", "params"],
        _GEMM_SOURCE,
        _GEMM_HEADER,
    )
    return kernel(
        # M is an input, so prompts of any length use one compiled kernel.
        inputs=[x, w, in_scale.astype(x.dtype), out_scale, mx.array([M], dtype=mx.uint32)],
        template=[
            ("T", x.dtype),
            ("OT", out_dtype),
            ("N", N),
            ("K", K),
            ("KW", KW),
            ("G", G),
            ("BKT", bk),
            ("VEC", (K * x.dtype.size) % 16 == 0 and (bk * x.dtype.size) % 16 == 0),
            ("XSHARED", shared),
            ("SUMG", sum_branches),
            ("HAS_XSCALE", has_in_scale),
        ],
        grid=((N + 63) // 64 * 128, (M + 63) // 64, 1 if sum_branches else G),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N) if sum_branches else (G, M, N)],
        output_dtypes=[out_dtype],
    )[0]
