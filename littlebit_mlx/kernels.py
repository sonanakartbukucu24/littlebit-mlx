"""Metal kernel for LittleBit's binary matmuls.

Replaces the dense CUDA/cuBLAS matmuls of the PyTorch implementation for the
small-batch (decode) case, reading the 1-bit packed factors directly instead of
materialising them as fp16/bf16 matrices.

    out[g, m, n] = sum_k x[g, m, k] * S[g, n, k]      S in {-1, +1}, bit 1 -> -1

One SIMD group (32 lanes) computes one output row n for all M inputs. Every
lane takes one bit of each 32-bit word, so x is read coalesced, and the 32
partial sums are reduced with simd_sum. Accumulation is float32, which also
removes the fp16 overflow problem the PyTorch code works around with
power-of-two rescaling.
"""

import mlx.core as mx

MAX_M = 8  # largest row count handled by the kernel; above it the dense path is faster

# Full unrolling keeps acc[] / total[] in registers; without it they spill.
_UNROLL_HEADER = """
#define UNROLL _Pragma("clang loop unroll(full)")
"""

_SOURCE = r"""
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

_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="littlebit_binary_matmul",
            input_names=["x", "w"],
            output_names=["out"],
            source=_SOURCE,
            header=_UNROLL_HEADER,
        )
    return _KERNEL


def binary_matmul(x: mx.array, w_packed: mx.array, k: int) -> mx.array:
    """x: (G, M, K) float, w_packed: (G, N, ceil(K/32)) uint32 -> (G, M, N) float32."""
    G, M, K = x.shape
    if K != k:
        raise ValueError(f"x has {K} columns, packed weight expects {k}")
    if M > MAX_M:
        raise ValueError(f"binary_matmul handles at most {MAX_M} rows, got {M}")
    Gw, N, KW = w_packed.shape
    if Gw != G or KW != (K + 31) // 32:
        raise ValueError(f"shape mismatch: x {x.shape}, w {w_packed.shape}")
    (out,) = _kernel()(
        inputs=[x, w_packed],
        template=[("T", x.dtype), ("M", M), ("N", N), ("K", K), ("KW", KW)],
        grid=(32 * N, G, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(G, M, N)],
        output_dtypes=[mx.float32],
    )
    return out


# ---------------------------------------------------------------------------
# Decode stage 2: all branches of a row in one SIMD group
#
# Stage 2 multiplies by U, whose inner dimension is the LittleBit rank (a few
# hundred), so each output row is only 7-26 packed words. With one SIMD group
# per (branch, row), as binary_matmul does, every group does very little work
# and the fixed per-group costs dominate. Here one SIMD group walks the G
# branches of its row and applies the per-branch scale u1 itself, so the
# branch sum and the scale need no separate passes either.
#
#     out[m, n] = sum_g wscale[g, n] * sum_k x[g, m, k] * S[g, n, k]
#
# On Qwen3-8B shapes this stage is 15-20% faster than binary_matmul + scale +
# sum. Idea from Om1f's mlx-littlebit (mlx_littlebit.kernels.binary_matmul_sum).
# ---------------------------------------------------------------------------

_SUM_SOURCE = r"""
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

_SUM_KERNEL = None


def _sum_kernel():
    global _SUM_KERNEL
    if _SUM_KERNEL is None:
        _SUM_KERNEL = mx.fast.metal_kernel(
            name="littlebit_binary_matmul_sum",
            input_names=["x", "w", "wscale"],
            output_names=["out"],
            source=_SUM_SOURCE,
            header=_UNROLL_HEADER,
        )
    return _SUM_KERNEL


def binary_matmul_sum(x: mx.array, w_packed: mx.array, k: int, wscale: mx.array) -> mx.array:
    """sum_g (x[g] @ S[g]^T) * wscale[g]: x (G, M, K), w_packed (G, N, ceil(K/32)), wscale (G, N) -> (M, N) float32."""
    G, M, K = x.shape
    if K != k:
        raise ValueError(f"x has {K} columns, packed weight expects {k}")
    if M > MAX_M:
        raise ValueError(f"binary_matmul_sum handles at most {MAX_M} rows, got {M}")
    Gw, N, KW = w_packed.shape
    if Gw != G or KW != (K + 31) // 32 or wscale.shape != (G, N):
        raise ValueError(f"shape mismatch: x {x.shape}, w {w_packed.shape}, wscale {wscale.shape}")
    (out,) = _sum_kernel()(
        inputs=[x, w_packed, wscale],
        template=[("T", x.dtype), ("M", M), ("N", N), ("K", K), ("KW", KW), ("G", G)],
        grid=(32 * N, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float32],
    )
    return out


# ---------------------------------------------------------------------------
# Tiled, fused kernel for many rows (prefill)
#
# The SIMD-group kernel above reads x once per output row, which only pays off
# for a handful of tokens. For prefill this tiled GEMM computes a 64x64 output
# tile per threadgroup: each packed 32-bit word is unpacked once into
# threadgroup memory and reused by all 64 tokens of the tile, and the products
# run on the GPU's 8x8 simdgroup matrix units (bf16/fp16 inputs, fp32
# accumulation). No dense copy of the weights is ever written to device memory.
#
# LittleBit's scales are fused in, so a layer is two kernel launches and no
# elementwise passes over fp32 intermediates:
#   * xscale[g, k] multiplies x as it is loaded (v2),
#   * wscale[g, n] multiplies the unpacked +-1 of output column n (v1*u2, u1),
#   * SUMG adds the main and residual branches in the same accumulator.
#
# Threadgroup: 4 SIMD groups in a 2x2 layout, each computing 32x32 of the tile
# as 4x4 fragments of 8x8. K advances BK columns per step.
# ---------------------------------------------------------------------------

TILED_BM, TILED_BN, TILED_BK = 64, 64, 32

_TILED_HEADER = """
#include <metal_simdgroup_matrix>
#define UNROLL _Pragma("clang loop unroll(full)")
"""

_TILED_SOURCE = r"""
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

_TILED_KERNEL = None


def _tiled_kernel():
    global _TILED_KERNEL
    if _TILED_KERNEL is None:
        _TILED_KERNEL = mx.fast.metal_kernel(
            name="littlebit_binary_gemm_tiled",
            input_names=["x", "w", "xscale", "wscale", "params"],
            output_names=["out"],
            source=_TILED_SOURCE,
            header=_TILED_HEADER,
        )
    return _TILED_KERNEL


def binary_matmul_tiled(
    x: mx.array,
    w_packed: mx.array,
    k: int,
    xscale: mx.array | None = None,
    wscale: mx.array | None = None,
    sum_branches: bool = False,
    out_dtype=mx.float32,
    bk: int = TILED_BK,
) -> mx.array:
    """Fused binary GEMM for any number of rows.

    x:        (G, M, K) or (M, K) shared by all branches, float type T
    w_packed: (G, N, ceil(K/32)) uint32, bit 1 -> -1
    xscale:   (G, K) or None    multiplies x[..., k]
    wscale:   (G, N) or None    multiplies output column n
    returns   (G, M, N), or (M, N) summed over branches if sum_branches
              out[g, m, n] = wscale[g, n] * sum_k x[g, m, k] * xscale[g, k] * S[g, n, k]
    """
    shared = x.ndim == 2
    M, K = x.shape[-2:]
    if K != k:
        raise ValueError(f"x has {K} columns, packed weight expects {k}")
    G, N, KW = w_packed.shape
    if KW != (K + 31) // 32 or (not shared and x.shape[0] != G):
        raise ValueError(f"shape mismatch: x {x.shape}, w {w_packed.shape}")
    has_xscale = xscale is not None
    if xscale is None:
        xscale = mx.zeros((G, 1), dtype=x.dtype)  # unused placeholder
    if wscale is None:
        wscale = mx.ones((G, N), dtype=mx.float32)
    tn = (N + TILED_BN - 1) // TILED_BN
    tm = (M + TILED_BM - 1) // TILED_BM
    (out,) = _tiled_kernel()(
        # M is a runtime input so varying prompt lengths reuse one compiled kernel.
        inputs=[x, w_packed, xscale.astype(x.dtype), wscale, mx.array([M], dtype=mx.uint32)],
        template=[
            ("T", x.dtype), ("OT", out_dtype), ("N", N), ("K", K), ("KW", KW), ("G", G), ("BKT", bk),
            # vector loads need every row start 16-byte aligned
            ("VEC", (K * x.dtype.size) % 16 == 0 and (bk * x.dtype.size) % 16 == 0),
            ("XSHARED", shared), ("SUMG", sum_branches), ("HAS_XSCALE", has_xscale),
        ],
        grid=(tn * 128, tm, 1 if sum_branches else G),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N) if sum_branches else (G, M, N)],
        output_dtypes=[out_dtype],
    )
    return out
