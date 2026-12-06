"""Metal kernels for LittleBit binary matmuls.

Two execution paths, both reading the 1-bit packed factors directly (no dense
copy of the weights is ever materialised):

* :func:`binary_matmul` -- SIMD-group GEMV for the decode case (``M <= MAX_M``).
  One SIMD group computes one output row ``n`` for all ``M`` input tokens in
  parallel, so the grid has ``N * G`` threadgroups instead of squeezing the
  whole layer into one threadgroup.
* :func:`binary_matmul_tiled` -- tiled GEMM for prefill (many rows). Each
  threadgroup computes a 64x64 output tile with the GPU's 8x8 simdgroup matrix
  units; packed words are unpacked once into threadgroup memory and reused by
  all tokens of the tile. The LittleBit scales (``v2`` on the input,
  ``v1*u2`` / ``u1`` on the intermediate/output) and the main+residual branch
  sum are fused into the two launches.

The tiled-GEMM design follows the ``littlebit_mlx`` port
(https://github.com/SamsungLabs/LittleBit, CC BY-NC 4.0), which in
turn derives from Samsung Labs' LittleBit (CC BY-NC 4.0).
"""

import os

import mlx.core as mx

# Largest row count handled by the GEMV kernel; above it the tiled GEMM is
# faster (it reuses unpacked weights across tokens).
MAX_M = 8

# Threads per threadgroup for the decode GEMV pair (8 output rows per 256).
GEMV_THREADGROUP = int(os.environ.get("MLX_LITTLEBIT_GEMV_TG", "256"))

_SOURCE = r"""
    const uint n = thread_position_in_grid.x / 32;
    const uint lane = thread_position_in_grid.x % 32;
    const uint g = thread_position_in_grid.y;
    if (n >= N) {
        return;
    }

    float acc[M];
    for (int m = 0; m < M; ++m) {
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
        for (int m = 0; m < M; ++m) {
            const device T* xm = xg + (size_t)m * K + k;
            acc[m] += s0 * float(xm[0]) + s1 * float(xm[32]) + s2 * float(xm[64]) + s3 * float(xm[96]);
        }
    }
    // Tail: remaining words, last one possibly partial.
    for (; wi < KW; ++wi) {
        uint k = wi * 32 + lane;
        if (k < K) {
            float s = ((wrow[wi] >> lane) & 1u) ? -1.0f : 1.0f;
            for (int m = 0; m < M; ++m) {
                acc[m] += s * float(xg[(size_t)m * K + k]);
            }
        }
    }

    for (int m = 0; m < M; ++m) {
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
        )
    return _KERNEL


def binary_matmul(x: mx.array, w_packed: mx.array, k: int) -> mx.array:
    """``x @ S^T`` where ``S`` is a ``{-1,+1}`` matrix stored bit-packed.

    Args:
        x: ``(G, M, K)`` float activations, ``M <= MAX_M``.
        w_packed: ``(G, N, ceil(K/32))`` ``uint32`` words, bit 1 -> -1.
        k: Expected input dimension (``K``).

    Returns:
        ``(G, M, N)`` float32.
    """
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
# Fused-scale GEMV pair for decode
#
# The plain GEMV above still needs elementwise passes for ``h * (v1*u2)``,
# ``o * u1``, the branch sum and the bias -- ~5-6 launches per layer. These two
# variants fold those into the kernels, leaving three launches per layer
# (the input scale ``x * v2`` stays outside; fusing it into stage 1 repeats the
# multiply for every latent row and is measurably slower):
#   stage 1: h = x_scaled @ V^T * (v1*u2)              -> (G, M, S)
#   stage 2: y = sum_g (h_g @ U_g^T) * u1_g + bias     -> (M, N)
# ---------------------------------------------------------------------------

_GEMV_OUT_SOURCE = r"""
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
        const device T* xg = h + (size_t)g * M * K;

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
                acc[m] += s0 * float(xm[0]) + s1 * float(xm[32])
                        + s2 * float(xm[64]) + s3 * float(xm[96]);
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

        float wsc = float(wscale[(size_t)g * N + n]);
        UNROLL for (int m = 0; m < M; ++m) {
            total[m] += simd_sum(acc[m]) * wsc;
        }
    }

    if (HASBIAS) {
        float b = float(bias[n]);
        UNROLL for (int m = 0; m < M; ++m) {
            total[m] += b;
        }
    }
    UNROLL for (int m = 0; m < M; ++m) {
        if (lane == 0) {
            out[(size_t)m * N + n] = total[m];
        }
    }
"""

_GEMV_W_SOURCE = r"""
    const uint n = thread_position_in_grid.x / 32;
    const uint lane = thread_position_in_grid.x % 32;
    const uint g = thread_position_in_grid.y;
    if (n >= N) {
        return;
    }

    float acc[M];
    for (int m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }

    const device uint* wrow = w + ((size_t)g * N + n) * KW;
    const device T* xg = x + (size_t)g * M * K;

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
            acc[m] += s0 * float(xm[0]) + s1 * float(xm[32])
                    + s2 * float(xm[64]) + s3 * float(xm[96]);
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

    float wsc = float(wscale[(size_t)g * N + n]);
    UNROLL for (int m = 0; m < M; ++m) {
        float r = simd_sum(acc[m]) * wsc;
        if (lane == 0) {
            out[((size_t)g * M + m) * N + n] = r;
        }
    }
"""

_GEMV_HEADER = """
#define UNROLL _Pragma("clang loop unroll(full)")
"""

_GEMV_W_KERNEL = None
_GEMV_OUT_KERNEL = None


def _gemv_w_kernel():
    global _GEMV_W_KERNEL
    if _GEMV_W_KERNEL is None:
        _GEMV_W_KERNEL = mx.fast.metal_kernel(
            name="littlebit_gemv_wscale",
            input_names=["x", "w", "wscale"],
            output_names=["out"],
            source=_GEMV_W_SOURCE,
            header=_GEMV_HEADER,
        )
    return _GEMV_W_KERNEL


def binary_matmul_wscale(
    x: mx.array,
    w_packed: mx.array,
    k: int,
    wscale: mx.array,
) -> mx.array:
    """``x @ S^T * wscale`` for decode, with ``x`` already input-scaled.

    Args:
        x: ``(G, M, K)`` activations (already multiplied by ``v2``).
        w_packed: ``(G, N, ceil(K/32))`` ``uint32`` words.
        wscale: ``(G, N)`` output scale (``v1*u2``).

    Returns:
        ``(G, M, N)`` float32.
    """
    G, M, K = x.shape
    if K != k:
        raise ValueError(f"x has {K} columns, packed weight expects {k}")
    if M > MAX_M:
        raise ValueError(f"binary_matmul_wscale handles at most {MAX_M} rows, got {M}")
    G2, N, KW = w_packed.shape
    if G2 != G or KW != (K + 31) // 32:
        raise ValueError(f"shape mismatch: x {x.shape}, w {w_packed.shape}")
    (out,) = _gemv_w_kernel()(
        inputs=[x, w_packed, wscale],
        template=[("T", x.dtype), ("M", M), ("N", N), ("K", K), ("KW", KW), ("G", G)],
        grid=(32 * N, G, 1),
        threadgroup=(GEMV_THREADGROUP, 1, 1),
        output_shapes=[(G, M, N)],
        output_dtypes=[mx.float32],
    )
    return out


def _gemv_out_kernel():
    global _GEMV_OUT_KERNEL
    if _GEMV_OUT_KERNEL is None:
        _GEMV_OUT_KERNEL = mx.fast.metal_kernel(
            name="littlebit_gemv_out",
            input_names=["h", "w", "wscale", "bias"],
            output_names=["out"],
            source=_GEMV_OUT_SOURCE,
            header=_GEMV_HEADER,
        )
    return _GEMV_OUT_KERNEL


def binary_matmul_sum(
    h: mx.array,
    w_packed: mx.array,
    k: int,
    wscale: mx.array,
    bias: mx.array | None = None,
) -> mx.array:
    """``sum_g (h_g @ S_g^T) * wscale_g + bias`` for decode.

    Args:
        h: ``(G, M, K)`` intermediate activations.
        w_packed: ``(G, N, ceil(K/32))`` ``uint32`` words.
        wscale: ``(G, N)`` per-branch output scale (``u1``).
        bias: Optional ``(N,)`` bias.

    Returns:
        ``(M, N)`` float32.
    """
    G, M, K = h.shape
    if K != k:
        raise ValueError(f"h has {K} columns, packed weight expects {k}")
    if M > MAX_M:
        raise ValueError(f"binary_matmul_sum handles at most {MAX_M} rows, got {M}")
    G2, N, KW = w_packed.shape
    if G2 != G or KW != (K + 31) // 32:
        raise ValueError(f"shape mismatch: h {h.shape}, w {w_packed.shape}")
    has_bias = bias is not None
    (out,) = _gemv_out_kernel()(
        inputs=[h, w_packed, wscale, wscale if bias is None else bias],
        template=[
            ("T", h.dtype), ("M", M), ("N", N), ("K", K), ("KW", KW), ("G", G),
            ("HASBIAS", has_bias),
        ],
        grid=(32 * N, 1, 1),
        threadgroup=(GEMV_THREADGROUP, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float32],
    )
    return out


# ---------------------------------------------------------------------------
# Tiled, fused kernel for many rows (prefill)
#
# A 64x64 output tile per threadgroup, computed by 4 SIMD groups in a 2x2
# layout as 4x4 fragments of 8x8. K advances BK columns per step; each packed
# 32-bit word is unpacked once into threadgroup memory and reused across the
# 64 tokens of the tile. Scales and the branch sum are fused in, so a layer is
# two launches with no elementwise passes over fp32 intermediates.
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

    Args:
        x: ``(G, M, K)``, or ``(M, K)`` shared by all branches.
        w_packed: ``(G, N, ceil(K/32))`` ``uint32`` words, bit 1 -> -1.
        xscale: ``(G, K)`` multiplier for ``x[..., k]`` (``v2``), or ``None``.
        wscale: ``(G, N)`` multiplier for output column ``n``, or ``None``.
        sum_branches: Sum the ``G`` branches in the kernel and return
            ``(M, N)`` instead of ``(G, M, N)``.
        out_dtype: Output dtype.

    Returns:
        ``out[g, m, n] = wscale[g, n] * sum_k x[g, m, k] * xscale[g, k] * S[g, n, k]``
        with shape ``(M, N)`` when ``sum_branches`` else ``(G, M, N)``.
    """
    shared = x.ndim == 2
    M, K = x.shape[-2:]
    if K != k:
        raise ValueError(f"x has {K} columns, packed weight expects {k}")
    if bk <= 0 or 32 % bk != 0 or bk % 8 != 0:
        # A packed word spans 32/BK steps and the kernel shifts by
        # ``boff + c`` with c < BK, so BK must divide 32. The unrolled
        # ``kk += 8`` loop and vector loads additionally require a multiple
        # of 8. That leaves 8, 16 or 32.
        raise ValueError(
            f"bk must divide 32 and be a multiple of 8 (8, 16 or 32), got {bk}"
        )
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


__all__ = [
    "MAX_M",
    "binary_matmul",
    "binary_matmul_tiled",
    "binary_matmul_wscale",
    "binary_matmul_sum",
]
