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
