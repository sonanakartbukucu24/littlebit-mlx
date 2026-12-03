"""LittleBit inference layers and factor folding for MLX.

A LittleBit linear layer replaces a dense weight ``W`` with two binarized
low-rank latent factors and four per-channel scale vectors::

    W ~= diag(u1) U diag(u2 * v1) V diag(v2)

where ``U`` and ``V`` are ``{-1, +1}`` matrices and ``u1, u2, v1, v2`` are
row/column scales.  An optional residual pair ``(U_R, V_R, ...)`` captures the
approximation error.

For inference the reference implementation folds the scales into the binary
factors, turning the layer into two dense matmuls::

    y = (x @ W_in.T) @ W_out.T + bias

with::

    W_in  = diag(v1) V diag(v2)        # (split_dim, in_features)
    W_out = diag(u1) U diag(u2)        # (out_features, split_dim)

When a residual pair is present the two pairs are stacked along the hidden
dimension, which makes the two matmuls compute ``main + residual`` in one shot.
That is exactly what :class:`LittleBitLinear` runs.
"""

import math
import os
from typing import Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

_F32 = mx.float32
_FP16_SAFE_MAX = 1e4


def _binarize(x: mx.array) -> mx.array:
    """Map ``x`` to ``{-1, +1}`` with ``0 -> +1`` (reference ``_binarize``)."""
    return mx.where(x < 0, mx.array(-1.0, dtype=x.dtype), mx.array(1.0, dtype=x.dtype))


def _balance_fp16_scales(
    W_in: mx.array, W_out: mx.array
) -> tuple[mx.array, mx.array, mx.Dtype]:
    """Balance ``W_in`` and ``W_out`` by powers of two for fp16 safety.

    Returns ``(W_in, W_out, target_dtype)``. If either matrix still exceeds
    safe fp16 magnitude after power-of-two balancing, falls back to ``bfloat16``.
    """
    max_in = float(mx.max(mx.abs(W_in)))
    max_out = float(mx.max(mx.abs(W_out)))
    if max_in > 0.0 and max_out > 0.0:
        # Shift by a power of two so max_in and max_out are close in magnitude
        # while keeping the product W_out @ W_in exact.
        ratio_log2 = 0.5 * (math.log2(max_in) - math.log2(max_out))
        shift = round(ratio_log2)
        if shift != 0:
            scale = math.ldexp(1.0, shift)
            W_in = W_in / scale
            W_out = W_out * scale
            max_in = float(mx.max(mx.abs(W_in)))
            max_out = float(mx.max(mx.abs(W_out)))

    if max(max_in, max_out) > _FP16_SAFE_MAX:
        return W_in, W_out, mx.bfloat16
    return W_in, W_out, mx.float16


def fold_factors(
    U: mx.array,
    V: mx.array,
    u1: mx.array,
    u2: mx.array,
    v1: mx.array,
    v2: mx.array,
    dtype: Optional[mx.Dtype] = None,
    safe_fp16: bool = True,
) -> tuple[mx.array, mx.array]:
    """Fold one LittleBit factor pair into ``(W_in, W_out)``.

    Args:
        U: ``(out_features, split_dim)`` factor (binary or float; signed on use).
        V: ``(split_dim, in_features)`` factor.
        u1: ``(1, out_features)`` or ``(out_features,)`` output scale.
        u2: ``(1, split_dim)`` hidden scale for ``U``.
        v1: ``(1, split_dim)`` hidden scale for ``V``.
        v2: ``(1, in_features)`` input scale.
        dtype: Optional output dtype (the reference casts the folded factors to
            the factor dtype, typically bfloat16).
        safe_fp16: When ``dtype == mx.float16``, apply power-of-two scale
            balancing and fall back to ``bfloat16`` if values risk overflow.

    Returns:
        ``(W_in, W_out)`` with shapes ``(split_dim, in_features)`` and
        ``(out_features, split_dim)``.
    """
    Uf = U.astype(_F32)
    Vf = V.astype(_F32)
    Uq = _binarize(Uf)
    Vq = _binarize(Vf)

    v1 = v1.astype(_F32).reshape(-1, 1)
    v2 = v2.astype(_F32).reshape(1, -1)
    u1 = u1.astype(_F32).reshape(-1, 1)
    u2 = u2.astype(_F32).reshape(1, -1)

    W_in = v1 * Vq * v2
    W_out = u1 * Uq * u2

    if dtype is not None:
        target_dtype = dtype
        if dtype == mx.float16 and safe_fp16:
            W_in, W_out, target_dtype = _balance_fp16_scales(W_in, W_out)
        W_in = W_in.astype(target_dtype)
        W_out = W_out.astype(target_dtype)
    return W_in, W_out


def fold_littlebit(
    factors: dict,
    residual: bool = False,
    dtype: Optional[mx.Dtype] = None,
    safe_fp16: bool = True,
) -> tuple[mx.array, mx.array]:
    """Fold a LittleBit layer (optionally with a residual pair) into two matmuls.

    ``factors`` must contain ``U, V, u1, u2, v1, v2`` and, when ``residual`` is
    true, ``U_R, V_R, u1_R, u2_R, v1_R, v2_R``.
    """
    W_in, W_out = fold_factors(
        factors["U"], factors["V"],
        factors["u1"], factors["u2"], factors["v1"], factors["v2"],
        dtype=dtype,
        safe_fp16=safe_fp16,
    )
    if residual:
        W_in_r, W_out_r = fold_factors(
            factors["U_R"], factors["V_R"],
            factors["u1_R"], factors["u2_R"], factors["v1_R"], factors["v2_R"],
            dtype=dtype,
            safe_fp16=safe_fp16,
        )
        if W_in.dtype != W_in_r.dtype:
            # If one pair fell back to bfloat16 for fp16 safety, match both.
            W_in = W_in.astype(mx.bfloat16)
            W_out = W_out.astype(mx.bfloat16)
            W_in_r = W_in_r.astype(mx.bfloat16)
            W_out_r = W_out_r.astype(mx.bfloat16)
        W_in = mx.concatenate([W_in, W_in_r], axis=0)
        W_out = mx.concatenate([W_out, W_out_r], axis=1)
    return W_in, W_out


class LittleBitLinear(nn.Module):
    """Inference-time LittleBit linear layer (folded two-matmul form).

    The layer stores the folded ``W_in`` ``(hidden_dims, input_dims)`` and
    ``W_out`` ``(output_dims, hidden_dims)`` matrices.  ``hidden_dims`` is
    ``split_dim`` or ``2 * split_dim`` when a residual pair is folded in.

    Args:
        input_dims: Number of input features.
        output_dims: Number of output features.
        hidden_dims: Hidden (folded) dimension, ``split_dim`` or
            ``2 * split_dim``.
        bias: Whether the layer has a bias.
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        hidden_dims: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hidden_dims = hidden_dims
        self.W_in = mx.zeros((hidden_dims, input_dims))
        self.W_out = mx.zeros((output_dims, hidden_dims))
        if bias:
            self.bias = mx.zeros((output_dims,))

    def __call__(self, x: mx.array) -> mx.array:
        y = x @ self["W_in"].T
        y = y @ self["W_out"].T
        if "bias" in self:
            y = y + self["bias"]
        return y

    def _extra_repr(self) -> str:
        has_bias = "bias" in self
        return (
            f"input_dims={self.input_dims}, output_dims={self.output_dims}, "
            f"hidden_dims={self.hidden_dims}, bias={has_bias}"
        )


# ---------------------------------------------------------------------------
# Packed path: Metal kernels that multiply directly against the packed bits
# ---------------------------------------------------------------------------
_BINMM_SOURCE = r"""
    // One simdgroup (32 lanes) per output row, for one batch element.
    //   out[b, o] = sum_k bit(packed[o, k]) * x[b, k]
    // with bit 0 -> +1 and bit 1 -> -1 (the binary packer's convention).
    uint tid = thread_position_in_grid.y;
    uint lane = thread_position_in_grid.x;
    uint b = tid / M;
    uint o = tid % M;
    int words = (K + 31) / 32;
    const device int* row = packed + o * words;

    float acc = 0.0f;
    for (uint k = lane; k < K; k += 32) {
        int w = row[k >> 5];
        int bit = (w >> (k & 31)) & 1;
        acc += float(x[b * K + k]) * (1.0f - 2.0f * float(bit));
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        out[b * M + o] = (T)acc;
    }
"""

_BINMM_TILED_SOURCE = r"""
    // Batch-tiled binary matmul: one simdgroup handles BT tokens for row o,
    // reusing each loaded packed word across BT tokens during prefill.
    uint lane = thread_position_in_grid.x;
    uint tid = thread_position_in_grid.y;
    uint b_tile = tid / M;
    uint o = tid % M;
    uint b0 = b_tile * BT;
    int words = (K + 31) / 32;
    const device int* row = packed + o * words;

    float acc[BT];
    for (uint bt = 0; bt < BT; ++bt) {
        acc[bt] = 0.0f;
    }

    for (uint k = lane; k < K; k += 32) {
        int w = row[k >> 5];
        int bit = (w >> (k & 31)) & 1;
        float s = 1.0f - 2.0f * float(bit);
        for (uint bt = 0; bt < BT; ++bt) {
            uint b = b0 + bt;
            if (b < B) {
                acc[bt] += float(x[b * K + k]) * s;
            }
        }
    }

    for (uint bt = 0; bt < BT; ++bt) {
        float sum = simd_sum(acc[bt]);
        uint b = b0 + bt;
        if (lane == 0 && b < B) {
            out[b * M + o] = (T)sum;
        }
    }
"""

# Fused stage1 + stage2 kernel: keeps intermediate h in threadgroup memory
# and tiles over BT tokens per threadgroup to reduce weight bandwidth in prefill.
_FUSED_LB_SOURCE = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint b_tile = threadgroup_position_in_grid.y;
    uint b0 = b_tile * BT;

    threadgroup float h_shared[BT * S];

    int words_k = (K + 31) / 32;
    int words_s = (S + 31) / 32;

    // Stage 1: h[bt, s] = (sum_k (x[b, k] * v2[k]) * V[s, k]) * s_mid[s]
    for (uint s = sg; s < S; s += N_SG) {
        const device int* v_row = V + s * words_k;
        float acc[BT];
        for (uint bt = 0; bt < BT; ++bt) {
            acc[bt] = 0.0f;
        }
        for (uint k = lane; k < K; k += 32) {
            int w = v_row[k >> 5];
            int bit = (w >> (k & 31)) & 1;
            float sv2 = (1.0f - 2.0f * float(bit)) * float(v2[k]);
            for (uint bt = 0; bt < BT; ++bt) {
                uint b = b0 + bt;
                if (b < B) {
                    acc[bt] += float(x[b * K + k]) * sv2;
                }
            }
        }
        float mid = float(s_mid[s]);
        for (uint bt = 0; bt < BT; ++bt) {
            float sum = simd_sum(acc[bt]);
            if (lane == 0 && (b0 + bt) < B) {
                h_shared[bt * S + s] = sum * mid;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: out[b, o] = (sum_s h[bt, s] * U[o, s]) * u1[o]
    for (uint o = sg; o < M; o += N_SG) {
        const device int* u_row = U + o * words_s;
        float acc[BT];
        for (uint bt = 0; bt < BT; ++bt) {
            acc[bt] = 0.0f;
        }
        for (uint s = lane; s < S; s += 32) {
            int w = u_row[s >> 5];
            int bit = (w >> (s & 31)) & 1;
            float sign_u = 1.0f - 2.0f * float(bit);
            for (uint bt = 0; bt < BT; ++bt) {
                if ((b0 + bt) < B) {
                    acc[bt] += h_shared[bt * S + s] * sign_u;
                }
            }
        }
        float scale_o = float(u1[o]);
        for (uint bt = 0; bt < BT; ++bt) {
            float sum = simd_sum(acc[bt]);
            uint b = b0 + bt;
            if (lane == 0 && b < B) {
                out[b * M + o] = (T)(sum * scale_o);
            }
        }
    }
"""

_FUSED_LB_RES_SOURCE = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint b_tile = threadgroup_position_in_grid.y;
    uint b0 = b_tile * BT;

    threadgroup float h_shared[BT * S];

    int words_k = (K + 31) / 32;
    int words_s = (S + 31) / 32;

    // --- Main pair: stage 1 ---
    for (uint s = sg; s < S; s += N_SG) {
        const device int* v_row = V + s * words_k;
        float acc[BT];
        for (uint bt = 0; bt < BT; ++bt) {
            acc[bt] = 0.0f;
        }
        for (uint k = lane; k < K; k += 32) {
            int w = v_row[k >> 5];
            int bit = (w >> (k & 31)) & 1;
            float sv2 = (1.0f - 2.0f * float(bit)) * float(v2[k]);
            for (uint bt = 0; bt < BT; ++bt) {
                uint b = b0 + bt;
                if (b < B) {
                    acc[bt] += float(x[b * K + k]) * sv2;
                }
            }
        }
        float mid = float(s_mid[s]);
        for (uint bt = 0; bt < BT; ++bt) {
            float sum = simd_sum(acc[bt]);
            if (lane == 0 && (b0 + bt) < B) {
                h_shared[bt * S + s] = sum * mid;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- Main pair: stage 2 ---
    for (uint o = sg; o < M; o += N_SG) {
        const device int* u_row = U + o * words_s;
        float acc[BT];
        for (uint bt = 0; bt < BT; ++bt) {
            acc[bt] = 0.0f;
        }
        for (uint s = lane; s < S; s += 32) {
            int w = u_row[s >> 5];
            int bit = (w >> (s & 31)) & 1;
            float sign_u = 1.0f - 2.0f * float(bit);
            for (uint bt = 0; bt < BT; ++bt) {
                if ((b0 + bt) < B) {
                    acc[bt] += h_shared[bt * S + s] * sign_u;
                }
            }
        }
        float scale_o = float(u1[o]);
        for (uint bt = 0; bt < BT; ++bt) {
            float sum = simd_sum(acc[bt]);
            uint b = b0 + bt;
            if (lane == 0 && b < B) {
                out[b * M + o] = (T)(sum * scale_o);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- Residual pair: stage 1 (reuses h_shared) ---
    for (uint s = sg; s < S; s += N_SG) {
        const device int* v_row = V_R + s * words_k;
        float acc[BT];
        for (uint bt = 0; bt < BT; ++bt) {
            acc[bt] = 0.0f;
        }
        for (uint k = lane; k < K; k += 32) {
            int w = v_row[k >> 5];
            int bit = (w >> (k & 31)) & 1;
            float sv2 = (1.0f - 2.0f * float(bit)) * float(v2_R[k]);
            for (uint bt = 0; bt < BT; ++bt) {
                uint b = b0 + bt;
                if (b < B) {
                    acc[bt] += float(x[b * K + k]) * sv2;
                }
            }
        }
        float mid = float(s_mid_R[s]);
        for (uint bt = 0; bt < BT; ++bt) {
            float sum = simd_sum(acc[bt]);
            if (lane == 0 && (b0 + bt) < B) {
                h_shared[bt * S + s] = sum * mid;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- Residual pair: stage 2 (accumulates into out) ---
    for (uint o = sg; o < M; o += N_SG) {
        const device int* u_row = U_R + o * words_s;
        float acc[BT];
        for (uint bt = 0; bt < BT; ++bt) {
            acc[bt] = 0.0f;
        }
        for (uint s = lane; s < S; s += 32) {
            int w = u_row[s >> 5];
            int bit = (w >> (s & 31)) & 1;
            float sign_u = 1.0f - 2.0f * float(bit);
            for (uint bt = 0; bt < BT; ++bt) {
                if ((b0 + bt) < B) {
                    acc[bt] += h_shared[bt * S + s] * sign_u;
                }
            }
        }
        float scale_o = float(u1_R[o]);
        for (uint bt = 0; bt < BT; ++bt) {
            float sum = simd_sum(acc[bt]);
            uint b = b0 + bt;
            if (lane == 0 && b < B) {
                out[b * M + o] = (T)(float(out[b * M + o]) + sum * scale_o);
            }
        }
    }
"""

_binmm_kernel = mx.fast.metal_kernel(
    name="littlebit_binmm",
    input_names=["x", "packed"],
    output_names=["out"],
    source=_BINMM_SOURCE,
)

_binmm_tiled_kernel = mx.fast.metal_kernel(
    name="littlebit_binmm_tiled",
    input_names=["x", "packed"],
    output_names=["out"],
    source=_BINMM_TILED_SOURCE,
)

_fused_lb_kernel = mx.fast.metal_kernel(
    name="littlebit_fused",
    input_names=["x", "V", "U", "v2", "s_mid", "u1"],
    output_names=["out"],
    source=_FUSED_LB_SOURCE,
)

_fused_lb_res_kernel = mx.fast.metal_kernel(
    name="littlebit_fused_res",
    input_names=[
        "x", "V", "U", "v2", "s_mid", "u1",
        "V_R", "U_R", "v2_R", "s_mid_R", "u1_R",
    ],
    output_names=["out"],
    source=_FUSED_LB_RES_SOURCE,
)

# Max threadgroup float elements (4096 floats = 16 KB, safely under Apple Silicon 32 KB limit).
_MAX_TG_FLOATS = 4096
_FUSED_N_SG = 8


def binary_matmul(x: mx.array, packed: mx.array, out_dims: int) -> mx.array:
    """``x @ W^T`` where ``W`` is a ``{-1,+1}`` matrix stored bit-packed.

    Args:
        x: ``(..., in_features)`` activations.
        packed: ``int32`` array ``(out_dims, ceil(in_features / 32))``.
        out_dims: Number of output rows.

    Returns:
        ``(..., out_dims)`` array with ``x``'s dtype.
    """
    lead = x.shape[:-1]
    in_dims = x.shape[-1]
    x2 = x.reshape(-1, in_dims)
    batch = x2.shape[0]
    if batch <= 1:
        out = _binmm_kernel(
            inputs=[x2, packed],
            template=[("T", x.dtype), ("K", int(in_dims)), ("M", int(out_dims))],
            grid=(32, batch * out_dims, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(batch, out_dims)],
            output_dtypes=[x.dtype],
        )[0]
    else:
        bt = min(8, batch)
        n_b_tiles = (batch + bt - 1) // bt
        out = _binmm_tiled_kernel(
            inputs=[x2, packed],
            template=[
                ("T", x.dtype),
                ("B", int(batch)),
                ("K", int(in_dims)),
                ("M", int(out_dims)),
                ("BT", int(bt)),
            ],
            grid=(32, n_b_tiles * out_dims, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(batch, out_dims)],
            output_dtypes=[x.dtype],
        )[0]
    return out.reshape(*lead, out_dims)


def _use_fused_kernel() -> bool:
    return os.environ.get("MLX_LITTLEBIT_NO_FUSED", "").lower() not in (
        "1", "true", "yes"
    )


def _use_unpack_cache_default() -> bool:
    return os.environ.get("MLX_LITTLEBIT_UNPACK_CACHE", "").lower() in (
        "1", "true", "yes"
    )


class LittleBitPackedLinear(nn.Module):
    """LittleBit linear layer that keeps the binary factors bit-packed.

    Instead of folding the factors into dense matrices, this layer stores the
    packed ``int32`` bits (32x smaller than bf16) and evaluates

        y = u1 * ( ( (x * v2) @ Vᵀ) * (v1 · u2) @ Uᵀ )

    directly on the packed weights with a fused Metal kernel.  Memory stays
    close to the checkpoint size (~3 GB for an 8B model at 0.55 bpw).

    Args:
        input_dims: Number of input features.
        output_dims: Number of output features.
        split_dim: Latent (split) dimension of the factors.
        residual: Whether a residual factor pair is present.
        dtype: dtype of scales / outputs.
        bias: Whether the layer has a bias.
        cache_unpacked: If ``True``, lazily cache folded ``(W_in, W_out)`` on
            prefill batches (``batch >= 16``) for faster prompt processing at
            the cost of extra memory. Call :meth:`clear_cache` to release.
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        split_dim: int,
        residual: bool = False,
        dtype=mx.bfloat16,
        bias: bool = True,
        cache_unpacked: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.split_dim = split_dim
        self.residual = residual
        self.cache_unpacked = (
            _use_unpack_cache_default()
            if cache_unpacked is None
            else cache_unpacked
        )
        self._cached_folded: Optional[tuple[mx.array, mx.array]] = None

        words_in = (input_dims + 31) // 32
        words_split = (split_dim + 31) // 32
        self.V = mx.zeros((split_dim, words_in), dtype=mx.int32)
        self.U = mx.zeros((output_dims, words_split), dtype=mx.int32)
        self.v1 = mx.zeros((1, split_dim), dtype=dtype)
        self.v2 = mx.zeros((1, input_dims), dtype=dtype)
        self.u1 = mx.zeros((1, output_dims), dtype=dtype)
        self.u2 = mx.zeros((1, split_dim), dtype=dtype)
        if residual:
            self.V_R = mx.zeros((split_dim, words_in), dtype=mx.int32)
            self.U_R = mx.zeros((output_dims, words_split), dtype=mx.int32)
            self.v1_R = mx.zeros((1, split_dim), dtype=dtype)
            self.v2_R = mx.zeros((1, input_dims), dtype=dtype)
            self.u1_R = mx.zeros((1, output_dims), dtype=dtype)
            self.u2_R = mx.zeros((1, split_dim), dtype=dtype)
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=dtype)

    def clear_cache(self) -> None:
        """Release any cached unpacked/folded prefill matrices."""
        self._cached_folded = None

    def _get_folded_cache(self) -> tuple[mx.array, mx.array]:
        if self._cached_folded is None:
            from .binary import unpack_binary

            U = unpack_binary(self.U, (self.output_dims, self.split_dim))
            V = unpack_binary(self.V, (self.split_dim, self.input_dims))
            factors = dict(
                U=U, V=V, u1=self.u1, u2=self.u2, v1=self.v1, v2=self.v2
            )
            if self.residual:
                factors.update(
                    U_R=unpack_binary(self.U_R, (self.output_dims, self.split_dim)),
                    V_R=unpack_binary(self.V_R, (self.split_dim, self.input_dims)),
                    u1_R=self.u1_R,
                    u2_R=self.u2_R,
                    v1_R=self.v1_R,
                    v2_R=self.v2_R,
                )
            self._cached_folded = fold_littlebit(
                factors, residual=self.residual, dtype=self.v1.dtype
            )
        return self._cached_folded

    def __call__(self, x: mx.array) -> mx.array:
        lead = x.shape[:-1]
        dtype = self.v1.dtype
        x2 = x.reshape(-1, self.input_dims).astype(dtype)
        batch = x2.shape[0]

        if self.cache_unpacked and batch >= 16:
            W_in, W_out = self._get_folded_cache()
            y = (x2 @ W_in.T) @ W_out.T
        elif _use_fused_kernel() and self.split_dim <= _MAX_TG_FLOATS:
            max_bt = max(1, _MAX_TG_FLOATS // self.split_dim)
            bt = min(8, batch, max_bt) if batch > 1 else 1
            n_b_tiles = (batch + bt - 1) // bt
            s_mid = (self.v1 * self.u2).reshape(-1)
            v2 = self.v2.reshape(-1)
            u1 = self.u1.reshape(-1)
            tpl = [
                ("T", dtype),
                ("B", int(batch)),
                ("K", int(self.input_dims)),
                ("S", int(self.split_dim)),
                ("M", int(self.output_dims)),
                ("BT", int(bt)),
                ("N_SG", _FUSED_N_SG),
            ]
            if self.residual:
                s_mid_r = (self.v1_R * self.u2_R).reshape(-1)
                v2_r = self.v2_R.reshape(-1)
                u1_r = self.u1_R.reshape(-1)
                y = _fused_lb_res_kernel(
                    inputs=[
                        x2, self.V, self.U, v2, s_mid, u1,
                        self.V_R, self.U_R, v2_r, s_mid_r, u1_r,
                    ],
                    template=tpl,
                    grid=(32, _FUSED_N_SG * n_b_tiles, 1),
                    threadgroup=(32, _FUSED_N_SG, 1),
                    output_shapes=[(batch, self.output_dims)],
                    output_dtypes=[dtype],
                )[0]
            else:
                y = _fused_lb_kernel(
                    inputs=[x2, self.V, self.U, v2, s_mid, u1],
                    template=tpl,
                    grid=(32, _FUSED_N_SG * n_b_tiles, 1),
                    threadgroup=(32, _FUSED_N_SG, 1),
                    output_shapes=[(batch, self.output_dims)],
                    output_dtypes=[dtype],
                )[0]
        else:
            h = binary_matmul(x2 * self.v2, self.V, self.split_dim)
            h = h * (self.v1 * self.u2)
            y = binary_matmul(h, self.U, self.output_dims) * self.u1

            if self.residual:
                hr = binary_matmul(x2 * self.v2_R, self.V_R, self.split_dim)
                hr = hr * (self.v1_R * self.u2_R)
                y = y + binary_matmul(hr, self.U_R, self.output_dims) * self.u1_R

        if "bias" in self:
            y = y + self.bias
        return y.reshape(*lead, self.output_dims)

    def _extra_repr(self) -> str:
        has_bias = "bias" in self
        return (
            f"input_dims={self.input_dims}, output_dims={self.output_dims}, "
            f"split_dim={self.split_dim}, residual={self.residual}, "
            f"bias={has_bias}"
        )


class FusedLittleBitPackedLinear(nn.Module):
    """Concatenates multiple :class:`LittleBitPackedLinear` projections.

    Used when an mlx-lm model expects a single fused linear (e.g. Phi-3
    ``qkv_proj`` or ``gate_up_proj``) while the LittleBit checkpoint stores
    separate projections.
    """

    def __init__(self, layers: Sequence[LittleBitPackedLinear]) -> None:
        super().__init__()
        self.layers = list(layers)
        self.input_dims = self.layers[0].input_dims
        self.output_dims = sum(l.output_dims for l in self.layers)

    def clear_cache(self) -> None:
        for layer in self.layers:
            layer.clear_cache()

    def __call__(self, x: mx.array) -> mx.array:
        return mx.concatenate([layer(x) for layer in self.layers], axis=-1)

    def _extra_repr(self) -> str:
        dims = [l.output_dims for l in self.layers]
        return f"input_dims={self.input_dims}, output_dims={dims}"


__all__ = [
    "LittleBitLinear",
    "LittleBitPackedLinear",
    "FusedLittleBitPackedLinear",
    "binary_matmul",
    "fold_factors",
    "fold_littlebit",
]
