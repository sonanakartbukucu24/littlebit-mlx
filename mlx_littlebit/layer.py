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

from typing import Optional

import mlx.core as mx
import mlx.nn as nn

_F32 = mx.float32


def _binarize(x: mx.array) -> mx.array:
    """Map ``x`` to ``{-1, +1}`` with ``0 -> +1`` (reference ``_binarize``)."""
    return mx.where(x < 0, mx.array(-1.0, dtype=x.dtype), mx.array(1.0, dtype=x.dtype))


def fold_factors(
    U: mx.array,
    V: mx.array,
    u1: mx.array,
    u2: mx.array,
    v1: mx.array,
    v2: mx.array,
    dtype: Optional[mx.Dtype] = None,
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
        W_in = W_in.astype(dtype)
        W_out = W_out.astype(dtype)
    return W_in, W_out


def fold_littlebit(
    factors: dict,
    residual: bool = False,
    dtype: Optional[mx.Dtype] = None,
) -> tuple[mx.array, mx.array]:
    """Fold a LittleBit layer (optionally with a residual pair) into two matmuls.

    ``factors`` must contain ``U, V, u1, u2, v1, v2`` and, when ``residual`` is
    true, ``U_R, V_R, u1_R, u2_R, v1_R, v2_R``.
    """
    W_in, W_out = fold_factors(
        factors["U"], factors["V"],
        factors["u1"], factors["u2"], factors["v1"], factors["v2"],
        dtype=dtype,
    )
    if residual:
        W_in_r, W_out_r = fold_factors(
            factors["U_R"], factors["V_R"],
            factors["u1_R"], factors["u2_R"], factors["v1_R"], factors["v2_R"],
            dtype=dtype,
        )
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
# Packed path: a Metal kernel that multiplies directly against the packed bits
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

_binmm_kernel = mx.fast.metal_kernel(
    name="littlebit_binmm",
    input_names=["x", "packed"],
    output_names=["out"],
    source=_BINMM_SOURCE,
)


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
    out = _binmm_kernel(
        inputs=[x2, packed],
        template=[("T", x.dtype), ("K", int(in_dims)), ("M", int(out_dims))],
        grid=(32, batch * out_dims, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, out_dims)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(*lead, out_dims)


class LittleBitPackedLinear(nn.Module):
    """LittleBit linear layer that keeps the binary factors bit-packed.

    Instead of folding the factors into dense matrices, this layer stores the
    packed ``int32`` bits (32x smaller than bf16) and evaluates

        y = u1 * ( ( (x * v2) @ Vᵀ) * (v1 · u2) @ Uᵀ )

    directly on the packed weights with a Metal kernel.  Memory stays close to
    the checkpoint size (~3 GB for an 8B model at 0.55 bpw) at the cost of a
    slower, bit-unpacking matmul.

    Args:
        input_dims: Number of input features.
        output_dims: Number of output features.
        split_dim: Latent (split) dimension of the factors.
        residual: Whether a residual factor pair is present.
        dtype: dtype of scales / outputs.
        bias: Whether the layer has a bias.
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        split_dim: int,
        residual: bool = False,
        dtype=mx.bfloat16,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.split_dim = split_dim
        self.residual = residual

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

    def __call__(self, x: mx.array) -> mx.array:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.input_dims).astype(self.v1.dtype)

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


__all__ = [
    "LittleBitLinear",
    "LittleBitPackedLinear",
    "binary_matmul",
    "fold_factors",
    "fold_littlebit",
]
