"""LittleBit inference layers and factor folding for MLX.

A LittleBit linear layer replaces a dense weight ``W`` with two binarized
low-rank latent factors and four per-channel scale vectors::

    W ~= diag(u1) U diag(u2 * v1) V diag(v2)

where ``U`` and ``V`` are ``{-1, +1}`` matrices and ``u1, u2, v1, v2`` are
row/column scales.  An optional residual pair ``(U_R, V_R, ...)`` captures the
approximation error.

Two execution modes are provided:

* :class:`LittleBitLinear` folds the scales into the binary factors at load
  time, turning the layer into two dense matmuls::

      y = (x @ W_in.T) @ W_out.T + bias

  with ``W_in = diag(v1) V diag(v2)`` and ``W_out = diag(u1) U diag(u2)``.
  The residual pair is stacked along the hidden dimension, so the two matmuls
  compute ``main + residual`` in one shot.

* :class:`LittleBitPackedLinear` keeps the factors bit-packed and evaluates
  them directly with Metal kernels (see :mod:`mlx_littlebit.kernels`).  A
  layer is stored as ``G`` branches (1, or 2 with a residual pair), with
  ``V_packed``/``U_packed`` in ``uint32`` and the fused scales ``v2``,
  ``v1*u2`` and ``u1``.  Small batches (decode) use a fully parallel
  SIMD-group GEMV; larger batches (prefill) use a tiled ``simdgroup_matrix``
  GEMM that unpacks each weight word once per 64-token tile.
"""

import math
from typing import Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from .binary import as_uint32, unpack_binary
from .kernels import MAX_M, binary_matmul as _binary_matmul
from .kernels import (
    binary_matmul_sum,
    binary_matmul_tiled,
    binary_matmul_wscale,
)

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
        W_in = self["W_in"]
        # float16 activations with bfloat16 folded factors (possible when a
        # float16 checkpoint is loaded as bf16) would otherwise promote the
        # matmul to float32. Compute in the factor dtype and cast back.
        y = x.astype(W_in.dtype) @ W_in.T
        y = y @ self["W_out"].T
        y = y.astype(x.dtype)
        if "bias" in self:
            y = y + self["bias"].astype(x.dtype)
        return y

    def dequantized_weight(self) -> mx.array:
        """Dense ``(output_dims, input_dims)`` weight ``W_out @ W_in``."""
        return (
            self["W_out"].astype(mx.float32) @ self["W_in"].astype(mx.float32)
        )

    def to_lora(self, r: int = 8, scale: float = 20.0, dropout: float = 0.0):
        """Wrap in a :class:`mlx_littlebit.training.LoRALittleBitLinear`."""
        from .training import LoRALittleBitLinear

        return LoRALittleBitLinear(self, r=r, scale=scale, dropout=dropout)

    def _extra_repr(self) -> str:
        has_bias = "bias" in self
        return (
            f"input_dims={self.input_dims}, output_dims={self.output_dims}, "
            f"hidden_dims={self.hidden_dims}, bias={has_bias}"
        )


# ---------------------------------------------------------------------------
# Packed path: Metal kernels that multiply directly against the packed bits
# ---------------------------------------------------------------------------
def binary_matmul(x: mx.array, packed: mx.array, out_dims: int) -> mx.array:
    """``x @ W^T`` where ``W`` is a ``{-1,+1}`` matrix stored bit-packed.

    Single-branch convenience wrapper around the kernels in
    :mod:`mlx_littlebit.kernels`.

    Args:
        x: ``(..., in_features)`` activations.
        packed: ``int32``/``uint32`` array ``(out_dims, ceil(in_features/32))``.
        out_dims: Number of output rows.

    Returns:
        ``(..., out_dims)`` array with ``x``'s dtype.
    """
    in_dims = x.shape[-1]
    lead = x.shape[:-1]
    x2 = x.reshape(-1, in_dims)
    if x2.shape[0] == 0:
        return mx.zeros((*lead, out_dims), dtype=x.dtype)
    w = as_uint32(packed)[None]
    if x2.shape[0] <= MAX_M:
        out = _binary_matmul(x2[None], w, in_dims)[0]
    else:
        out = binary_matmul_tiled(x2, w, in_dims, sum_branches=True)
    return out.reshape(*lead, out_dims).astype(x.dtype)


class LittleBitPackedLinear(nn.Module):
    """LittleBit linear layer that keeps the binary factors bit-packed.

    Instead of folding the factors into dense matrices, this layer stores the
    packed ``uint32`` bits (32x smaller than bf16) and evaluates

        y = u1 * ( ( (x * v2) @ Vᵀ) * (v1 · u2) @ Uᵀ )

    directly on the packed weights.  The main and optional residual pairs are
    stacked along a leading branch axis ``G``, so the residual is summed in
    the same kernel.  Memory stays close to the checkpoint size (~3 GB for an
    8B model at 0.55 bpw).

    Args:
        input_dims: Number of input features.
        output_dims: Number of output features.
        split_dim: Latent (split) dimension of the factors.
        residual: Whether a residual factor pair is present.
        dtype: dtype of activations / ``v2`` / outputs.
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
        self.branches = 2 if residual else 1
        self.dtype = dtype

        G = self.branches
        words_in = (input_dims + 31) // 32
        words_split = (split_dim + 31) // 32
        # (G, split, words_in) and (G, out, words_split) packed sign matrices.
        self.V_packed = mx.zeros((G, split_dim, words_in), dtype=mx.uint32)
        self.U_packed = mx.zeros((G, output_dims, words_split), dtype=mx.uint32)
        # Scales: input scale (activations), fused hidden scale, output scale.
        self.v2 = mx.zeros((G, input_dims), dtype=dtype)
        self.v1u2 = mx.zeros((G, split_dim), dtype=mx.float32)
        self.u1 = mx.zeros((G, output_dims), dtype=mx.float32)
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=dtype)

    @property
    def residual(self) -> bool:
        return self.branches == 2

    def __call__(self, x: mx.array) -> mx.array:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.input_dims)
        M = x2.shape[0]
        if M == 0:
            # The Metal sources declare ``float acc[M]``; M=0 would be an
            # invalid kernel instantiation.
            return mx.zeros((*lead, self.output_dims), dtype=x.dtype)
        xt = x2.astype(self.dtype)

        if M <= MAX_M:
            # Decode: two fully parallel SIMD-group GEMVs. Input/output scales,
            # the branch sum and the bias all live inside the kernels, so a
            # layer is exactly two launches instead of ~six.
            # Apply the input scale once, outside the GEMV: fusing it into
            # stage 1 repeats the multiply for every latent row and is ~30%
            # slower on the 8B checkpoint.
            xs = xt[None] * self.v2[:, None, :]  # (G, M, in)
            h = binary_matmul_wscale(
                xs, self.V_packed, self.input_dims, self.v1u2
            )  # (G, M, s)
            y = binary_matmul_sum(
                h, self.U_packed, self.split_dim, self.u1,
                bias=self.bias if "bias" in self else None,
            )  # (M, out)
            y = y.astype(x.dtype)
            return y.reshape(*lead, self.output_dims)

        else:
            # Prefill: tiled simdgroup GEMM, scales and branch sum fused in.
            h_dtype = mx.bfloat16 if self.dtype == mx.bfloat16 else mx.float32
            h = binary_matmul_tiled(
                xt, self.V_packed, self.input_dims,
                xscale=self.v2, wscale=self.v1u2, out_dtype=h_dtype,
            )  # (G, M, s)
            y = binary_matmul_tiled(
                h, self.U_packed, self.split_dim,
                wscale=self.u1, sum_branches=True, out_dtype=self.dtype,
            )  # (M, out)

        y = y.astype(x.dtype)
        if "bias" in self:
            y = y + self.bias.astype(x.dtype)
        return y.reshape(*lead, self.output_dims)

    def unpacked_factors(self):
        """Return the ``{-1,+1}`` factors per branch (float32)."""
        factors = []
        for branch in range(self.branches):
            U = unpack_binary(
                self.U_packed[branch].view(mx.int32),
                (self.output_dims, self.split_dim),
            )
            V = unpack_binary(
                self.V_packed[branch].view(mx.int32),
                (self.split_dim, self.input_dims),
            )
            factors.append(
                dict(
                    U=U,
                    V=V,
                    u1=self.u1[branch].astype(mx.float32),
                    v1u2=self.v1u2[branch].astype(mx.float32),
                    v2=self.v2[branch].astype(mx.float32),
                )
            )
        return factors

    def dequantized_weight(self) -> mx.array:
        """Dense ``(output_dims, input_dims)`` weight implied by the bits."""
        W = None
        for f in self.unpacked_factors():
            W_in = f["V"] * f["v2"][None, :]
            W_out = f["u1"][:, None] * f["U"] * f["v1u2"][None, :]
            term = W_out @ W_in
            W = term if W is None else W + term
        return W

    def to_trainable(self):
        """Convert to a trainable :class:`LittleBitTrainableLinear`.

        The packed bits become the initial latent factors (so binarization is
        a no-op at first), and the fused ``v1*u2`` scale is split as
        ``v1 = v1*u2``, ``u2 = 1``.
        """
        from .training import LittleBitTrainableLinear

        layer = LittleBitTrainableLinear(
            input_dims=self.input_dims,
            output_dims=self.output_dims,
            split_dim=self.split_dim,
            residual=self.residual,
            dtype=self.dtype,
            bias="bias" in self,
            quantize_on_forward=True,
        )
        for branch, f in enumerate(self.unpacked_factors()):
            sfx = "_R" if branch else ""
            setattr(layer, f"U{sfx}", f["U"])
            setattr(layer, f"V{sfx}", f["V"])
            setattr(layer, f"u1{sfx}", f["u1"])
            setattr(layer, f"u2{sfx}", mx.ones((self.split_dim,)))
            setattr(layer, f"v1{sfx}", f["v1u2"])
            setattr(layer, f"v2{sfx}", f["v2"])
        if "bias" in self:
            layer.bias = self.bias
        return layer

    def to_lora(self, r: int = 8, scale: float = 20.0, dropout: float = 0.0):
        """Wrap in a :class:`mlx_littlebit.training.LoRALittleBitLinear`."""
        from .training import LoRALittleBitLinear

        return LoRALittleBitLinear(self, r=r, scale=scale, dropout=dropout)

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

    def __call__(self, x: mx.array) -> mx.array:
        return mx.concatenate([layer(x) for layer in self.layers], axis=-1)

    def dequantized_weight(self) -> mx.array:
        """Concatenated dense weight of all sub-projections."""
        return mx.concatenate(
            [layer.dequantized_weight() for layer in self.layers], axis=0
        )

    # No ``to_lora`` here: the sub-layers expose it, so stock mlx-lm adapts
    # them individually and a fused container is not wrapped twice.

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
