"""Quantization, QAT and LoRA building blocks for LittleBit.

The inference layers in :mod:`mlx_littlebit.layer` are deliberately static:
the binary factors are packed ``uint32`` and evaluated by Metal kernels, so
they cannot be trained.  This module adds the missing half of the lifecycle:

* :class:`LittleBitTrainableLinear` -- a LittleBit linear whose latent factors
  and four scale vectors are ordinary ``mlx.core`` parameters.  In QAT mode the
  factors are binarized in the forward pass with a straight-through estimator
  (STE), so gradients flow through ``sign`` as if it were the identity.
* :func:`quantize_model` -- replace ``nn.Linear`` leaves of any MLX model with
  trainable LittleBit layers, initialized from a truncated (randomized) SVD.
* :func:`prepare_qat` / :func:`set_qat` -- freeze the dense model and
  unfreeze only the LittleBit factors/scales, so ``nn.value_and_grad`` and any
  ``mlx.optimizers`` optimizer work unchanged.
* :class:`LoRALittleBitLinear` + ``to_lora()`` on the base layers -- adapters
  that the stock ``mlx_lm.tuner.utils.linear_to_lora_layers`` discovers through
  its ``hasattr(layer, "to_lora")`` hook.
* :func:`save_littlebit_checkpoint` -- serialize a (QAT-)trained model in the
  Hugging Face LittleBit layout (``U_packed``/``V_packed`` + scales), which
  this project's loader and the reference trainer both understand.

Nothing here is a monolithic "QAT function": these are the pieces you compose
with MLX's normal training loop.  A minimal sketch::

    model, tokenizer = mlx_lm.load("dense-model")
    quantize_model(model, eff_bit=0.55, residual=True)
    prepare_qat(model)

    def loss_fn(model, batch):
        logits = model(batch[:, :-1])
        return mx.mean(nn.losses.cross_entropy(logits, batch[:, 1:]))

    value_and_grad = nn.value_and_grad(model, loss_fn)
    optimizer = optim.AdamW(learning_rate=1e-4)
    loss, grads = value_and_grad(model, batch)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)

    save_littlebit_checkpoint(model, "littlebit-out", config=model.args)
"""

import dataclasses
import json
import math
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from .binary import as_uint32, pack_binary
from .layer import (
    FusedLittleBitPackedLinear,
    LittleBitLinear,
    LittleBitPackedLinear,
)

_FACTOR_KEYS = ("U", "V")
_SCALE_KEYS = ("u1", "u2", "v1", "v2")
_LEAF_NAMES = ("U", "V", "u1", "u2", "v1", "v2", "bias")
_EPS = 1e-8

_FUSED_TO_SPLIT = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "W_pack": ("q_proj", "k_proj", "v_proj"),
    "c_attn": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}

_COPY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "tokenizer.model",
    "chat_template.jinja",
)


# ---------------------------------------------------------------------------
# Straight-through binarization
# ---------------------------------------------------------------------------
def binarize_ste(x: mx.array) -> mx.array:
    """Binarize to ``{-1, +1}`` with a straight-through gradient.

    Forward is ``where(x >= 0, 1, -1)`` (``0`` maps to ``+1`` like the
    reference packer); backward is the identity, so ``dL/dx`` is whatever the
    binarization-free computation would produce.
    """
    q = mx.where(x >= 0, mx.ones_like(x), -mx.ones_like(x))
    return x + mx.stop_gradient(q - x)


def binarize(x: mx.array) -> mx.array:
    """Deterministic ``{-1, +1}`` binarization (no gradient)."""
    return mx.where(x >= 0, mx.ones_like(x), -mx.ones_like(x))


SMOOTH_SIGN_ALPHA = 100.0


@mx.custom_function
def smooth_sign(x: mx.array) -> mx.array:
    """Binary forward with the SmoothSign surrogate gradient.

    Forward is ``sign`` (``0 -> +1``); backward multiplies the cotangent by
    ``alpha * (1 - tanh(alpha * x)^2)`` with ``alpha = 100``, matching the
    reference ``quantization/functions/binary.py``.
    """
    return binarize(x)


@smooth_sign.vjp
def _smooth_sign_vjp(primals, cotangent, output):
    x = primals[0] if isinstance(primals, (tuple, list)) else primals
    t = mx.tanh(SMOOTH_SIGN_ALPHA * x)
    return (cotangent * SMOOTH_SIGN_ALPHA * (1 - t * t)).astype(x.dtype)


QUANT_FUNCS = {"stebinary": binarize_ste, "smoothsign": smooth_sign}


def get_quant_func(name: str):
    """Return the binarizer with a surrogate gradient called ``name``.

    ``"SmoothSign"`` matches the reference trainer's default; ``"STEBinary"``
    keeps the straight-through identity used by earlier versions of this
    package.
    """
    try:
        return QUANT_FUNCS[name.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown quant_func {name!r}; choose SmoothSign or STEBinary"
        ) from None


# ---------------------------------------------------------------------------
# Initialization: truncated / randomized SVD + scale fitting
# ---------------------------------------------------------------------------
def randomized_svd(
    W: mx.array,
    rank: int,
    oversample: int = 8,
    power_iters: int = 2,
    seed: int = 0,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Approximate ``W ~= U diag(S) Vt`` with a rank-``rank`` randomized SVD.

    MLX's linear-algebra ops run on the CPU stream only; the expensive parts
    here are matmuls (GPU) plus a QR of ``(m, rank+oversample)`` and an SVD of
    ``(rank+oversample, n)``, which are far cheaper than a full SVD of a
    square transformer weight.
    """
    W = W.astype(mx.float32)
    m, n = W.shape
    k = max(1, min(rank + oversample, m, n))
    key = mx.random.key(seed)
    omega = mx.random.normal((n, k), key=key)
    Y = W @ omega
    for _ in range(power_iters):
        Y = W @ (W.T @ Y)
    Q, _ = mx.linalg.qr(Y, stream=mx.cpu)
    B = Q.T @ W
    Ub, S, Vt = mx.linalg.svd(B, stream=mx.cpu)
    r = min(rank, S.shape[0])
    U = Q @ Ub[:, :r]
    return U, S[:r], Vt[:r, :]


def _exact_svd(X: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
    """Thin SVD via a QR factorization of the smaller side.

    ``mx.linalg.svd`` returns the full square factors, which is wasteful for
    a 4096x544 latent.  The SVD of the small QR factor has the same singular
    triplets, so this is exact and cheaper.
    """
    m, n = X.shape
    if m > n:
        Q, R = mx.linalg.qr(X, stream=mx.cpu)
        Ur, S, Vt = mx.linalg.svd(R, stream=mx.cpu)
        return Q @ Ur, S, Vt
    if m < n:
        U, S, Vt = _exact_svd(X.T)
        return Vt.T, S, U.T
    return mx.linalg.svd(X, stream=mx.cpu)


def itq_rotation(
    X: mx.array,
    n_iter: int = 50,
    seed: int = 0,
) -> mx.array:
    """Joint rotation for Iterative Quantization (LittleBit-2 init).

    Finds an orthogonal ``R`` minimizing ``||sign(X R) - X R||_F``.  Starting
    from a Haar-random orthogonal matrix, each iteration binarizes the rotated
    data and re-solves for the best rotation by SVD.  Applied to
    ``[U; V.T]`` this decorrelates the latent factors and improves the sign
    approximation (``use_itq=True`` in the reference trainer).
    """
    d = X.shape[1]
    G = mx.random.normal((d, d), key=mx.random.key(seed))
    Q, Rq = mx.linalg.qr(G, stream=mx.cpu)
    R = Q * mx.sign(mx.diagonal(Rq))[None, :]
    for _ in range(n_iter):
        B = binarize(X @ R)
        Up, _, Vtp = _exact_svd(B.T @ X)
        R = Vtp.T @ Up.T
        mx.eval(R)
    return R


def fit_scales(
    target: mx.array,
    signs: mx.array,
    iters: int = 4,
) -> Tuple[mx.array, mx.array]:
    """Fit ``target ~= row_scale[:, None] * signs * col_scale[None, :]``.

    Alternating least squares for the two positive scale vectors with the
    ``{-1, +1}`` pattern held fixed (the reference LittleBit initialization
    does the same kind of per-channel scale search).
    """
    target = target.astype(mx.float32)
    signs = signs.astype(mx.float32)
    abs_t = mx.abs(target)
    col = mx.mean(abs_t, axis=0) + _EPS
    mean_col = mx.mean(col)
    row = mx.mean(abs_t, axis=1) / (mean_col + _EPS) + _EPS
    for _ in range(iters):
        row = mx.sum(target * signs * col[None, :], axis=1) / (
            mx.sum(col * col) + _EPS
        )
        row = mx.maximum(row, _EPS)
        col = mx.sum(target * signs * row[:, None], axis=0) / (
            mx.sum(row * row) + _EPS
        )
        col = mx.maximum(col, _EPS)
    return row, col


def split_dim_for_bitrate(
    out_dims: int,
    in_dims: int,
    eff_bit: float = 0.55,
    min_split_dim: int = 32,
    multiple_of: int = 32,
) -> int:
    """Pick ``split_dim`` so the packed factors cost ~``eff_bit`` bits/weight.

    With binary factors the storage is ``split * (out + in)`` bits, i.e.
    ``split * (out + in) / (out * in)`` bits per weight, plus scale vectors.
    """
    capacity = min(out_dims, in_dims)
    s = int(round(eff_bit * out_dims * in_dims / max(out_dims + in_dims, 1)))
    s = max(min_split_dim, min(s, capacity))
    if multiple_of > 1:
        rounded = int(round(s / multiple_of)) * multiple_of
        s = min(max(rounded, multiple_of), capacity)
    return max(1, s)


def init_factors(
    weight: mx.array,
    split_dim: int,
    residual: bool = False,
    dtype: mx.Dtype = mx.bfloat16,
    scale_iters: int = 4,
    seed: int = 0,
    use_itq: bool = False,
    itq_n_iter: int = 50,
) -> Dict[str, mx.array]:
    """Initialize LittleBit factors for a dense ``(out, in)`` weight.

    The latents are the continuous SVD factors ``A @ B ~= W`` (truncated at
    ``split_dim``), so disabling QAT gives the low-rank approximation while
    enabling it binarizes the same latents with the fitted scales.  When
    ``residual`` is set, the SVD is repeated on ``W - A @ B``.  With
    ``use_itq`` the SVD factors are rotated by LittleBit-2's joint ITQ
    rotation before the scales are fitted.
    """
    W = weight.astype(mx.float32)
    out_dims, in_dims = W.shape
    split_dim = int(min(split_dim, min(out_dims, in_dims)))

    data: Dict[str, mx.array] = {}
    approx = mx.zeros_like(W)
    for branch in (0, 1) if residual else (0,):
        target = W - approx
        A, S, B = randomized_svd(target, split_dim, seed=seed + branch)
        sqrt_s = mx.sqrt(mx.maximum(S, 0.0))
        A = A * sqrt_s[None, :]
        B = sqrt_s[:, None] * B
        if use_itq:
            R = itq_rotation(
                mx.concatenate([A, B.T], axis=0),
                n_iter=itq_n_iter,
                seed=seed + branch,
            )
            A = A @ R
            B = R.T @ B

        qa = binarize(A)
        qb = binarize(B)
        u1, u2 = fit_scales(A, qa, iters=scale_iters)
        v1, v2 = fit_scales(B, qb, iters=scale_iters)

        sfx = "_R" if branch else ""
        data[f"U{sfx}"] = A.astype(dtype)
        data[f"V{sfx}"] = B.astype(dtype)
        data[f"u1{sfx}"] = u1
        data[f"u2{sfx}"] = u2
        data[f"v1{sfx}"] = v1
        data[f"v2{sfx}"] = v2

        approx = approx + (u1[:, None] * qa * u2[None, :]) @ (
            v1[:, None] * qb * v2[None, :]
        )
        del target, A, B, S, qa, qb
    return data


# ---------------------------------------------------------------------------
# Trainable layer
# ---------------------------------------------------------------------------
class LittleBitTrainableLinear(nn.Module):
    """LittleBit linear with trainable latent factors and scales.

    In QAT mode (``quantize_on_forward=True``, the default) the forward is::

        y = u1 * ( (x * v2) @ binarize(V).T * (v1 * u2) @ binarize(U).T )

    where ``binarize`` uses the straight-through estimator.  With QAT
    disabled it evaluates the plain low-rank pair ``x @ V.T @ U.T``, which is
    the SVD initialization; this is useful for a short low-rank warm-up before
    turning binarization on with :func:`set_qat`.

    The optional residual branch is summed in the forward pass.

    Parameters are named ``U``, ``V``, ``u1``, ``u2``, ``v1``, ``v2`` (plus
    ``_R`` for the residual branch) so ``model.freeze()`` / ``unfreeze()`` and
    ``mlx.optimizers`` work without special cases.
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        split_dim: int,
        residual: bool = False,
        dtype: mx.Dtype = mx.bfloat16,
        bias: bool = True,
        quantize_on_forward: bool = True,
        quant_func: str = "SmoothSign",
    ) -> None:
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.split_dim = split_dim
        self.branches = 2 if residual else 1
        self.dtype = dtype
        self.quantize_on_forward = quantize_on_forward
        self.quant_func = quant_func
        get_quant_func(quant_func)  # validate early

        scale = 1.0 / math.sqrt(max(input_dims, 1))
        for branch in range(self.branches):
            sfx = "_R" if branch else ""
            setattr(
                self, f"U{sfx}",
                (mx.random.normal((output_dims, split_dim)) * scale).astype(dtype),
            )
            setattr(
                self, f"V{sfx}",
                (mx.random.normal((split_dim, input_dims)) * scale).astype(dtype),
            )
            setattr(self, f"u1{sfx}", mx.ones((output_dims,)))
            setattr(self, f"u2{sfx}", mx.ones((split_dim,)))
            setattr(self, f"v1{sfx}", mx.ones((split_dim,)))
            setattr(self, f"v2{sfx}", mx.ones((input_dims,)))
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=dtype)

    @property
    def residual(self) -> bool:
        return self.branches == 2

    # -- math ---------------------------------------------------------------
    def _quantize(self, x: mx.array) -> mx.array:
        """Binarize with the configured surrogate gradient."""
        return get_quant_func(self.quant_func)(x)

    def _branch(
        self,
        sfx: str,
        quantized: bool,
    ) -> Tuple[mx.array, mx.array]:
        U = self[f"U{sfx}"]
        V = self[f"V{sfx}"]
        if quantized:
            U = self._quantize(U)
            V = self._quantize(V)
            # Keep the factors in the latent dtype; mixing in float32 scales
            # would silently promote the whole matmul (and its backward) to
            # float32, which is several times slower and uses more memory.
            sdt = U.dtype
            u1 = self[f"u1{sfx}"].astype(sdt)
            u2 = self[f"u2{sfx}"].astype(sdt)
            v1 = self[f"v1{sfx}"].astype(sdt)
            v2 = self[f"v2{sfx}"].astype(sdt)
            W_in = v1[:, None] * V * v2[None, :]
            W_out = u1[:, None] * U * u2[None, :]
        else:
            # Low-rank warm-up: the SVD pair carries the magnitudes itself.
            W_in = V
            W_out = U
        return W_in, W_out

    def _apply_branch(self, x: mx.array, sfx: str, quantized: bool) -> mx.array:
        """``x @ W_in.T @ W_out.T`` without materialising the dense weights.

        In QAT mode this is the packed-layer factorization with STE factors::

            y = u1 * ( ( (x * v2) @ V.T) * (v1*u2) @ U.T )

        which avoids allocating ``W_in``/``W_out`` (and their gradient buffers)
        on every forward, while keeping the same math as :meth:`_branch`.
        """
        U = self[f"U{sfx}"]
        V = self[f"V{sfx}"]
        if not quantized:
            return (x.astype(U.dtype) @ V.T) @ U.T

        U = self._quantize(U)
        V = self._quantize(V)
        # Keep scales in the latent dtype: float32 scales would promote the
        # whole matmul (and its backward) to float32.
        sdt = U.dtype
        u1 = self[f"u1{sfx}"].astype(sdt)
        u2 = self[f"u2{sfx}"].astype(sdt)
        v1 = self[f"v1{sfx}"].astype(sdt)
        v2 = self[f"v2{sfx}"].astype(sdt)
        xd = x.astype(sdt)
        h = (xd * v2[None, :]) @ V.T
        h = h * (v1 * u2)[None, :]
        return (h @ U.T) * u1[None, :]

    def __call__(self, x: mx.array) -> mx.array:
        quantized = bool(self.quantize_on_forward)
        y = self._apply_branch(x, "", quantized)
        if self.residual:
            y = y + self._apply_branch(x, "_R", quantized)
        y = y.astype(x.dtype)
        if "bias" in self:
            y = y + self["bias"].astype(x.dtype)
        return y

    # -- conversion ---------------------------------------------------------
    def packed_factors(self) -> Dict[str, Dict[str, mx.array]]:
        """Return ``{"": {...}, "_R": {...}}`` with ``{-1,+1}`` factors."""
        out = {}
        for branch in range(self.branches):
            sfx = "_R" if branch else ""
            out[sfx] = dict(
                U=binarize(self[f"U{sfx}"].astype(mx.float32)),
                V=binarize(self[f"V{sfx}"].astype(mx.float32)),
                u1=self[f"u1{sfx}"].astype(mx.float32),
                u2=self[f"u2{sfx}"].astype(mx.float32),
                v1=self[f"v1{sfx}"].astype(mx.float32),
                v2=self[f"v2{sfx}"].astype(mx.float32),
            )
        return out

    def dequantized_weight(self) -> mx.array:
        """Dense ``(out, in)`` weight implied by the current factors."""
        quantized = bool(self.quantize_on_forward)
        W_in, W_out = self._branch("", quantized)
        W = W_out.astype(mx.float32) @ W_in.astype(mx.float32)
        if self.residual:
            W_in_r, W_out_r = self._branch("_R", quantized)
            W = W + W_out_r.astype(mx.float32) @ W_in_r.astype(mx.float32)
        return W

    def to_packed(self, dtype: Optional[mx.Dtype] = None) -> LittleBitPackedLinear:
        """Export to a static, bit-packed :class:`LittleBitPackedLinear`."""
        dtype = dtype or self.dtype
        packed = LittleBitPackedLinear(
            input_dims=self.input_dims,
            output_dims=self.output_dims,
            split_dim=self.split_dim,
            residual=self.residual,
            dtype=dtype,
            bias="bias" in self,
        )
        factors = self.packed_factors()
        Us, Vs, v2s, v1u2s, u1s = [], [], [], [], []
        for branch in range(self.branches):
            sfx = "_R" if branch else ""
            f = factors[sfx]
            Us.append(as_uint32(pack_binary(f["U"])))
            Vs.append(as_uint32(pack_binary(f["V"])))
            v2s.append(f["v2"].astype(dtype))
            v1u2s.append(f["v1"] * f["u2"])
            u1s.append(f["u1"])
        packed.V_packed = mx.stack(Vs)
        packed.U_packed = mx.stack(Us)
        packed.v2 = mx.stack(v2s)
        packed.v1u2 = mx.stack(v1u2s)
        packed.u1 = mx.stack(u1s)
        if "bias" in self:
            packed.bias = self["bias"].astype(dtype)
        return packed

    def to_folded(self) -> LittleBitLinear:
        """Export to a dense folded :class:`LittleBitLinear` (no bits kept)."""
        quantized = bool(self.quantize_on_forward)
        W_in, W_out = self._branch("", quantized)
        if self.residual:
            W_in_r, W_out_r = self._branch("_R", quantized)
            W_in = mx.concatenate([W_in, W_in_r], axis=0)
            W_out = mx.concatenate([W_out, W_out_r], axis=1)
        dtype = self.dtype
        layer = LittleBitLinear(
            input_dims=self.input_dims,
            output_dims=self.output_dims,
            hidden_dims=W_in.shape[0],
            bias="bias" in self,
        )
        layer.W_in = W_in.astype(dtype)
        layer.W_out = W_out.astype(dtype)
        if "bias" in self:
            layer.bias = self["bias"].astype(dtype)
        return layer

    def to_lora(
        self, r: int = 8, scale: float = 20.0, dropout: float = 0.0
    ) -> "LoRALittleBitLinear":
        return LoRALittleBitLinear(self, r=r, scale=scale, dropout=dropout)

    # -- constructors -------------------------------------------------------
    @classmethod
    def from_linear(
        cls,
        linear: nn.Module,
        split_dim: Optional[int] = None,
        eff_bit: float = 0.55,
        residual: bool = False,
        dtype: mx.Dtype = mx.bfloat16,
        min_split_dim: int = 32,
        scale_iters: int = 4,
        seed: int = 0,
        quantize_on_forward: bool = True,
        quant_func: str = "SmoothSign",
        use_itq: bool = False,
        itq_n_iter: int = 50,
    ) -> "LittleBitTrainableLinear":
        """Build a trainable LittleBit layer from an ``nn.Linear``."""
        weight = _linear_weight(linear)
        out_dims, in_dims = weight.shape
        if split_dim is None:
            split_dim = split_dim_for_bitrate(
                out_dims, in_dims, eff_bit, min_split_dim=min_split_dim
            )
        size = time.time()
        factors = init_factors(
            weight,
            split_dim,
            residual=residual,
            dtype=dtype,
            scale_iters=scale_iters,
            seed=seed,
            use_itq=use_itq,
            itq_n_iter=itq_n_iter,
        )
        del weight

        layer = cls(
            input_dims=in_dims,
            output_dims=out_dims,
            split_dim=split_dim,
            residual=residual,
            dtype=dtype,
            bias="bias" in linear,
            quantize_on_forward=quantize_on_forward,
            quant_func=quant_func,
        )
        layer.init_use_itq = use_itq
        layer.init_itq_n_iter = itq_n_iter
        for name, value in factors.items():
            setattr(layer, name, value)
        if "bias" in linear:
            layer.bias = linear["bias"].astype(dtype)
        layer._init_seconds = time.time() - size
        return layer

    def _extra_repr(self) -> str:
        return (
            f"input_dims={self.input_dims}, output_dims={self.output_dims}, "
            f"split_dim={self.split_dim}, residual={self.residual}, "
            f"qat={self.quantize_on_forward}, quant_func={self.quant_func}"
        )


# ---------------------------------------------------------------------------
# LoRA adapter
# ---------------------------------------------------------------------------
class LoRALittleBitLinear(nn.Module):
    """LoRA adapter around any LittleBit linear layer.

    Mirrors ``mlx_lm.tuner.lora.LoRALinear``'s parameter names/shapes
    (``lora_a``: ``(in, r)``, ``lora_b``: ``(r, out)``) so stock mlx-lm
    adapter save/load works.  Stock ``linear_to_lora_layers`` discovers it via
    the base layer's ``to_lora`` method.
    """

    def __init__(
        self,
        linear: nn.Module,
        r: int = 8,
        scale: float = 20.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.linear = linear
        self.input_dims = linear.input_dims
        self.output_dims = linear.output_dims
        self.scale = scale
        self.dropout = nn.Dropout(p=dropout)
        bound = 1.0 / math.sqrt(max(self.input_dims, 1))
        self.lora_a = mx.random.uniform(
            low=-bound, high=bound, shape=(self.input_dims, r)
        )
        self.lora_b = mx.zeros((r, self.output_dims))

    def __call__(self, x: mx.array) -> mx.array:
        y = self.linear(x)
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).astype(x.dtype)

    def fuse(self, dequantize: bool = True) -> nn.Linear:
        """Merge the adapter into a dense ``nn.Linear``.

        ``dequantize`` is accepted for ``LoRALinear`` API compatibility; a
        LoRA delta is a dense matrix, so the fused LittleBit layer is always
        materialized as dense (dtype taken from the base layer).
        """
        weight = self.linear.dequantized_weight().astype(mx.float32)
        weight = weight + self.scale * (self.lora_a @ self.lora_b).T
        has_bias = "bias" in self.linear
        # Folded LittleBitLinear has no ``dtype`` attribute; use its folded
        # factor dtype, then the adapter dtype, before falling back to float32.
        dtype = getattr(self.linear, "dtype", None)
        if dtype is None and "W_in" in self.linear:
            dtype = self.linear["W_in"].dtype
        if dtype is None:
            dtype = self.lora_a.dtype
        fused = nn.Linear(self.input_dims, self.output_dims, bias=has_bias)
        fused.weight = weight.astype(dtype)
        if has_bias:
            fused.bias = self.linear["bias"].astype(dtype)
        return fused

    def _extra_repr(self) -> str:
        return (
            f"input_dims={self.input_dims}, output_dims={self.output_dims}, "
            f"r={self.lora_a.shape[1]}, scale={self.scale}"
        )


def _block_paths(model: nn.Module, num_layers: Optional[int]) -> Optional[List[str]]:
    """Absolute module paths of the last ``num_layers`` transformer blocks.

    Prefers ``model.layers`` (the mlx-lm convention); falls back to discovering
    ``...layers.<index>`` paths for wrappers that keep blocks at e.g.
    ``model.model.layers`` without a ``layers`` property.
    """
    if num_layers is None:
        return None
    if num_layers <= 0:
        # Python's ``blocks[-0:]`` is the whole list; an explicit 0 means
        # "no blocks", not "all blocks".
        return []
    blocks = getattr(model, "layers", None)
    if blocks is not None:
        selected = list(blocks[-num_layers:])
        return [
            path
            for path, module in model.named_modules()
            if any(module is block for block in selected)
        ]

    groups: Dict[str, List[Tuple[int, str]]] = {}
    for path, _ in model.named_modules():
        parts = path.split(".")
        if len(parts) >= 2 and parts[-2] == "layers" and parts[-1].isdigit():
            parent = ".".join(parts[:-2])
            groups.setdefault(parent, []).append((int(parts[-1]), path))
    if not groups:
        return None
    parent = max(groups, key=lambda p: len(groups[p]))
    ordered = [path for _, path in sorted(groups[parent])]
    return ordered[-num_layers:]


def apply_lora(
    model: nn.Module,
    r: int = 8,
    scale: float = 20.0,
    dropout: float = 0.0,
    num_layers: Optional[int] = None,
    keys: Optional[Iterable[str]] = None,
) -> List[str]:
    """Wrap LittleBit layers of ``model`` with LoRA adapters (in place).

    Args:
        model: Model containing LittleBit layers.
        r, scale, dropout: Adapter hyper-parameters.
        num_layers: Restrict to the last ``num_layers`` blocks
            (``model.layers``), like mlx-lm's ``linear_to_lora_layers``.
        keys: Explicit module paths to adapt.  By default every module that
            exposes ``to_lora`` is adapted (fused containers are skipped so
            their sub-projections are adapted individually).

    Returns:
        The adapted module paths.
    """
    if keys is None:
        block_paths = _block_paths(model, num_layers)
        keys = [
            path
            for path, module in model.named_modules()
            if hasattr(module, "to_lora")
            and (
                block_paths is None
                or any(
                    path == bp or path.startswith(bp + ".")
                    for bp in block_paths
                )
            )
        ]
    updates = []
    for path, module in model.named_modules():
        if path not in keys:
            continue
        updates.append(
            (path, module.to_lora(r=r, scale=scale, dropout=dropout))
        )
    if updates:
        model.update_modules(tree_unflatten(updates))
    return [path for path, _ in updates]


def remove_lora_layers(model: nn.Module) -> nn.Module:
    """Undo :func:`apply_lora` / ``to_lora`` wrappers (in place)."""
    updates = [
        (path, module.linear)
        for path, module in model.named_modules()
        if isinstance(module, LoRALittleBitLinear)
    ]
    if updates:
        model.update_modules(tree_unflatten(updates))
    return model


# ---------------------------------------------------------------------------
# Model-level conversion
# ---------------------------------------------------------------------------
def _get_module(root: nn.Module, path: str) -> nn.Module:
    module = root
    for part in path.split("."):
        if isinstance(module, (list, tuple)):
            module = module[int(part)]
        else:
            module = module[part]
    return module


def _linear_weight(linear: nn.Module) -> mx.array:
    """Dense ``(out, in)`` weight of a Linear / QuantizedLinear module."""
    if isinstance(linear, nn.QuantizedLinear):
        return mx.dequantize(
            linear["weight"],
            linear["scales"],
            linear["biases"],
            group_size=linear.group_size,
            bits=linear.bits,
            mode=linear.mode,
        )
    return linear["weight"]


def quantize_model(
    model: nn.Module,
    split_dim: Optional[int] = None,
    eff_bit: float = 0.55,
    residual: bool = False,
    min_split_dim: int = 32,
    dtype: mx.Dtype = mx.bfloat16,
    scale_iters: int = 4,
    seed: int = 0,
    quantize_on_forward: bool = True,
    quant_func: str = "SmoothSign",
    use_itq: bool = False,
    itq_n_iter: int = 50,
    skip_lm_head: bool = True,
    include: Optional[Callable[[str, nn.Module], bool]] = None,
    exclude: Optional[Callable[[str, nn.Module], bool]] = None,
) -> List[Dict]:
    """Replace ``nn.Linear`` leaves of ``model`` with trainable LittleBit layers.

    Every converted layer is initialized from its own dense weight, so the
    model keeps working (in QAT mode) immediately after the call.  Embeddings,
    norms and (by default) ``lm_head`` stay dense, matching the reference
    LittleBit checkpoints.

    Args:
        model: Any ``mlx.nn`` model, typically loaded with ``mlx_lm.load``.
        split_dim: Explicit latent width; otherwise derived from ``eff_bit``.
        eff_bit: Target bits per weight for the binary factors (0.55 = the
            LittleBit-2 default).
        residual: Add a second factor pair for the approximation error.
        min_split_dim: Lower bound when deriving ``split_dim``.
        dtype: Latent-factor dtype (``bfloat16`` by default; use ``float32``
            for small models or when QAT gradients look noisy).
        scale_iters: ALS iterations for the per-channel scales.
        seed: RNG seed for the randomized SVD.
        quantize_on_forward: Start in QAT mode or low-rank warm-up mode.
        quant_func: Surrogate gradient for the binary forward: ``"SmoothSign"``
            (reference default, ``alpha=100``) or ``"STEBinary"``.
        use_itq: Apply LittleBit-2's joint ITQ rotation to the initialized
            factors.  Measured on Qwen3-0.6B, this lowers the post-QAT
            perplexity by ~22% for ~16 s extra initialization on 196 layers.
        itq_n_iter: ITQ rotation iterations (reference default 50).
        skip_lm_head: Leave the output head dense.
        include: Optional predicate ``(path, module) -> bool`` to select layers.
        exclude: Optional predicate to drop layers (applied after ``include``).

    Returns:
        A list of ``{"path", "in_features", "out_features", "split_dim",
        "residual", "seconds"}`` dicts describing the converted layers.
    """
    selected = []
    for path, module in model.named_modules():
        if not isinstance(module, (nn.Linear, nn.QuantizedLinear)):
            continue
        if skip_lm_head and path.endswith("lm_head"):
            continue
        if include is not None and not include(path, module):
            continue
        if exclude is not None and exclude(path, module):
            continue
        selected.append(path)

    infos = []
    for path in selected:
        module = _get_module(model, path)
        layer = LittleBitTrainableLinear.from_linear(
            module,
            split_dim=split_dim,
            eff_bit=eff_bit,
            residual=residual,
            dtype=dtype,
            min_split_dim=min_split_dim,
            scale_iters=scale_iters,
            seed=seed,
            quantize_on_forward=quantize_on_forward,
            quant_func=quant_func,
            use_itq=use_itq,
            itq_n_iter=itq_n_iter,
        )
        # Replace immediately and materialize the new factors so the dense
        # weight and the (lazy) SVD graph for this layer can be freed before
        # the next one is built. Without this, all layers' SVD graphs and
        # weights stay alive at once and big models can OOM.
        model.update_modules(tree_unflatten([(path, layer)]))
        mx.eval(layer.parameters())
        del module
        infos.append(
            {
                "path": path,
                "in_features": layer.input_dims,
                "out_features": layer.output_dims,
                "split_dim": layer.split_dim,
                "residual": layer.residual,
                "seconds": getattr(layer, "_init_seconds", 0.0),
            }
        )
    return infos


def unpack_model(model: nn.Module) -> List[str]:
    """Turn packed LittleBit layers back into trainable ones (in place).

    Use this to continue QAT from an existing LittleBit checkpoint::

        model, _ = load_littlebit_model(path)
        unpack_model(model)
        prepare_qat(model)
    """
    modules = list(model.named_modules())
    fused_paths = [
        path
        for path, module in modules
        if isinstance(module, FusedLittleBitPackedLinear)
    ]
    skip = tuple(path + "." for path in fused_paths)

    updates = []
    for path, module in modules:
        if any(path.startswith(prefix) for prefix in skip):
            continue
        if isinstance(module, LittleBitPackedLinear):
            updates.append((path, module.to_trainable()))
        elif isinstance(module, FusedLittleBitPackedLinear):
            subs = [
                sub.to_trainable()
                if isinstance(sub, LittleBitPackedLinear)
                else sub
                for sub in module.layers
            ]
            updates.append((path, FusedLittleBitPackedLinear(subs)))
    if updates:
        model.update_modules(tree_unflatten(updates))
    return [path for path, _ in updates]


# ---------------------------------------------------------------------------
# QAT helpers
# ---------------------------------------------------------------------------
def prepare_qat(
    model: nn.Module,
    train_factors: bool = True,
    train_scales: bool = True,
    train_bias: bool = False,
) -> List[str]:
    """Freeze everything except LittleBit factors/scales and enable QAT.

    This is the MLX-idiomatic replacement for a dedicated QAT trainer: after
    it returns, ``model.trainable_parameters()`` contains exactly the
    quantization-aware parameters, so ``nn.value_and_grad`` and any optimizer
    work as usual.

    Args:
        model: Model already converted by :func:`quantize_model` or
            :func:`unpack_model`.
        train_factors: Train the latent ``U``/``V`` matrices.
        train_scales: Train ``u1``/``u2``/``v1``/``v2``.
        train_bias: Also train each converted layer's bias.

    Returns:
        Paths of the LittleBit layers that were prepared.
    """
    model.freeze()
    prepared = []

    def _prepare(path, module):
        if not isinstance(module, LittleBitTrainableLinear):
            return
        keys = []
        if train_factors:
            keys += list(_FACTOR_KEYS)
            if module.residual:
                keys += [f"{k}_R" for k in _FACTOR_KEYS]
        if train_scales:
            keys += list(_SCALE_KEYS)
            if module.residual:
                keys += [f"{k}_R" for k in _SCALE_KEYS]
        if train_bias and "bias" in module:
            keys.append("bias")
        if keys:
            module.unfreeze(recurse=False, keys=keys)
        module.quantize_on_forward = True
        prepared.append(path)

    model.apply_to_modules(_prepare)
    return prepared


def set_qat(model: nn.Module, enabled: bool = True) -> None:
    """Toggle straight-through binarization on all converted layers."""

    def _set(_, module):
        if isinstance(module, LittleBitTrainableLinear):
            module.quantize_on_forward = bool(enabled)

    model.apply_to_modules(_set)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))


# ---------------------------------------------------------------------------
# Checkpoint export / import of the HF LittleBit layout
# ---------------------------------------------------------------------------
def _packed_entries_from_trainable(
    prefix: str,
    layer: LittleBitTrainableLinear,
    dtype: mx.Dtype,
) -> Dict[str, mx.array]:
    entries: Dict[str, mx.array] = {}
    out_dims, in_dims = layer.output_dims, layer.input_dims
    factors = layer.packed_factors()
    for branch in range(layer.branches):
        sfx = "_R" if branch else ""
        f = factors[sfx]
        entries[f"{prefix}.U{sfx}_packed"] = pack_binary(f["U"])
        entries[f"{prefix}.V{sfx}_packed"] = pack_binary(f["V"])
        entries[f"{prefix}.U{sfx}_shape"] = mx.array(
            [out_dims, layer.split_dim], dtype=mx.int64
        )
        entries[f"{prefix}.V{sfx}_shape"] = mx.array(
            [layer.split_dim, in_dims], dtype=mx.int64
        )
        entries[f"{prefix}.u1{sfx}"] = f["u1"].astype(dtype)
        entries[f"{prefix}.u2{sfx}"] = f["u2"].astype(dtype)
        entries[f"{prefix}.v1{sfx}"] = f["v1"].astype(dtype)
        entries[f"{prefix}.v2{sfx}"] = f["v2"].astype(dtype)
    return entries


def _packed_entries_from_packed(
    prefix: str,
    layer: LittleBitPackedLinear,
    dtype: mx.Dtype,
) -> Dict[str, mx.array]:
    """Serialize a packed layer, splitting the fused ``v1*u2`` scale.

    The product is what the kernels use; writing ``v1 = v1u2`` and ``u2 = 1``
    keeps the checkpoint mathematically identical to the loaded one.
    """
    entries: Dict[str, mx.array] = {}
    out_dims, in_dims = layer.output_dims, layer.input_dims
    for branch in range(layer.branches):
        sfx = "_R" if branch else ""
        # Already packed: copy the words instead of unpacking/re-packing.
        entries[f"{prefix}.U{sfx}_packed"] = layer.U_packed[branch].view(mx.int32)
        entries[f"{prefix}.V{sfx}_packed"] = layer.V_packed[branch].view(mx.int32)
        entries[f"{prefix}.U{sfx}_shape"] = mx.array(
            [out_dims, layer.split_dim], dtype=mx.int64
        )
        entries[f"{prefix}.V{sfx}_shape"] = mx.array(
            [layer.split_dim, in_dims], dtype=mx.int64
        )
        entries[f"{prefix}.u1{sfx}"] = layer.u1[branch].astype(dtype)
        entries[f"{prefix}.u2{sfx}"] = mx.ones(
            (layer.split_dim,), dtype=dtype
        )
        entries[f"{prefix}.v1{sfx}"] = layer.v1u2[branch].astype(dtype)
        entries[f"{prefix}.v2{sfx}"] = layer.v2[branch].astype(dtype)
    return entries


def _quantization_config(model: nn.Module) -> Optional[Dict]:
    """Describe group-quantized dense modules (e.g. a quantized head).

    LittleBit leaves embeddings/``lm_head`` dense, but users may quantize them
    with ``nn.quantize`` (``head_bits=...``). Saving must record that in
    ``config.json`` so the loader recreates the same module types before
    loading their scales/biases.
    """
    entries = {}
    for path, module in model.named_modules():
        if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            entries[path] = {
                "group_size": module.group_size,
                "bits": module.bits,
                "mode": module.mode,
            }
    if not entries:
        return None
    value = next(iter(entries.values()))
    config = {
        "group_size": value["group_size"],
        "bits": value["bits"],
        "mode": value["mode"],
    }
    if len({tuple(e.values()) for e in entries.values()}) > 1:
        config.update(entries)  # per-layer overrides, mlx-lm style
    return config


def has_littlebit_layers(model: nn.Module) -> bool:
    """``True`` when ``model`` contains an instantiated LittleBit linear."""
    return any(
        isinstance(
            module,
            (LittleBitTrainableLinear, LittleBitPackedLinear,
             FusedLittleBitPackedLinear),
        )
        for _, module in model.named_modules()
    )


def littlebit_state(
    model: nn.Module,
    dtype: mx.Dtype = mx.bfloat16,
) -> Tuple[Dict[str, mx.array], List[Dict]]:
    """Return ``(weights, converted)`` in the HF LittleBit tensor layout.

    Every parameter of the model is kept as-is (embeddings, norms, dense
    head), except the parameters belonging to converted LittleBit layers,
    which are replaced by ``U_packed`` / ``V_packed`` / scale entries.
    """
    weights = dict(tree_flatten(model.parameters()))
    converted: List[Dict] = []
    factor_params = set(
        f"{prefix}{sfx}"
        for prefix in _LEAF_NAMES
        for sfx in ("", "_R")
    )

    modules = list(model.named_modules())
    fused_paths = [
        path
        for path, module in modules
        if isinstance(module, FusedLittleBitPackedLinear)
    ]
    skip = tuple(path + "." for path in fused_paths)

    def _add(prefix: str, module) -> None:
        if isinstance(module, LittleBitTrainableLinear):
            entries.update(_packed_entries_from_trainable(prefix, module, dtype))
        else:
            entries.update(_packed_entries_from_packed(prefix, module, dtype))
        if "bias" in module:
            entries[f"{prefix}.bias"] = module["bias"].astype(dtype)
        converted.append(
            {
                "path": prefix,
                "split_dim": module.split_dim,
                "residual": module.residual,
                "in_features": module.input_dims,
                "out_features": module.output_dims,
            }
        )

    entries: Dict[str, mx.array] = {}
    for path, module in modules:
        if any(path.startswith(prefix) for prefix in skip):
            continue
        if isinstance(module, (LittleBitTrainableLinear, LittleBitPackedLinear)):
            _add(path, module)
            for key in [k for k in weights if k.startswith(path + ".")]:
                leaf = key.rsplit(".", 1)[-1]
                if leaf in factor_params or leaf in (
                    "V_packed", "U_packed", "v2", "v1u2", "u1"
                ):
                    del weights[key]
            continue
        if not isinstance(module, FusedLittleBitPackedLinear):
            continue

        # A fused container (e.g. Phi-3 qkv_proj) is re-serialized under the
        # split names the reference trainer uses, so both this loader and the
        # original LittleBit checkpoints can read it, when possible.
        leaf = path.rsplit(".", 1)[-1]
        parent = path[: -len(leaf) - 1] if "." in path else ""
        split_names = _FUSED_TO_SPLIT.get(leaf)
        if split_names and len(split_names) == len(module.layers):
            prefixes = [
                f"{parent}.{name}" if parent else name for name in split_names
            ]
        else:
            prefixes = [
                f"{path}.layers.{i}" for i in range(len(module.layers))
            ]
        for prefix, sub in zip(prefixes, module.layers):
            _add(prefix, sub)
        for key in [k for k in weights if k.startswith(path + ".")]:
            del weights[key]

    weights.update(entries)
    return weights, converted


def save_littlebit_checkpoint(
    save_path,
    model: nn.Module,
    *,
    config=None,
    tokenizer_source=None,
    dtype: mx.Dtype = mx.bfloat16,
    extra_littlebit_config: Optional[Dict] = None,
    max_shard_bytes: int = 4 * 1024**3,
    donate_model: bool = False,
) -> Path:
    """Write ``model`` in the HF LittleBit layout (called by ``save_model``).

    The signature mirrors ``mlx_lm.utils.save_model`` (path first).  The public
    entry point is :func:`mlx_littlebit.save_model`, which picks this path only
    when the model actually contains LittleBit layers.

    Args:
        save_path: Output directory (created if missing).
        model: Model with :class:`LittleBitTrainableLinear` or
            :class:`LittleBitPackedLinear` layers.
        config: Model config dict.  Defaults to ``dataclasses.asdict`` of
            ``model.args`` when available; otherwise no ``config.json`` is
            written (like mlx-lm's ``save_model``, which only writes weights).
        tokenizer_source: Directory to copy tokenizer files from.
        dtype: Dtype for the serialized scale vectors.
        extra_littlebit_config: Extra keys merged into
            ``littlebit_config.json``.
        max_shard_bytes: Split the safetensors file when the estimated size
            exceeds this threshold.  Disabled when ``0``/negative.
        donate_model: Free the model's arrays after writing (upstream
            ``save_model(donate_model=True)`` behavior).

    Returns:
        The output directory.
    """
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    weights, converted = littlebit_state(model, dtype=dtype)
    if not converted:
        raise ValueError("Model has no LittleBit layers to save")

    total_size = sum(v.nbytes for v in weights.values())
    total_parameters = sum(v.size for v in weights.values())

    # Materialize everything before writing so peak memory is predictable.
    mx.eval(list(weights.values()))

    if donate_model:
        model.update(tree_map(lambda _: mx.array([]), model.parameters()))

    weight_map = _save_sharded(save_path, weights, max_shard_bytes)
    del weights

    (save_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": total_size,
                    "total_parameters": total_parameters,
                },
                "weight_map": dict(sorted(weight_map.items())),
            },
            indent=4,
        ),
        encoding="utf-8",
    )

    if config is None:
        args = getattr(model, "args", None)
        if args is not None and dataclasses.is_dataclass(args):
            config = dataclasses.asdict(args)
    if config is not None:
        config = dict(config)
        config.pop("quantization_config", None)
        if "quantization" not in config:
            quantized = _quantization_config(model)
            if quantized:
                config["quantization"] = quantized
        (save_path / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )

    splits = sorted({c["split_dim"] for c in converted})
    residual = any(c["residual"] for c in converted)
    eff_bits = [
        c["split_dim"] * (c["in_features"] + c["out_features"])
        / (c["in_features"] * c["out_features"])
        for c in converted
    ]
    eff_bit = round(sum(eff_bits) / len(eff_bits), 4)
    littlebit_config = {
        "quant_func": "LittleBitLinear",
        "quant_mod": "LittleBitLinear",
        # eff_bit counts one factor pair; eff_bit_total includes the residual
        # pair (the reference trainer uses the same convention).
        "eff_bit": eff_bit,
        "eff_bit_total": round(eff_bit * (2 if residual else 1), 4),
        "split_dim": splits[0] if len(splits) == 1 else splits,
        "residual": residual,
        "converted_layers": len(converted),
        "quantized_by": "mlx-littlebit",
    }
    # Record the training-time initialization choices.  ``quant_func`` above
    # names the checkpoint module type (always LittleBitLinear, as in the HF
    # layout); ``train_quant_func`` preserves which surrogate gradient was
    # used, and ``use_itq``/``itq_n_iter`` the initialization.
    for _, module in model.named_modules():
        if isinstance(module, LittleBitTrainableLinear):
            littlebit_config["train_quant_func"] = getattr(
                module, "quant_func", "SmoothSign"
            )
            littlebit_config["use_itq"] = bool(
                getattr(module, "init_use_itq", False)
            )
            littlebit_config["itq_n_iter"] = int(
                getattr(module, "init_itq_n_iter", 50)
            )
            break
    if extra_littlebit_config:
        littlebit_config.update(extra_littlebit_config)
    (save_path / "littlebit_config.json").write_text(
        json.dumps(littlebit_config, indent=2), encoding="utf-8"
    )

    if tokenizer_source is not None:
        tokenizer_source = Path(tokenizer_source)
        for name in _COPY_FILES:
            candidate = tokenizer_source / name
            if candidate.exists():
                shutil.copy2(candidate, save_path / name)

    return save_path


def _save_sharded(
    save_path: Path,
    weights: Dict[str, mx.array],
    limit: int,
) -> Dict[str, str]:
    """Save tensors to ``model[-XXXXX-of-YYYYY].safetensors`` shards.

    Returns the ``{tensor_name: shard_file_name}`` map for the weight index.
    """
    shards: List[Dict[str, mx.array]] = []
    current: Dict[str, mx.array] = {}
    size = 0
    for key, value in weights.items():
        nbytes = value.nbytes
        if limit and limit > 0 and current and size + nbytes > limit:
            shards.append(current)
            current = {}
            size = 0
        current[key] = value
        size += nbytes
    if current:
        shards.append(current)

    total = len(shards)
    weight_map: Dict[str, str] = {}
    for idx, shard in enumerate(shards):
        name = (
            "model.safetensors"
            if total == 1
            else f"model-{idx + 1:05d}-of-{total:05d}.safetensors"
        )
        mx.save_safetensors(
            str(save_path / name), shard, metadata={"format": "mlx"}
        )
        for key in shard:
            weight_map[key] = name
    return weight_map


__all__ = [
    "LoRALittleBitLinear",
    "LittleBitTrainableLinear",
    "apply_lora",
    "binarize",
    "binarize_ste",
    "fit_scales",
    "init_factors",
    "littlebit_state",
    "prepare_qat",
    "quantize_model",
    "randomized_svd",
    "remove_lora_layers",
    "save_littlebit_checkpoint",
    "set_qat",
    "split_dim_for_bitrate",
    "trainable_parameter_count",
    "unpack_model",
]
