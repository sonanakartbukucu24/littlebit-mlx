# Derived from SamsungLabs/LittleBit (CC BY-NC 4.0) through the littlebit-mlx port.

"""LittleBit sub-1-bit linear layers (https://github.com/SamsungLabs/LittleBit).

A LittleBit layer approximates a weight W with two sign matrices and four
scale vectors, plus an optional residual pair of the same form:

    W ~= diag(u1) sign(U) diag(u2 * v1) sign(V) diag(v2)

Checkpoints from the PyTorch LittleBit code keep U and V bit-packed
(``<path>.U_packed`` / ``<path>.U_shape``) next to the scales.
"""

import math
import re
import warnings
from collections import defaultdict

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .kernels import MAX_GEMV_ROWS, binary_gemm, binary_gemv, binary_gemv_sum

__all__ = [
    "LittleBitLinear",
    "is_littlebit_checkpoint",
    "littlebit_quantize",
    "pack_signs",
    "unpack_signs",
]

MODES = ("packed", "folded")

# Largest folded weight value that fp16 accepts, with headroom for the matmuls.
FP16_SAFE_MAX = 1e4

_SHIFTS = None


def _shifts():
    global _SHIFTS
    if _SHIFTS is None:
        _SHIFTS = mx.arange(32, dtype=mx.uint32)
    return _SHIFTS


def as_uint32(packed: mx.array) -> mx.array:
    if packed.dtype == mx.uint32:
        return packed
    if packed.dtype != mx.int32:
        raise TypeError(f"Packed words must be int32 or uint32, got {packed.dtype}")
    return packed.view(mx.uint32)


def unpack_signs(packed: mx.array, n_cols: int, dtype=mx.float32) -> mx.array:
    """Packed words (..., words) -> (..., n_cols) array of -1 and +1."""
    p = as_uint32(packed)
    bits = (p[..., None] >> _shifts()) & 1
    bits = bits.reshape(*p.shape[:-1], p.shape[-1] * 32)[..., :n_cols]
    return 1 - 2 * bits.astype(dtype)


def pack_signs(x: mx.array) -> mx.array:
    """sign(x), with 0 -> +1, packed into uint32 words."""
    *lead, n_cols = x.shape
    words = (n_cols + 31) // 32
    bits = (x < 0).astype(mx.uint32)
    if pad := words * 32 - n_cols:
        bits = mx.concatenate([bits, mx.zeros((*lead, pad), dtype=mx.uint32)], axis=-1)
    bits = bits.reshape(*lead, words, 32)
    return (bits << _shifts()).sum(axis=-1).astype(mx.uint32)


def _primal(primals):
    return primals[0] if isinstance(primals, (tuple, list)) else primals


def _row(v):
    return v.reshape(-1).astype(mx.float32)


def _balance_pow2(W_in, W_out):
    # Moving a power of two between the factors does not change their product.
    max_in = mx.abs(W_in).max(axis=(1, 2)).tolist()
    max_out = mx.abs(W_out).max(axis=(1, 2)).tolist()
    shifts = [
        round(0.5 * (math.log2(a) - math.log2(b))) if a > 0 and b > 0 else 0
        for a, b in zip(max_in, max_out)
    ]
    scale = mx.array([2.0**k for k in shifts], dtype=mx.float32)[:, None, None]
    return W_in / scale, W_out * scale


class LittleBitLinear(nn.Module):
    """LittleBit linear layer for inference.

    The main and residual pairs are stacked on a leading branch axis G.

    Args:
        mode: ``"packed"`` keeps the factors at 1 bit and uses Metal kernels.
            ``"folded"`` stores dense ``W_in`` and ``W_out`` (faster prefill,
            16x the memory), like ``fold_for_inference`` in the PyTorch code.
    """

    def __init__(
        self,
        V_packed: mx.array,
        U_packed: mx.array,
        v2: mx.array,
        v1u2: mx.array,
        u1: mx.array,
        in_features: int,
        out_features: int,
        bias: mx.array = None,
        mode: str = "packed",
        dtype=mx.bfloat16,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.in_features = in_features
        self.out_features = out_features
        self.split_dim = V_packed.shape[1]
        self.branches = V_packed.shape[0]
        self.mode = mode
        self.dtype = dtype

        self.v2 = v2.astype(dtype)[:, None, :]
        self.v1u2 = v1u2.astype(mx.float32)[:, None, :]
        self.u1 = u1.astype(mx.float32)
        if bias is not None:
            self.bias = bias.astype(dtype)

        folded = self._fold(V_packed, U_packed) if mode == "folded" else None
        if mode == "folded" and folded is None:
            # The PyTorch code does not fold in fp16 for the same reason.
            warnings.warn(
                f"LittleBitLinear({in_features}->{out_features}): folded weights "
                "do not fit in fp16. This layer uses packed mode."
            )
            self.mode = "packed"
        if folded is None:
            self.V_packed = V_packed
            self.U_packed = U_packed
        else:
            self.W_in, self.W_out = folded

    @classmethod
    def from_checkpoint(cls, tensors: dict, mode="packed", dtype=mx.bfloat16):
        """Make a layer from the tensors of one PyTorch LittleBitLinear."""
        residual = "V_R_packed" in tensors or "V_R" in tensors
        Vs, Us, v2s, v1u2s, u1s = [], [], [], [], []
        for sfx in ("", "_R") if residual else ("",):
            if f"V{sfx}_packed" in tensors:
                s, in_f = tensors[f"V{sfx}_shape"].tolist()
                out_f, s2 = tensors[f"U{sfx}_shape"].tolist()
                V = as_uint32(tensors[f"V{sfx}_packed"])
                U = as_uint32(tensors[f"U{sfx}_packed"])
            else:
                s, in_f = tensors[f"V{sfx}"].shape
                out_f, s2 = tensors[f"U{sfx}"].shape
                V = pack_signs(tensors[f"V{sfx}"])
                U = pack_signs(tensors[f"U{sfx}"])
            if s != s2:
                raise ValueError(f"split_dim mismatch: V has {s}, U has {s2}")
            Vs.append(V)
            Us.append(U)
            v2s.append(_row(tensors[f"v2{sfx}"]))
            v1u2s.append(_row(tensors[f"v1{sfx}"]) * _row(tensors[f"u2{sfx}"]))
            u1s.append(_row(tensors[f"u1{sfx}"]))
        return cls(
            mx.stack(Vs),
            mx.stack(Us),
            mx.stack(v2s),
            mx.stack(v1u2s),
            mx.stack(u1s),
            in_features=int(in_f),
            out_features=int(out_f),
            bias=tensors.get("bias"),
            mode=mode,
            dtype=dtype,
        )

    def _fold(self, V_packed, U_packed):
        Vq = unpack_signs(V_packed, self.in_features)
        Uq = unpack_signs(U_packed, self.split_dim)
        W_in = self.v1u2.transpose(0, 2, 1) * Vq * self.v2.astype(mx.float32)
        W_out = self.u1[:, :, None] * Uq
        if self.dtype == mx.float16:
            W_in, W_out = _balance_pow2(W_in, W_out)
            if max(mx.abs(W_in).max().item(), mx.abs(W_out).max().item()) > FP16_SAFE_MAX:
                return None
        W_in = W_in.reshape(-1, self.in_features)
        W_out = W_out.transpose(1, 0, 2).reshape(self.out_features, -1)
        return W_in.astype(self.dtype), W_out.astype(self.dtype)

    def __call__(self, x):
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        if self.mode == "folded":
            y = (x2 @ self.W_in.T) @ self.W_out.T
        elif self.training:
            y = self._packed_fn()(x2)
        else:
            y = self._packed_forward(x2)
        y = y.astype(x.dtype)
        if "bias" in self:
            y = y + self.bias
        return y.reshape(*lead, self.out_features)

    def _packed_fn(self):
        # The Metal kernels have no autodiff. In training mode (model.train(),
        # as mlx_lm.lora sets it) this gives them the gradient with respect to
        # the input, so LoRA can train layers before a packed one. The packed
        # factors and scales are frozen. Inference skips the wrapper.
        fn = getattr(self, "_fn", None)
        if fn is None:

            @mx.custom_function
            def fn(x2):
                return self._packed_forward(x2)

            @fn.vjp
            def _vjp(primals, cotangent, output):
                return self._packed_input_grad(cotangent).astype(_primal(primals).dtype)

            object.__setattr__(self, "_fn", fn)
        return fn

    def _packed_input_grad(self, cotangent):
        c = cotangent.astype(mx.float32)[None] * self.u1[:, None, :]
        g = c @ unpack_signs(self.U_packed, self.split_dim)
        g = (g * self.v1u2) @ unpack_signs(self.V_packed, self.in_features)
        return (g * self.v2.astype(mx.float32)).sum(axis=0)

    def dense_weight(self):
        """The (out, in) weight that the layer applies, in float32."""
        if self.mode == "folded":
            return self.W_out.astype(mx.float32) @ self.W_in.astype(mx.float32)
        Uq = unpack_signs(self.U_packed, self.split_dim) * self.u1[:, :, None]
        Vq = unpack_signs(self.V_packed, self.in_features) * self.v1u2.transpose(0, 2, 1)
        return (Uq @ (Vq * self.v2.astype(mx.float32))).sum(axis=0)

    def to_lora(self, r=8, scale=20.0, dropout=0.0):
        """mlx-lm's ``linear_to_lora_layers`` calls this (``mlx_lm.lora``)."""
        from .lora import LoRALittleBitLinear

        return LoRALittleBitLinear(self, r=r, scale=scale, dropout=dropout)

    def _packed_forward(self, x2):
        if x2.shape[0] <= MAX_GEMV_ROWS:
            xs = x2.astype(self.dtype)[None] * self.v2
            h = binary_gemv(xs, self.V_packed, self.in_features) * self.v1u2
            y = binary_gemv_sum(h, self.U_packed, self.split_dim, self.u1)
        else:
            # fp16 keeps the intermediate in fp32, as it can leave the fp16 range.
            h_dtype = mx.bfloat16 if self.dtype == mx.bfloat16 else mx.float32
            h = binary_gemm(
                x2.astype(self.dtype),
                self.V_packed,
                self.in_features,
                in_scale=self.v2[:, 0, :],
                out_scale=self.v1u2[:, 0, :],
                out_dtype=h_dtype,
            )
            y = binary_gemm(
                h,
                self.U_packed,
                self.split_dim,
                out_scale=self.u1,
                sum_branches=True,
                out_dtype=self.dtype,
            )
        return y


class ConcatLinear(nn.Module):
    """Concatenates the outputs of LittleBit q/k/v layers for a fused qkv_proj."""

    def __init__(self, parts):
        super().__init__()
        self.parts = list(parts)

    def __call__(self, x):
        return mx.concatenate([p(x) for p in self.parts], axis=-1)


_LB_KEY = re.compile(
    r"^(?P<prefix>.+)\.(?P<name>[UV](?:_R)?_(?:packed|shape)|[UV](?:_R)?"
    r"|(?:u1|u2|v1|v2)(?:_R)?|_eff_bit_target|_split_dim_final|_eff_bit_actual)$"
)


def _group_littlebit(weights: dict) -> dict:
    groups = defaultdict(dict)
    for key, value in weights.items():
        if m := _LB_KEY.match(key):
            groups[m["prefix"]][m["name"]] = value
    return {
        p: t for p, t in groups.items() if "V_packed" in t or ("V" in t and "v2" in t)
    }


def is_littlebit_checkpoint(config: dict, weights: dict) -> bool:
    if config.get("quant_mod") == "LittleBitLinear":
        return True
    return any(k.endswith(".V_packed") for k in weights)


def _parent(model, path):
    obj = model
    *head, last = path.split(".")
    for p in head:
        obj = obj[int(p)] if isinstance(obj, list) else obj.get(p)
        if obj is None:
            return None, last
    return obj, last


def _set(parent, name, module):
    if isinstance(parent, list):
        parent[int(name)] = module
    else:
        setattr(parent, name, module)


def littlebit_quantize(model: nn.Module, weights: dict, config: dict):
    """Replace the modules that have LittleBit weights with LittleBit layers.

    Returns the model and the weights, with the LittleBit tensors replaced by
    the parameters of the new layers. ``config["littlebit_mode"]`` selects
    ``"packed"`` (default) or ``"folded"``.
    """
    mode = config.get("littlebit_mode", "packed")
    floats = [v.dtype for v in weights.values() if mx.issubdtype(v.dtype, mx.floating)]
    dtype = max(set(floats), key=floats.count) if floats else mx.bfloat16

    layers = _group_littlebit(weights)
    for prefix, tensors in layers.items():
        for name in tensors:
            weights.pop(f"{prefix}.{name}")
        if (bias := weights.pop(f"{prefix}.bias", None)) is not None:
            tensors["bias"] = bias

    fused = defaultdict(dict)
    for prefix, tensors in layers.items():
        layer = LittleBitLinear.from_checkpoint(tensors, mode=mode, dtype=dtype)
        if (lora_a := weights.pop(f"{prefix}.lora_a", None)) is not None:
            # A LoRA adapter fused by this package (the scale is in lora_b).
            from .lora import LoRALittleBitLinear

            layer = LoRALittleBitLinear(layer, r=lora_a.shape[1], scale=1.0)
            layer.lora_a = lora_a
            layer.lora_b = weights.pop(f"{prefix}.lora_b")
        parent, name = _parent(model, prefix)
        if parent is not None and (isinstance(parent, list) or name in parent):
            _set(parent, name, layer)
            path = prefix
        elif name in ("q_proj", "k_proj", "v_proj"):
            # PyTorch LittleBit splits fused qkv projections (Phi-3) into q, k, v.
            fused[prefix.rsplit(".", 1)[0]][name] = layer
            continue
        else:
            raise ValueError(f"The model has no module {prefix} for LittleBit weights")
        weights.update({f"{path}.{k}": v for k, v in tree_flatten(layer.parameters())})

    for parent_path, parts in fused.items():
        parent, _ = _parent(model, parent_path + ".qkv_proj")
        if parent is None or "qkv_proj" not in parent or set(parts) != {"q_proj", "k_proj", "v_proj"}:
            raise ValueError(f"Cannot place LittleBit q/k/v layers under {parent_path}")
        concat = ConcatLinear([parts["q_proj"], parts["k_proj"], parts["v_proj"]])
        parent.qkv_proj = concat
        weights.update(
            {f"{parent_path}.qkv_proj.{k}": v for k, v in tree_flatten(concat.parameters())}
        )
    return model, weights
