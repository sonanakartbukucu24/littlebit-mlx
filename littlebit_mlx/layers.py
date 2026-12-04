"""LittleBitLinear for MLX (inference).

Port of quantization/modules/littlebit.py. A trained LittleBit layer is

    W ~= diag(u1) Uq diag(u2 * v1) Vq diag(v2)   (+ the same for the residual pair)

with Uq (out x s) and Vq (s x in) in {-1, +1}. The forward pass is

    y = ((((x * v2) @ Vq^T) * (v1 * u2)) @ Uq^T) * u1  [+ residual] [+ bias]

The main and residual pairs share their shapes, so they are stored stacked
along a leading "branch" axis G (1, or 2 with residual).

Three execution modes:
  * "packed" (default): factors stay 1-bit. Small batches (decode) go through
    the SIMD-group Metal kernel in kernels.py; larger batches (prefill) through
    the tiled Metal GEMM, which unpacks bits tile by tile in threadgroup memory.
    No dense copy of the weights is made in either case.
  * "folded": scales are merged into dense W_in / W_out at load time, like the
    PyTorch fold_for_inference(). Fastest, but the factors take 16 bits each.
"""

import math
import warnings

import mlx.core as mx
import mlx.nn as nn

from .kernels import MAX_M, binary_matmul, binary_matmul_sum, binary_matmul_tiled
from .packing import as_uint32, pack_signs, unpack_signs

MODES = ("packed", "folded")

# Largest folded weight magnitude accepted in fp16. Well below the fp16 limit
# (65504) so that x @ W_in.T and h @ W_out.T keep headroom as well.
FP16_SAFE_MAX = 1e4


def _row(v: mx.array) -> mx.array:
    """(1, n) or (n,) -> (n,)"""
    return v.reshape(-1)


class LittleBitLinear(nn.Module):
    def __init__(
        self,
        V_packed: mx.array,  # (G, s, ceil(in/32)) uint32
        U_packed: mx.array,  # (G, out, ceil(s/32)) uint32
        v2: mx.array,  # (G, in)
        v1u2: mx.array,  # (G, s)
        u1: mx.array,  # (G, out)
        in_features: int,
        out_features: int,
        bias: mx.array | None = None,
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
        self.u1 = u1.astype(mx.float32)  # (G, out)
        if bias is not None:
            self.bias = bias.astype(dtype)

        folded = None
        if mode == "folded":
            folded = self._fold(V_packed, U_packed, dtype)
            if folded is None:
                # Like the PyTorch fold_for_inference(), fp16 does not fold when it
                # is unsafe; the packed path accumulates in fp32 instead.
                warnings.warn(
                    f"LittleBitLinear({in_features}->{out_features}): folded weights exceed "
                    f"the fp16-safe range even after balancing; using packed mode for this layer.",
                    stacklevel=2,
                )
                self.mode = "packed"
        if folded is None:
            self.V_packed = V_packed
            self.U_packed = U_packed
        else:
            self.W_in, self.W_out = folded
        self.freeze()

    # ------------------------------------------------------------------ build
    @classmethod
    def from_checkpoint(cls, tensors: dict, residual: bool, mode="packed", dtype=mx.bfloat16):
        """Build from one layer's checkpoint tensors (names as in the PyTorch state_dict).

        Accepts the packed format (U_packed/U_shape, ...) written by LittleBit's
        state_dict() and legacy unpacked checkpoints (float U, V, ...).
        """
        suffixes = ["", "_R"] if residual else [""]
        Vs, Us, v2s, v1u2s, u1s = [], [], [], [], []
        in_f = out_f = None
        for sfx in suffixes:
            if f"V{sfx}_packed" in tensors:
                s, in_f = (int(t) for t in tensors[f"V{sfx}_shape"].tolist())
                out_f, s2 = (int(t) for t in tensors[f"U{sfx}_shape"].tolist())
                V = as_uint32(tensors[f"V{sfx}_packed"])
                U = as_uint32(tensors[f"U{sfx}_packed"])
            else:  # legacy: latent float factors, binarise here
                s, in_f = tensors[f"V{sfx}"].shape
                out_f, s2 = tensors[f"U{sfx}"].shape
                V = pack_signs(tensors[f"V{sfx}"])
                U = pack_signs(tensors[f"U{sfx}"])
            if s != s2:
                raise ValueError(f"split_dim mismatch: V has {s}, U has {s2}")
            Vs.append(V)
            Us.append(U)
            v2s.append(_row(tensors[f"v2{sfx}"]).astype(mx.float32))
            v1u2s.append(
                _row(tensors[f"v1{sfx}"]).astype(mx.float32) * _row(tensors[f"u2{sfx}"]).astype(mx.float32)
            )
            u1s.append(_row(tensors[f"u1{sfx}"]).astype(mx.float32))
        return cls(
            mx.stack(Vs),
            mx.stack(Us),
            mx.stack(v2s),
            mx.stack(v1u2s),
            mx.stack(u1s),
            in_features=in_f,
            out_features=out_f,
            bias=tensors.get("bias"),
            mode=mode,
            dtype=dtype,
        )

    def _fold(self, V_packed, U_packed, dtype):
        """W_in (G*s, in) = v1u2 * Vq * v2, W_out (out, G*s) = u1 * Uq; branches concatenated.

        For fp16, each branch is rebalanced by a power of two (W_in / 2^k,
        W_out * 2^k: exact, the product is unchanged) so both matrices sit in
        the middle of the fp16 range. Returns None if they still do not fit.
        """
        s = self.split_dim
        Vq = unpack_signs(V_packed, self.in_features, mx.float32)  # (G, s, in)
        Uq = unpack_signs(U_packed, s, mx.float32)  # (G, out, s)
        W_in = self.v1u2.transpose(0, 2, 1) * Vq * self.v2.astype(mx.float32)
        W_out = self.u1[:, :, None] * Uq
        if dtype == mx.float16:
            W_in, W_out = _balance_pow2(W_in, W_out)
            if max(mx.abs(W_in).max().item(), mx.abs(W_out).max().item()) > FP16_SAFE_MAX:
                return None
        W_in = W_in.reshape(-1, self.in_features)
        W_out = W_out.transpose(1, 0, 2).reshape(self.out_features, -1)
        return W_in.astype(dtype), W_out.astype(dtype)

    # ---------------------------------------------------------------- forward
    def __call__(self, x: mx.array) -> mx.array:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        M = x2.shape[0]

        if self.mode == "folded":
            y = (x2 @ self.W_in.T) @ self.W_out.T
        elif M <= MAX_M:
            y = self._forward_kernel(x2)
        else:
            y = self._forward_tiled(x2)

        y = y.astype(x.dtype)
        if "bias" in self:
            y = y + self.bias
        return y.reshape(*lead, self.out_features)

    def _forward_kernel(self, x2):
        xs = x2.astype(self.dtype)[None] * self.v2  # (G, M, in)
        h = binary_matmul(xs, self.V_packed, self.in_features) * self.v1u2  # (G, M, s) f32
        # Stage 2: branches, u1 and the branch sum in one kernel (see binary_matmul_sum).
        return binary_matmul_sum(h, self.U_packed, self.split_dim, self.u1)  # (M, out) f32

    def _forward_tiled(self, x2):
        # Two fused launches: scales and the branch sum happen inside the kernel.
        # Accumulation is fp32, so the +-1 sums cannot overflow fp16 (what the
        # PyTorch _compute_forward_fp16 works around). The intermediate h is
        # bf16 for bf16 models, like the PyTorch bf16 forward; fp16 keeps it in
        # fp32 because h can exceed the fp16 range.
        x2 = x2.astype(self.dtype)
        h_dtype = mx.bfloat16 if self.dtype == mx.bfloat16 else mx.float32
        h = binary_matmul_tiled(
            x2, self.V_packed, self.in_features,
            xscale=self.v2[:, 0, :], wscale=self.v1u2[:, 0, :], out_dtype=h_dtype,
        )  # (G, M, s)
        return binary_matmul_tiled(
            h, self.U_packed, self.split_dim,
            wscale=self.u1, sum_branches=True, out_dtype=self.dtype,
        )  # (M, out)

    # ----------------------------------------------------------------- misc
    @property
    def bits_per_weight(self) -> float:
        """Effective bits of the stored layer, as LittleBit's _compute_eff_bits counts them."""
        a, b, s, G = self.in_features, self.out_features, self.split_dim, self.branches
        num = G * s * (a + b + 16) + 16 * G * (a + b)
        return num / (a * b)

    def _extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"split_dim={self.split_dim}, residual={self.branches == 2}, mode={self.mode}, "
            f"bias={'bias' in self}"
        )


def _balance_pow2(W_in: mx.array, W_out: mx.array):
    """Per branch g, move a power of two from the larger of W_in[g] / W_out[g] to the other.

    W_out[g] @ W_in[g] is unchanged exactly (scaling by 2^k only shifts exponents).
    """
    max_in = mx.abs(W_in).max(axis=(1, 2)).tolist()
    max_out = mx.abs(W_out).max(axis=(1, 2)).tolist()
    shifts = []
    for a, b in zip(max_in, max_out):
        shifts.append(round(0.5 * (math.log2(a) - math.log2(b))) if a > 0 and b > 0 else 0)
    scale = mx.array([2.0 ** k for k in shifts], dtype=mx.float32)[:, None, None]
    return W_in / scale, W_out * scale


class ConcatLinear(nn.Module):
    """Concatenates several layers' outputs; stands in for a fused projection.

    LittleBit splits Phi-3/Phi-4's fused qkv_proj into q/k/v before
    quantising (quantization/modules/attention.py). mlx-lm's Phi-3 expects
    qkv_proj, so this rebuilds it from the three LittleBit layers.
    """

    def __init__(self, parts):
        super().__init__()
        self.parts = list(parts)

    def __call__(self, x):
        return mx.concatenate([p(x) for p in self.parts], axis=-1)
