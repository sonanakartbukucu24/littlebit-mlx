# Derived from SamsungLabs/LittleBit (CC BY-NC 4.0) through the littlebit-mlx port.

"""LoRA adapters on LittleBit layers.

``mlx_lm.lora`` finds LittleBit layers through their ``to_lora`` method, so
fine-tuning a LittleBit model works with mlx-lm's own trainer. The adapter
names and shapes are those of ``mlx_lm.tuner.lora.LoRALinear``.

``fuse()`` keeps the model at 1 bit: the adapter stays a small 16-bit side
branch (``lora_a``, ``lora_b``) next to the packed factors, with its scale
folded into ``lora_b``. ``fuse(dequantize=True)`` gives a dense ``nn.Linear``.
"""

import math

import mlx.core as mx
import mlx.nn as nn


class LoRALittleBitLinear(nn.Module):
    def __init__(self, linear: nn.Module, r: int = 8, scale: float = 20.0, dropout: float = 0.0):
        super().__init__()
        self.linear = linear
        in_f, out_f = linear.in_features, linear.out_features
        self.scale = scale
        self.dropout = nn.Dropout(p=dropout)
        bound = 1 / math.sqrt(in_f)
        self.lora_a = mx.random.uniform(low=-bound, high=bound, shape=(in_f, r))
        self.lora_b = mx.zeros((r, out_f))

    @property
    def in_features(self):
        return self.linear.in_features

    @property
    def out_features(self):
        return self.linear.out_features

    def __call__(self, x):
        y = self.linear(x)
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).astype(x.dtype)

    def adapter_weight(self):
        """The (out, in) update that the adapter adds to the layer."""
        return self.scale * (self.lora_a.astype(mx.float32) @ self.lora_b.astype(mx.float32)).T

    def fuse(self, dequantize: bool = False):
        if dequantize:
            base = self.linear
            W = base.dense_weight() + self.adapter_weight()
            has_bias = "bias" in base
            fused = nn.Linear(self.in_features, self.out_features, bias=has_bias)
            dtype = getattr(base, "dtype", mx.bfloat16)
            fused.weight = W.astype(dtype)
            if has_bias:
                fused.bias = base.bias
            return fused
        fused = LoRALittleBitLinear(self.linear, r=self.lora_a.shape[1], scale=1.0)
        fused.lora_a = self.lora_a
        fused.lora_b = (self.scale * self.lora_b.astype(mx.float32)).astype(self.lora_b.dtype)
        return fused
