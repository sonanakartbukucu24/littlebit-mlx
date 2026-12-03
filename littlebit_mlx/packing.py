"""LittleBit 1-bit packing format, ported to MLX.

The PyTorch implementation (quantization/utils/binary_packer.py) stores a
{-1,+1} matrix of shape (rows, cols) as int32 words of shape
(rows, ceil(cols / 32)), "lsb_first": bit j of word w holds column 32*w + j,
with +1 -> 0 and -1 -> 1. Padding columns are +1 (bit 0).
"""

import mlx.core as mx

_SHIFTS = None


def _shifts():
    global _SHIFTS
    if _SHIFTS is None:
        _SHIFTS = mx.arange(32, dtype=mx.uint32)
    return _SHIFTS


def as_uint32(packed: mx.array) -> mx.array:
    """Reinterpret the int32 words of a checkpoint as uint32 (bit pattern unchanged)."""
    if packed.dtype == mx.uint32:
        return packed
    if packed.dtype != mx.int32:
        raise TypeError(f"packed words must be int32/uint32, got {packed.dtype}")
    return packed.view(mx.uint32)


def unpack_signs(packed: mx.array, n_cols: int, dtype=mx.float32) -> mx.array:
    """(..., words) packed -> (..., n_cols) array of -1/+1 in `dtype`."""
    p = as_uint32(packed)
    bits = (p[..., None] >> _shifts()) & 1
    bits = bits.reshape(*p.shape[:-1], p.shape[-1] * 32)[..., :n_cols]
    return 1 - 2 * bits.astype(dtype)


def pack_signs(x: mx.array) -> mx.array:
    """Binarise `x` like LittleBit (sign with 0 -> +1) and pack to uint32 words."""
    *lead, n_cols = x.shape
    words = (n_cols + 31) // 32
    bits = (x < 0).astype(mx.uint32)
    pad = words * 32 - n_cols
    if pad:
        bits = mx.concatenate([bits, mx.zeros((*lead, pad), dtype=mx.uint32)], axis=-1)
    bits = bits.reshape(*lead, words, 32)
    return (bits << _shifts()).sum(axis=-1).astype(mx.uint32)
