"""Packing helpers for LittleBit binary latent factors.

LittleBit stores each binarized latent factor ``U`` / ``V`` as a bit-packed
``int32`` matrix (32 consecutive ``{-1, +1}`` values per word, least
significant bit first), exactly like
``LittleBit/quantization/utils/binary_packer.py``.  Rows are zero-padded to a
multiple of 32 with ``+1`` (which becomes bit ``0``).
"""

from typing import Sequence

import mlx.core as mx

_BITS_PER_WORD = 32


def _shifts() -> mx.array:
    return mx.arange(_BITS_PER_WORD, dtype=mx.int32)


def _shape_tuple(shape) -> tuple[int, int]:
    # ``*_shape`` tensors are stored as int64 (torch.long).  Accept both an
    # mlx array and a plain Python sequence.
    if isinstance(shape, mx.array):
        values = shape.tolist()
    else:
        values = list(shape)
    if len(values) != 2:
        raise ValueError(f"Expected a 2-D shape, got {values!r}")
    return int(values[0]), int(values[1])


def pack_binary(tensor) -> mx.array:
    """Pack a ``{-1, +1}`` matrix into little-endian ``int32`` words.

    Args:
        tensor: A 2-D array (``mlx.core.array`` or anything convertible to one)
            whose entries are exactly ``-1`` or ``+1``.

    Returns:
        ``int32`` array of shape ``(rows, ceil(cols / 32))``.
    """
    if not isinstance(tensor, mx.array):
        tensor = mx.array(tensor)
    if tensor.ndim != 2:
        raise ValueError(f"Expected a 2-D tensor, got shape {tensor.shape}")

    rows, cols = tensor.shape
    # ``x < 0 -> 1`` matches binarize() (0 and positive -> +1) and, unlike
    # ``(1 - x) // 2``, cannot silently produce out-of-range bit indices for
    # values that are not exactly -1/+1.
    bits = (tensor < 0).astype(mx.uint32)

    words = (cols + _BITS_PER_WORD - 1) // _BITS_PER_WORD
    pad = words * _BITS_PER_WORD - cols
    if pad:
        # Padding with +1 (bit 0) matches the reference implementation.
        bits = mx.concatenate(
            [bits, mx.zeros((rows, pad), dtype=mx.uint32)], axis=1
        )

    bits = bits.reshape(rows, words, _BITS_PER_WORD)
    shifts = mx.arange(_BITS_PER_WORD, dtype=mx.uint32)
    weights = mx.left_shift(mx.array([1], dtype=mx.uint32), shifts)
    packed = (bits * weights).sum(axis=2)
    # uint32 arithmetic keeps this on the GPU-friendly integer path; the
    # bit pattern is the same int32 word the reference packer writes.
    return packed.view(mx.int32)


def as_uint32(packed: mx.array) -> mx.array:
    """Reinterpret ``int32`` words as ``uint32`` (bit pattern unchanged)."""
    if packed.dtype == mx.uint32:
        return packed
    if packed.dtype != mx.int32:
        raise TypeError(
            f"packed words must be int32/uint32, got {packed.dtype}"
        )
    return packed.view(mx.uint32)


def unpack_binary(packed: mx.array, shape: Sequence[int]) -> mx.array:
    """Unpack little-endian ``int32`` words back into a ``{-1, +1}`` matrix.

    Args:
        packed: ``int32`` array of shape ``(rows, words_per_row)``.
        shape: The original ``(rows, cols)`` shape.

    Returns:
        ``float32`` array of shape ``shape`` with values ``-1.0`` / ``+1.0``.
    """
    rows, cols = _shape_tuple(shape)
    if packed.ndim != 2:
        raise ValueError(f"Expected a 2-D packed tensor, got {packed.shape}")
    if packed.shape[0] != rows:
        raise ValueError(
            f"Packed row count {packed.shape[0]} does not match shape {rows}"
        )

    words = packed.shape[1]
    expected_words = (cols + _BITS_PER_WORD - 1) // _BITS_PER_WORD
    if words != expected_words:
        raise ValueError(
            f"Packed word count {words} does not match {expected_words} for "
            f"{cols} columns"
        )

    shifts = _shifts()
    # Right shifting a signed int32 then masking low bit yields the correct bit
    # even when the top bit is set (two's complement sign extension).
    bits = (packed[:, :, None] >> shifts) & 1
    bits = bits.reshape(rows, words * _BITS_PER_WORD)[:, :cols]
    return (1.0 - 2.0 * bits.astype(mx.float32)).reshape(rows, cols)


__all__ = ["pack_binary", "unpack_binary", "as_uint32"]
