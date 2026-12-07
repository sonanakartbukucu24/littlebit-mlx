"""LittleBit (SamsungLabs, NeurIPS 2025 / ICML 2026) inference on Apple Silicon with MLX."""

from .kernels import binary_matmul, binary_matmul_sum
from .layers import ConcatLinear, LittleBitLinear
from .loader import is_littlebit_checkpoint, load, load_model
from .patch import patch_mlx_lm, unpatch_mlx_lm
from .packing import pack_signs, unpack_signs

__all__ = [
    "LittleBitLinear", "ConcatLinear", "binary_matmul", "binary_matmul_sum", "load", "load_model", "is_littlebit_checkpoint",
    "patch_mlx_lm", "unpatch_mlx_lm", "pack_signs", "unpack_signs",
]
