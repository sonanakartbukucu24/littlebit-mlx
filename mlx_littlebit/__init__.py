"""Run Samsung Labs' LittleBit sub-1-bit quantized models with MLX.

Quick start::

    import mlx_littlebit
    mlx_littlebit.patch()          # teach mlx-lm about LittleBit checkpoints

    from mlx_lm import load, generate
    model, tokenizer = load("path/to/littlebit-checkpoint")
    print(generate(model, tokenizer, prompt="Hello", max_tokens=64))

Or use the pure-MLX layer directly::

    import mlx.nn as nn
    import mlx_littlebit

    layer = mlx_littlebit.LittleBitLinear(in_dims=4096, out_dims=4096, hidden_dims=160)
"""

from .binary import pack_binary, unpack_binary
from .layer import (
    LittleBitLinear,
    LittleBitPackedLinear,
    binary_matmul,
    fold_factors,
    fold_littlebit,
)
from .loading import (
    is_littlebit_checkpoint,
    load_littlebit_model,
    prepare_littlebit_model,
    read_littlebit_config,
)
from .patch import load, patch, patch_mlx, patch_mlx_lm

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "LittleBitLinear",
    "LittleBitPackedLinear",
    "binary_matmul",
    "fold_factors",
    "fold_littlebit",
    "pack_binary",
    "unpack_binary",
    "is_littlebit_checkpoint",
    "read_littlebit_config",
    "prepare_littlebit_model",
    "load_littlebit_model",
    "patch",
    "patch_mlx",
    "patch_mlx_lm",
    "load",
]
