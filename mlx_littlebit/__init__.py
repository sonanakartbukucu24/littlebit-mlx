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

    layer = mlx_littlebit.LittleBitLinear(input_dims=4096, output_dims=4096, hidden_dims=160)
"""

import os
from importlib.metadata import PackageNotFoundError, version as _pkg_version

from .binary import pack_binary, unpack_binary
from .layer import (
    FusedLittleBitPackedLinear,
    LittleBitLinear,
    LittleBitPackedLinear,
    binary_matmul,
    fold_factors,
    fold_littlebit,
)
from .api import (
    dequantize_model,
    has_littlebit_layers,
    is_littlebit_mode,
    load,
    load_model,
    quantize_model,
    save,
    save_model,
)
from .loading import (
    is_littlebit_checkpoint,
    prepare_littlebit_model,
    read_littlebit_config,
)
from .patch import (
    install_auto_patch,
    patch,
    patch_mlx,
    patch_mlx_lm,
    uninstall_auto_patch,
)
from .training import (
    LittleBitTrainableLinear,
    LoRALittleBitLinear,
    apply_lora,
    binarize,
    binarize_ste,
    init_factors,
    littlebit_state,
    prepare_qat,
    randomized_svd,
    remove_lora_layers,
    set_qat,
    split_dim_for_bitrate,
    trainable_parameter_count,
)

try:
    __version__ = _pkg_version("mlx-littlebit")
except PackageNotFoundError:
    __version__ = "0.6.0"

if os.environ.get("MLX_LITTLEBIT_AUTO_PATCH", "").lower() in ("1", "true", "yes"):
    patch()

__all__ = [
    "__version__",
    "LittleBitLinear",
    "LittleBitPackedLinear",
    "FusedLittleBitPackedLinear",
    "binary_matmul",
    "fold_factors",
    "fold_littlebit",
    "pack_binary",
    "unpack_binary",
    "is_littlebit_checkpoint",
    "read_littlebit_config",
    "prepare_littlebit_model",
    "patch",
    "patch_mlx",
    "patch_mlx_lm",
    "install_auto_patch",
    "uninstall_auto_patch",
    # Standard entry points (dispatch on the model/checkpoint contents)
    "load",
    "load_model",
    "save",
    "save_model",
    "quantize_model",
    "dequantize_model",
    "has_littlebit_layers",
    "is_littlebit_mode",
    # Training / QAT / LoRA
    "LittleBitTrainableLinear",
    "LoRALittleBitLinear",
    "prepare_qat",
    "set_qat",
    "split_dim_for_bitrate",
    "trainable_parameter_count",
    "apply_lora",
    "remove_lora_layers",
    "littlebit_state",
    "binarize",
    "binarize_ste",
    "init_factors",
    "randomized_svd",
]
