# Derived from SamsungLabs/LittleBit (CC BY-NC 4.0) through the littlebit-mlx port.

"""LittleBit sub-1-bit quantization for mlx-lm.

After ``pip install mlx-lm-littlebit``, mlx-lm loads and saves LittleBit
checkpoints (``mlx_lm.load``, ``mlx_lm.generate``, ``mlx_lm.server``,
``mlx_lm.lora``, ``mlx_lm.fuse``, ...) and the ``mlx_lm.littlebit`` command
trains LittleBit models. ``quantize_model``, ``prepare_qat``,
``unpack_model`` and ``save_model`` are the same steps for your own loop.
``mlx_lm.littlebit_dequantize`` turns a LittleBit checkpoint into a dense one.
"""

from .convert import dequantize_checkpoint
from .api import has_littlebit_layers, littlebit_state, prepare_qat, quantize_model, save_model, unpack_model
from .layers import LittleBitLinear, littlebit_quantize, pack_signs, unpack_signs
from .loader import install, is_littlebit_checkpoint, load_littlebit_model, uninstall
from .lora import LoRALittleBitLinear

__version__ = "0.3.1"

__all__ = [
    "LittleBitLinear",
    "LoRALittleBitLinear",
    "dequantize_checkpoint",
    "has_littlebit_layers",
    "install",
    "is_littlebit_checkpoint",
    "littlebit_quantize",
    "littlebit_state",
    "load_littlebit_model",
    "pack_signs",
    "prepare_qat",
    "quantize_model",
    "save_model",
    "uninstall",
    "unpack_model",
    "unpack_signs",
]
