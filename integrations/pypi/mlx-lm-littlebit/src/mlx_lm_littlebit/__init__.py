# Derived from SamsungLabs/LittleBit (CC BY-NC 4.0) through the littlebit-mlx port.

"""LittleBit sub-1-bit quantization for mlx-lm.

After ``pip install mlx-lm-littlebit``, mlx-lm loads LittleBit checkpoints
(``mlx_lm.load``, ``mlx_lm.generate``, ``mlx_lm.server``, ...) and the
``mlx_lm.littlebit`` command trains LittleBit models.
"""

from .layers import LittleBitLinear, littlebit_quantize, pack_signs, unpack_signs
from .loader import install, is_littlebit_checkpoint, load_littlebit_model, uninstall

__version__ = "0.1.0"

__all__ = [
    "LittleBitLinear",
    "install",
    "is_littlebit_checkpoint",
    "littlebit_quantize",
    "load_littlebit_model",
    "pack_signs",
    "uninstall",
    "unpack_signs",
]
