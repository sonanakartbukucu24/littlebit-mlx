# Derived from SamsungLabs/LittleBit (CC BY-NC 4.0) through the littlebit-mlx port.

"""Teach ``mlx_lm.utils.load_model`` and ``save_model`` about LittleBit.

mlx-lm has no plugin interface for quantization methods, so this module
wraps the two functions. Checkpoints and models without LittleBit layers go to
the original functions unchanged.
"""

import functools
import glob
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .layers import littlebit_quantize

_PATCHED = "_mlx_lm_littlebit_original"


def is_littlebit_checkpoint(model_path) -> bool:
    """True if a local checkpoint folder has LittleBit layers. Reads only file headers."""
    model_path = Path(model_path)
    if not model_path.is_dir():
        return False
    if (model_path / "littlebit_config.json").exists():
        return True
    config_file = model_path / "config.json"
    if config_file.exists():
        try:
            if json.loads(config_file.read_text()).get("quant_mod") == "LittleBitLinear":
                return True
        except ValueError:
            pass
    for f in sorted(model_path.glob("model*.safetensors")):
        try:
            with open(f, "rb") as fid:
                header = json.loads(fid.read(int.from_bytes(fid.read(8), "little")))
        except (OSError, ValueError):
            continue
        if any(k.endswith(".V_packed") for k in header):
            return True
    return False


def load_littlebit_model(
    model_path,
    lazy: bool = False,
    strict: bool = True,
    model_config: dict = None,
    get_model_classes=None,
    trust_remote_code: bool = False,
):
    """``mlx_lm.utils.load_model`` for LittleBit checkpoints.

    ``model_config`` can set ``littlebit_mode`` (``"packed"`` or ``"folded"``)
    and ``littlebit_head_bits`` (quantize the embeddings and ``lm_head``).
    """
    from mlx_lm import utils

    model_path = Path(model_path)
    config = utils.load_config(model_path)
    if model_config is not None:
        config.update(model_config)
    if config.get("model_file") is not None:
        raise ValueError("LittleBit checkpoints with a custom model_file are not supported")

    files = glob.glob(str(model_path / "model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors found in {model_path}")
    weights = {}
    for f in files:
        weights.update(mx.load(f))

    model_class, model_args_class = (get_model_classes or utils._get_classes)(config=config)
    model = model_class(model_args_class.from_dict(config))
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
    model, weights = littlebit_quantize(model, weights, config)

    model.eval()
    model.load_weights(list(weights.items()), strict=strict)
    if bits := config.get("littlebit_head_bits"):
        # LittleBit keeps the embeddings and the output layer in 16 bits.
        nn.quantize(
            model,
            group_size=64,
            bits=bits,
            class_predicate=lambda _, m: isinstance(m, (nn.Embedding, nn.Linear)),
        )
    if not lazy:
        mx.eval(model.parameters())
    return model, config


def install(utils_module=None) -> None:
    """Wrap ``mlx_lm.utils.load_model`` and ``save_model``. Calling it again does nothing.

    Models without LittleBit layers go to the original functions unchanged.
    """
    if utils_module is None:
        from mlx_lm import utils as utils_module

    original_load = utils_module.load_model
    if not hasattr(original_load, _PATCHED):

        @functools.wraps(original_load)
        def load_model(model_path, *args, **kwargs):
            if is_littlebit_checkpoint(model_path):
                return load_littlebit_model(model_path, *args, **kwargs)
            return original_load(model_path, *args, **kwargs)

        setattr(load_model, _PATCHED, original_load)
        utils_module.load_model = load_model

    original_save = getattr(utils_module, "save_model", None)
    if original_save is not None and not hasattr(original_save, _PATCHED):

        @functools.wraps(original_save)
        def save_model(save_path, model, *args, **kwargs):
            from . import api

            if api.has_littlebit_layers(model):
                return api.save_model(save_path, model, *args, **kwargs)
            return original_save(save_path, model, *args, **kwargs)

        setattr(save_model, _PATCHED, original_save)
        utils_module.save_model = save_model


def uninstall() -> None:
    """Restore the original ``mlx_lm.utils.load_model`` and ``save_model``."""
    from mlx_lm import utils

    for name in ("load_model", "save_model"):
        original = getattr(getattr(utils, name, None), _PATCHED, None)
        if original is not None:
            setattr(utils, name, original)
