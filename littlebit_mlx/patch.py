"""Let mlx-lm load LittleBit checkpoints directly.

After patch_mlx_lm(), mlx_lm.load(...) and everything built on it
(mlx_lm.generate, mlx_lm.chat, mlx_lm.server, stream_generate, ...) recognises
LittleBit checkpoints and loads them with littlebit_mlx. Other models load
exactly as before. Nothing is written to disk; the patch lives in the current
Python process only.

    import littlebit_mlx
    littlebit_mlx.patch_mlx_lm(mode="packed", head_bits=None)

    from mlx_lm import load, generate
    model, tokenizer = load("LittleBitLLM/littlebit-qwen3-8b-0.55bpw")

From the command line, littlebit_mlx.lm runs an mlx-lm command with the patch
applied (see that module).
"""

import os

from .loader import is_littlebit_checkpoint, load_model

# Settings used by the patched loader. Environment variables give the defaults
# so that command-line tools can be configured without code.
_settings = {
    "mode": os.environ.get("LITTLEBIT_MLX_MODE", "packed"),
    "head_bits": int(os.environ["LITTLEBIT_MLX_HEAD_BITS"]) if os.environ.get("LITTLEBIT_MLX_HEAD_BITS") else None,
    "dtype": os.environ.get("LITTLEBIT_MLX_DTYPE") or None,
    "verbose": True,
}


def patch_mlx_lm(mode: str | None = None, head_bits: int | None = None, dtype: str | None = None,
                 verbose: bool | None = None) -> None:
    """Install the LittleBit-aware loader into mlx_lm.utils.load_model.

    Calling it again only updates the settings.
    """
    import mlx_lm.utils as utils

    for key, value in (("mode", mode), ("head_bits", head_bits), ("dtype", dtype), ("verbose", verbose)):
        if value is not None:
            _settings[key] = value
    if getattr(utils, "_littlebit_original_load_model", None) is not None:
        return

    original = utils.load_model

    def load_model_with_littlebit(model_path, lazy=False, strict=True, model_config=None,
                                  get_model_classes=None, trust_remote_code=False, **kwargs):
        if is_littlebit_checkpoint(model_path):
            return load_model(
                str(model_path),
                mode=_settings["mode"],
                dtype=_settings["dtype"],
                head_bits=_settings["head_bits"],
                lazy=lazy,
                verbose=_settings["verbose"],
                model_config=model_config,
            )
        call = dict(lazy=lazy, strict=strict, model_config=model_config,
                    trust_remote_code=trust_remote_code, **kwargs)
        if get_model_classes is not None:
            call["get_model_classes"] = get_model_classes
        return original(model_path, **call)

    utils._littlebit_original_load_model = original
    utils.load_model = load_model_with_littlebit


def unpatch_mlx_lm() -> None:
    """Restore mlx-lm's original loader."""
    import mlx_lm.utils as utils

    original = getattr(utils, "_littlebit_original_load_model", None)
    if original is not None:
        utils.load_model = original
        utils._littlebit_original_load_model = None
