"""Apply LittleBit support to MLX and mlx-lm at runtime.

Two independent hooks are provided:

* :func:`patch_mlx` extends the ``mlx.nn`` namespace with
  :class:`~mlx_littlebit.layer.LittleBitLinear` (pure MLX, no mlx-lm needed).
* :func:`patch_mlx_lm` wraps ``mlx_lm.utils.load_model`` so that
  ``mlx_lm.load(...)`` / ``mlx_lm.generate(...)`` transparently recognize and
  load LittleBit checkpoints.

Call :func:`patch` to install both.  Nothing is modified on disk; the hooks are
in-memory, so importing this package without calling ``patch`` is side-effect
free.
"""

from .loading import is_littlebit_checkpoint, load_littlebit_model
from .layer import LittleBitLinear


def patch_mlx() -> None:
    """Expose LittleBit layers through the ``mlx.nn`` module namespace."""
    import mlx.nn as nn

    if not hasattr(nn, "LittleBitLinear"):
        nn.LittleBitLinear = LittleBitLinear


def patch_mlx_lm() -> None:
    """Teach ``mlx_lm.utils.load_model`` to load LittleBit checkpoints."""
    import mlx_lm.utils as utils

    if getattr(utils, "_mlx_littlebit_patched", False):
        return

    original_load_model = utils.load_model

    def load_model(
        model_path,
        lazy: bool = False,
        strict: bool = True,
        model_config=None,
        get_model_classes=None,
        trust_remote_code: bool = False,
    ):
        kwargs = dict(
            lazy=lazy,
            strict=strict,
            model_config=model_config,
            trust_remote_code=trust_remote_code,
        )
        if get_model_classes is not None:
            kwargs["get_model_classes"] = get_model_classes

        if is_littlebit_checkpoint(model_path, model_config):
            return load_littlebit_model(model_path, **kwargs)
        return original_load_model(model_path, **kwargs)

    load_model._mlx_littlebit_patched = True
    utils.load_model = load_model
    utils._mlx_littlebit_patched = True


def patch() -> None:
    """Install both the ``mlx.nn`` and ``mlx_lm`` hooks."""
    patch_mlx()
    patch_mlx_lm()


def load(path_or_hf_repo, *args, **kwargs):
    """Drop-in replacement for :func:`mlx_lm.load` with LittleBit support."""
    patch_mlx_lm()
    import mlx_lm

    return mlx_lm.load(path_or_hf_repo, *args, **kwargs)


__all__ = ["patch", "patch_mlx", "patch_mlx_lm", "load", "LittleBitLinear"]
