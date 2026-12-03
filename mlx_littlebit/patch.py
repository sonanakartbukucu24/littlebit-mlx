"""Apply LittleBit support to MLX and mlx-lm at runtime.

Two independent hooks are provided:

* :func:`patch_mlx` extends the ``mlx.nn`` namespace with
  :class:`~mlx_littlebit.layer.LittleBitLinear` (pure MLX, no mlx-lm needed).
* :func:`patch_mlx_lm` wraps ``mlx_lm.utils.load_model`` so that
  ``mlx_lm.load(...)`` / ``mlx_lm.generate(...)`` transparently recognize and
  load LittleBit checkpoints.

Call :func:`patch` to install both, or set ``MLX_LITTLEBIT_AUTO_PATCH=1``
before importing ``mlx_littlebit``.  Nothing is modified on disk unless
:func:`install_auto_patch` is explicitly called to add a ``.pth`` hook in
``site-packages``.
"""

import site
from pathlib import Path

from .loading import is_littlebit_checkpoint, load_littlebit_model
from .layer import LittleBitLinear, LittleBitPackedLinear

_PTH_NAME = "mlx_littlebit_autopatch.pth"
_PTH_LINE = (
    "import os; "
    "os.environ.get('MLX_LITTLEBIT_AUTO_PATCH', '').lower() in ('1','true','yes') "
    "and __import__('mlx_littlebit').patch()\n"
)


def patch_mlx() -> None:
    """Expose LittleBit layers through the ``mlx.nn`` module namespace."""
    import mlx.nn as nn

    if not hasattr(nn, "LittleBitLinear"):
        nn.LittleBitLinear = LittleBitLinear
    if not hasattr(nn, "LittleBitPackedLinear"):
        nn.LittleBitPackedLinear = LittleBitPackedLinear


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


def install_auto_patch(site_dir: str = None) -> Path:
    """Write a ``.pth`` file so ``MLX_LITTLEBIT_AUTO_PATCH=1`` patches at startup."""
    target_dir = Path(site_dir) if site_dir else Path(site.getsitepackages()[0])
    pth = target_dir / _PTH_NAME
    pth.write_text(_PTH_LINE, encoding="utf-8")
    return pth


def uninstall_auto_patch(site_dir: str = None) -> bool:
    """Remove the ``.pth`` auto-patch hook if present."""
    target_dir = Path(site_dir) if site_dir else Path(site.getsitepackages()[0])
    pth = target_dir / _PTH_NAME
    if pth.exists():
        pth.unlink()
        return True
    return False


__all__ = [
    "patch",
    "patch_mlx",
    "patch_mlx_lm",
    "load",
    "install_auto_patch",
    "uninstall_auto_patch",
    "LittleBitLinear",
    "LittleBitPackedLinear",
]
