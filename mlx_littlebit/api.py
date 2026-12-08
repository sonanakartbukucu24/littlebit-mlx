"""Drop-in entry points that dispatch on the model/checkpoint contents.

The rest of the package implements LittleBit-specific machinery.  This module
is the user-facing layer: it exposes the *same names* as MLX / mlx-lm
(``load``, ``load_model``, ``save``, ``save_model``, ``quantize_model``,
``dequantize_model``) and decides what to do by looking at the model or the
checkpoint:

* checkpoint has ``littlebit_config.json`` / LittleBit tensors -> LittleBit
  loader,
* model contains :class:`LittleBitTrainableLinear` /
  :class:`LittleBitPackedLinear` layers -> LittleBit serializer,
* anything else -> the original mlx-lm implementation, unchanged.

That keeps ``mlx_lm.save``, ``mlx_lm.load`` and friends working without a
parallel ``save_littlebit_checkpoint`` API.
"""

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .layer import LittleBitPackedLinear
from .loading import is_littlebit_checkpoint, load_littlebit_model
from .training import (
    has_littlebit_layers,
    littlebit_state,
    quantize_model as _quantize_littlebit_model,
    save_littlebit_checkpoint as _save_littlebit_checkpoint,
    unpack_model as _unpack_littlebit_model,
)

__all__ = [
    "dequantize_model",
    "has_littlebit_layers",
    "is_littlebit_mode",
    "load",
    "load_model",
    "quantize_model",
    "save",
    "save_model",
]


_LITTLEBIT_MODES = {"littlebit", "little-bit", "little_bit", "lb"}


def is_littlebit_mode(mode) -> bool:
    """``True`` for ``mode="littlebit"`` (and its spelling variants)."""
    return str(mode or "").strip().lower() in _LITTLEBIT_MODES


def _upstream(name: str):
    """Return the original mlx-lm function even after :func:`patch`."""
    import mlx_lm.utils as utils

    originals = getattr(utils, "_mlx_littlebit_originals", None)
    if originals and name in originals:
        return originals[name]
    return getattr(utils, name)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def _resolve_model_path(model_path):
    """Accept local directories and Hugging Face repo ids alike."""
    path = Path(model_path)
    if path.exists():
        return path
    import mlx_lm.utils as utils

    download = getattr(utils, "_download", None)
    if download is not None:
        return download(str(model_path))
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(model_path)))


def load_model(
    model_path,
    lazy: bool = False,
    strict: bool = True,
    model_config: Optional[dict] = None,
    get_model_classes: Optional[Callable[[dict], Tuple[Any, Any]]] = None,
    trust_remote_code: bool = False,
    **kwargs,
):
    """``mlx_lm.utils.load_model`` that recognizes LittleBit checkpoints.

    ``model_path`` may be a local checkpoint directory or a Hugging Face repo
    id; the latter is downloaded to the HF cache first.
    """
    model_path = _resolve_model_path(model_path)
    if is_littlebit_checkpoint(model_path, model_config):
        return load_littlebit_model(
            model_path,
            lazy=lazy,
            strict=strict,
            model_config=model_config,
            get_model_classes=get_model_classes,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
    call_kwargs = dict(
        lazy=lazy,
        strict=strict,
        model_config=model_config,
        trust_remote_code=trust_remote_code,
        **kwargs,
    )
    # The original's get_model_classes has a real default; passing None would
    # override it, so only forward an explicit override.
    if get_model_classes is not None:
        call_kwargs["get_model_classes"] = get_model_classes
    return _upstream("load_model")(model_path, **call_kwargs)


def load(path_or_hf_repo, *args, **kwargs):
    """``mlx_lm.load`` with transparent LittleBit detection.

    LittleBit checkpoints accept the loader's extra options
    (``fold``, ``head_bits``, ``head_group_size``, ``lazy``, ``strict``)
    directly, e.g. ``mlx_littlebit.load(path, head_bits=8)``.  mlx-lm's own
    ``load`` does not forward arbitrary keyword arguments, so the LittleBit
    path loads the model and tokenizer itself.
    """
    import mlx_lm

    littlebit_options = {"fold", "head_bits", "head_group_size"}
    if not args and littlebit_options.intersection(kwargs):
        model_path = _resolve_model_path(path_or_hf_repo)
        if is_littlebit_checkpoint(model_path):
            model, config = load_model(model_path, **kwargs)
            tokenizer = mlx_lm.utils.load_tokenizer(model_path)
            return model, tokenizer

    try:
        from .patch import patch_mlx_lm
    except ImportError:  # embedded in mlx-lm: load_model is already native
        patch_mlx_lm = None
    if patch_mlx_lm is not None:
        patch_mlx_lm()

    return mlx_lm.load(path_or_hf_repo, *args, **kwargs)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
def save_model(
    save_path,
    model: nn.Module,
    *,
    donate_model: bool = False,
    dtype: mx.Dtype = mx.bfloat16,
    extra_littlebit_config: Optional[Dict] = None,
) -> None:
    """``mlx_lm.utils.save_model`` that serializes LittleBit models correctly.

    A model with LittleBit layers is written in the HF LittleBit layout
    (``U_packed``/``V_packed`` + ``littlebit_config.json``); any other model is
    handed to the original mlx-lm implementation untouched.
    """
    if has_littlebit_layers(model):
        _save_littlebit_checkpoint(
            save_path,
            model,
            dtype=dtype,
            donate_model=donate_model,
            extra_littlebit_config=extra_littlebit_config,
        )
        return
    import inspect

    original = _upstream("save_model")
    params = inspect.signature(original).parameters
    if "donate_model" in params:
        return original(save_path, model, donate_model=donate_model)
    return original(save_path, model)


def save(
    dst_path,
    src_path_or_repo,
    model: nn.Module,
    tokenizer,
    config: Dict[str, Any],
    donate_model: bool = True,
):
    """``mlx_lm.save`` with transparent LittleBit support.

    The weight writing is delegated to :func:`save_model` (patched into
    ``mlx_lm.utils``), so the directory layout, ``config.json`` and tokenizer
    handling stay identical to mlx-lm's.
    """
    try:
        from .patch import patch_mlx_lm
    except ImportError:  # embedded in mlx-lm: save_model is already native
        patch_mlx_lm = None
    if patch_mlx_lm is not None:
        patch_mlx_lm()
    if config is not None and "quantization" not in config:
        # mlx_lm.save writes config.json after save_model, so the quantization
        # settings for a group-quantized head must be in this dict as well.
        from .training import _quantization_config

        quantized = _quantization_config(model)
        if quantized:
            config = dict(config)
            config["quantization"] = quantized
    return _upstream("save")(
        dst_path,
        src_path_or_repo,
        model,
        tokenizer,
        config,
        donate_model=donate_model,
    )


# ---------------------------------------------------------------------------
# Quantize / dequantize
# ---------------------------------------------------------------------------
def quantize_model(
    model: nn.Module,
    config: Optional[dict] = None,
    group_size: Optional[int] = None,
    bits: Optional[int] = None,
    mode: str = "affine",
    quant_predicate=None,
    *,
    eff_bit: Optional[float] = None,
    split_dim: Optional[int] = None,
    residual: bool = False,
    min_split_dim: int = 32,
    dtype: mx.Dtype = mx.bfloat16,
    scale_iters: int = 4,
    seed: int = 0,
    quantize_on_forward: bool = True,
    quant_func: str = "SmoothSign",
    use_itq: bool = False,
    itq_n_iter: int = 50,
    skip_lm_head: bool = True,
    include=None,
    exclude=None,
):
    """``mlx_lm.utils.quantize_model`` with explicit LittleBit dispatch.

    ``mode`` follows mlx-lm's quantization-mode argument:

    * ``mode="littlebit"`` (or ``"little-bit"``/``"little_bit"``/``"lb"``)
      selects the LittleBit path.  ``eff_bit`` / ``split_dim`` / ``residual``
      may also come from a ``config`` dict, e.g.
      ``quantize_model(model, {"eff_bit": 0.55, "residual": True}, None, None,
      mode="littlebit")``.
    * any other ``mode`` with ``config`` and/or ``bits`` forwards to mlx-lm's
      original quantizer unchanged.
    * a bare ``quantize_model(model)`` is rejected with a message asking for
      ``mode="littlebit"`` or the mlx-lm arguments, instead of silently
      picking LittleBit. Passing ``eff_bit``/``split_dim``/``residual``
      without a mode still selects LittleBit for backwards compatibility.

    Both paths return ``(model, config)`` so call sites do not branch.
    """
    littlebit = is_littlebit_mode(mode)
    if littlebit and quant_predicate is not None:
        # quant_predicate belongs to mlx-lm's affine/fp quantizer; rejecting it
        # up front also covers the explicit mode="littlebit" path.
        raise ValueError(
            "quant_predicate is only used by mlx-lm's quantizer; it cannot be "
            "combined with mode='littlebit'"
        )

    if not littlebit and (config is not None or bits is not None):
        return _upstream("quantize_model")(
            model,
            config,
            group_size,
            bits,
            mode=mode,
            quant_predicate=quant_predicate,
        )

    if not littlebit and config is None and bits is None:
        # A bare quantize_model(model) previously defaulted to LittleBit even
        # though mode said "affine". Require an explicit LittleBit selector so
        # the mode argument is never silently ignored.
        if eff_bit is None and split_dim is None and not residual:
            raise ValueError(
                "choose a quantization format: pass mode='littlebit' (and "
                "optionally eff_bit/split_dim/residual), or mlx-lm's "
                "config/group_size/bits arguments for the stock quantizer"
            )

    if isinstance(config, dict):
        eff_bit = eff_bit if eff_bit is not None else config.get("eff_bit")
        split_dim = split_dim if split_dim is not None else config.get("split_dim")
        residual = residual or bool(config.get("residual", False))
        min_split_dim = config.get("min_split_dim", min_split_dim)
        cfg_quant = config.get("train_quant_func", config.get("quant_func"))
        if cfg_quant and str(cfg_quant).lower() in ("smoothsign", "stebinary"):
            quant_func = cfg_quant
        use_itq = bool(config.get("use_itq", use_itq))
        itq_n_iter = config.get("itq_n_iter", itq_n_iter)

    from dataclasses import asdict, is_dataclass

    infos = _quantize_littlebit_model(
        model,
        split_dim=split_dim,
        eff_bit=0.55 if eff_bit is None else eff_bit,
        residual=residual,
        min_split_dim=min_split_dim,
        dtype=dtype,
        scale_iters=scale_iters,
        seed=seed,
        quantize_on_forward=quantize_on_forward,
        quant_func=quant_func,
        use_itq=use_itq,
        itq_n_iter=itq_n_iter,
        skip_lm_head=skip_lm_head,
        include=include,
        exclude=exclude,
    )
    splits = sorted({info["split_dim"] for info in infos})
    eff_bit = (
        round(
            sum(
                info["split_dim"]
                * (info["in_features"] + info["out_features"])
                / (info["in_features"] * info["out_features"])
                for info in infos
            )
            / len(infos),
            4,
        )
        if infos
        else 0.0
    )
    out_config = {
        "mode": "littlebit",
        "quant_func": "LittleBitLinear",
        "quant_mod": "LittleBitLinear",
        # eff_bit is per factor pair; eff_bit_total includes the residual pair.
        "eff_bit": eff_bit,
        "eff_bit_total": round(eff_bit * (2 if residual else 1), 4),
        "split_dim": splits[0] if len(splits) == 1 else splits,
        "residual": residual,
        "converted_layers": len(infos),
        "layers": infos,
        "train_quant_func": quant_func,
        "use_itq": bool(use_itq),
        "itq_n_iter": int(itq_n_iter),
    }
    args = getattr(model, "args", None)
    if is_dataclass(args):
        out_config.update(asdict(args))
    return model, out_config


def dequantize_model(model: nn.Module) -> nn.Module:
    """``mlx_lm.utils.dequantize_model`` with LittleBit support.

    Packed LittleBit factors become trainable (dense low-rank) LittleBit
    layers; standard quantized layers in the same model are still dequantized
    by mlx-lm's original implementation.
    """
    if any(
        isinstance(module, LittleBitPackedLinear)
        for _, module in model.named_modules()
    ):
        _unpack_littlebit_model(model)
    if any(
        isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding))
        for _, module in model.named_modules()
    ):
        model = _upstream("dequantize_model")(model)
    return model
