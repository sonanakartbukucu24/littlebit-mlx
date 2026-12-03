"""Load Hugging Face LittleBit checkpoints into MLX / mlx-lm models.

The LittleBit training code saves, for every quantized ``nn.Linear``, the
bit-packed binary factors and their scale vectors instead of a dense
``weight``.  This module detects that layout, rebuilds each linear layer as a
:class:`~mlx_littlebit.layer.LittleBitLinear` with folded dense factors, and
loads the remaining tensors into the matching mlx-lm architecture.

Supported families are those mlx-lm implements and whose module paths match the
Hugging Face checkpoint (Llama/2/3, Qwen2/2.5/3, Gemma 2/3, ...).  Every
quantized linear is detected by the presence of ``<path>.U_packed`` (or the
legacy unpacked ``<path>.U`` / ``<path>.V`` pair), so no architecture list is
hard-coded.
"""

import gc
import importlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from .binary import pack_binary, unpack_binary
from .layer import LittleBitLinear, LittleBitPackedLinear, fold_littlebit

_LITTLEBIT_KEYS = (
    "quant_func",
    "quant_mod",
    "eff_bit",
    "split_dim",
    "residual",
    "kv_factor",
    "min_split_dim",
    "use_itq",
    "itq_n_iter",
)


# ---------------------------------------------------------------------------
# Detection / config
# ---------------------------------------------------------------------------
def read_littlebit_config(model_path) -> dict:
    """Read the LittleBit quantization config from a checkpoint directory.

    ``littlebit_config.json`` takes precedence over the quantization entries
    that the trainer also writes into ``config.json``.
    """
    model_path = Path(model_path)
    merged: dict = {}

    config_file = model_path / "config.json"
    if config_file.exists():
        with open(config_file, "r", encoding="utf-8") as f:
            config = json.load(f)
        for key in _LITTLEBIT_KEYS:
            if key in config:
                merged[key] = config[key]

    littlebit_file = model_path / "littlebit_config.json"
    if littlebit_file.exists():
        with open(littlebit_file, "r", encoding="utf-8") as f:
            merged.update(json.load(f))
        merged["_found_littlebit_config"] = True

    return merged


def is_littlebit_checkpoint(model_path, config: Optional[dict] = None) -> bool:
    """Return ``True`` when ``model_path`` looks like a LittleBit checkpoint."""
    model_path = Path(model_path)
    if not model_path.is_dir():
        return False
    if (model_path / "littlebit_config.json").exists():
        return True

    if config is None:
        config_file = model_path / "config.json"
        if config_file.exists():
            with open(config_file, "r", encoding="utf-8") as f:
                config = json.load(f)
    if config:
        if config.get("quant_mod") == "LittleBitLinear":
            return True
        qc = config.get("quantization_config")
        if isinstance(qc, dict) and str(qc.get("quant_method", "")).lower() in (
            "littlebit",
            "little-bit",
        ):
            return True
        if "eff_bit" in config and "quant_func" in config:
            return True

    # Last resort: inspect the safetensors header without loading tensors.
    try:
        for shard in sorted(model_path.glob("*.safetensors")):
            keys = _safetensors_keys(shard)
            if any(k.endswith("U_packed") for k in keys):
                return True
    except Exception:
        pass
    return False


def _safetensors_keys(path: Path):
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as f:
        return set(f.keys())


# ---------------------------------------------------------------------------
# Weight handling
# ---------------------------------------------------------------------------
def _load_weights(model_path: Path) -> Dict[str, mx.array]:
    weight_files = sorted(model_path.glob("model*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(
            f"No model*.safetensors files found in {model_path}"
        )
    weights: Dict[str, mx.array] = {}
    for wf in weight_files:
        weights.update(mx.load(str(wf)))
    return weights


def _shape_of(weights: dict, path: str, kind: str, fallback):
    key = f"{path}.{kind}_shape"
    if key in weights:
        return weights[key]
    return fallback


def _extract_factors(weights: dict, path: str, out_dims: int, in_dims: int):
    """Return the factor dict for one LittleBit linear and mark consumed keys."""
    factors = {}
    residual = f"{path}.U_R_packed" in weights or f"{path}.U_R" in weights

    if f"{path}.U_packed" in weights:
        U_packed = weights[f"{path}.U_packed"]
        if f"{path}.U_shape" in weights:
            split = int(weights[f"{path}.U_shape"].tolist()[1])
        elif f"{path}._split_dim_final" in weights:
            split = int(weights[f"{path}._split_dim_final"].tolist())
        else:
            # Packed rows are padded to a multiple of 32; without shape metadata
            # this is the best available estimate (matches all trainer output).
            split = U_packed.shape[1] * 32
        U = unpack_binary(
            weights[f"{path}.U_packed"],
            _shape_of(weights, path, "U", [out_dims, split]),
        )
        V = unpack_binary(
            weights[f"{path}.V_packed"],
            _shape_of(weights, path, "V", [split, in_dims]),
        )
        if residual:
            U_R = unpack_binary(
                weights[f"{path}.U_R_packed"],
                _shape_of(weights, path, "U_R", [out_dims, split]),
            )
            V_R = unpack_binary(
                weights[f"{path}.V_R_packed"],
                _shape_of(weights, path, "V_R", [split, in_dims]),
            )
    elif f"{path}.U" in weights and f"{path}.V" in weights:
        # Legacy / unpacked format: factors are stored as full float tensors
        # and must be binarized here (fold_littlebit does the sign).
        U = weights[f"{path}.U"]
        V = weights[f"{path}.V"]
        residual = f"{path}.U_R" in weights
        if residual:
            U_R = weights[f"{path}.U_R"]
            V_R = weights[f"{path}.V_R"]
    else:
        raise KeyError(f"No LittleBit factors found for {path}")

    factors.update(U=U, V=V, u1=weights[f"{path}.u1"], u2=weights[f"{path}.u2"],
                   v1=weights[f"{path}.v1"], v2=weights[f"{path}.v2"])
    if residual:
        factors.update(
            U_R=U_R, V_R=V_R,
            u1_R=weights[f"{path}.u1_R"], u2_R=weights[f"{path}.u2_R"],
            v1_R=weights[f"{path}.v1_R"], v2_R=weights[f"{path}.v2_R"],
        )
    return factors, residual


def _extract_packed_factors(weights: dict, path: str, out_dims: int, in_dims: int):
    """Return packed ``int32`` factors + scales for one LittleBit linear."""
    if f"{path}.U_packed" in weights:
        U = weights[f"{path}.U_packed"].astype(mx.int32)
        V = weights[f"{path}.V_packed"].astype(mx.int32)
        if f"{path}.U_shape" in weights:
            split = int(weights[f"{path}.U_shape"].tolist()[1])
        elif f"{path}._split_dim_final" in weights:
            split = int(weights[f"{path}._split_dim_final"].tolist())
        else:
            split = U.shape[1] * 32
        residual = f"{path}.U_R_packed" in weights
        if residual:
            U_R = weights[f"{path}.U_R_packed"].astype(mx.int32)
            V_R = weights[f"{path}.V_R_packed"].astype(mx.int32)
    elif f"{path}.U" in weights and f"{path}.V" in weights:
        # Legacy unpacked float factors: binarize and pack them once.
        Uf = weights[f"{path}.U"]
        Vf = weights[f"{path}.V"]
        U = pack_binary(mx.where(Uf < 0, mx.array(-1.0), mx.array(1.0)))
        V = pack_binary(mx.where(Vf < 0, mx.array(-1.0), mx.array(1.0)))
        split = Uf.shape[1]
        residual = f"{path}.U_R" in weights
        if residual:
            U_Rf = weights[f"{path}.U_R"]
            V_Rf = weights[f"{path}.V_R"]
            U_R = pack_binary(mx.where(U_Rf < 0, mx.array(-1.0), mx.array(1.0)))
            V_R = pack_binary(mx.where(V_Rf < 0, mx.array(-1.0), mx.array(1.0)))
    else:
        raise KeyError(f"No LittleBit factors found for {path}")

    factors = dict(
        U=U, V=V, split=split, residual=residual,
        u1=weights[f"{path}.u1"], u2=weights[f"{path}.u2"],
        v1=weights[f"{path}.v1"], v2=weights[f"{path}.v2"],
    )
    if residual:
        factors.update(
            U_R=U_R, V_R=V_R,
            u1_R=weights[f"{path}.u1_R"], u2_R=weights[f"{path}.u2_R"],
            v1_R=weights[f"{path}.v1_R"], v2_R=weights[f"{path}.v2_R"],
        )
    return factors


def _default_fold(fold: Optional[bool]) -> bool:
    if fold is not None:
        return fold
    return os.environ.get("MLX_LITTLEBIT_PACKED", "").lower() not in (
        "1", "true", "yes"
    )


def prepare_littlebit_model(
    model: nn.Module,
    weights: Dict[str, mx.array],
    fold: bool = True,
):
    """Replace quantized ``nn.Linear`` leaves with LittleBit layers.

    ``weights`` is updated in place: packed/scales/buffer entries are removed
    and the entries the new module needs are added so a subsequent
    ``model.load_weights(..., strict=True)`` fills it.

    Args:
        model: Instantiated mlx-lm model.
        weights: Checkpoint tensors (mutated).
        fold: If ``True`` (default) fold the factors into dense ``W_in`` /
            ``W_out`` matrices. If ``False`` keep the binary factors packed and
            evaluate them with the Metal kernel (much lower memory, slower).

    Returns:
        ``(model, weights, info)`` where ``info`` describes what was converted.
    """
    updates = []
    converted = []

    for path, module in tree_flatten(
        model.leaf_modules(), is_leaf=nn.Module.is_module
    ):
        if not isinstance(module, nn.Linear):
            continue

        has_packed = f"{path}.U_packed" in weights
        has_legacy = f"{path}.U" in weights and f"{path}.V" in weights
        if not has_packed and not has_legacy:
            continue

        out_dims, in_dims = module["weight"].shape
        bias_key = f"{path}.bias"
        has_bias = bias_key in weights
        dtype = weights[f"{path}.v1"].dtype

        if not fold:
            pf = _extract_packed_factors(weights, path, out_dims, in_dims)
            new_layer = LittleBitPackedLinear(
                input_dims=in_dims,
                output_dims=out_dims,
                split_dim=pf["split"],
                residual=pf["residual"],
                dtype=dtype,
                bias=has_bias,
            )
            updates.append((path, new_layer))
            converted.append(
                {
                    "path": path,
                    "split_dim": pf["split"],
                    "residual": pf["residual"],
                    "in_features": in_dims,
                    "out_features": out_dims,
                    "mode": "packed",
                }
            )
            for key in [k for k in weights if k == path or k.startswith(path + ".")]:
                if key != bias_key:
                    del weights[key]
            for name in ("U", "V"):
                weights[f"{path}.{name}"] = pf[name]
            for name in ("u1", "u2", "v1", "v2"):
                weights[f"{path}.{name}"] = pf[name]
            if pf["residual"]:
                for name in ("U_R", "V_R", "u1_R", "u2_R", "v1_R", "v2_R"):
                    weights[f"{path}.{name}"] = pf[name]
            continue

        factors, residual = _extract_factors(weights, path, out_dims, in_dims)
        W_in, W_out = fold_littlebit(factors, residual=residual, dtype=dtype)

        new_layer = LittleBitLinear(
            input_dims=W_in.shape[1],
            output_dims=W_out.shape[0],
            hidden_dims=W_in.shape[0],
            bias=has_bias,
        )
        updates.append((path, new_layer))
        converted.append(
            {
                "path": path,
                "split_dim": W_in.shape[0],
                "residual": residual,
                "in_features": W_in.shape[1],
                "out_features": W_out.shape[0],
                "mode": "folded",
            }
        )

        # Drop every tensor that belonged to the quantized module except an
        # optional bias, then provide the folded matrices for load_weights.
        for key in [k for k in weights if k == path or k.startswith(path + ".")]:
            if key != bias_key:
                del weights[key]
        weights[f"{path}.W_in"] = W_in
        weights[f"{path}.W_out"] = W_out

    if updates:
        model.update_modules(tree_unflatten(updates))
    return model, weights, converted


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_littlebit_model(
    model_path,
    lazy: bool = False,
    strict: bool = True,
    model_config: Optional[Dict[str, Any]] = None,
    get_model_classes: Optional[Callable[[dict], Tuple[Any, Any]]] = None,
    trust_remote_code: bool = False,
    fold: Optional[bool] = None,
):
    """Load a local LittleBit checkpoint as an mlx-lm model.

    Mirrors :func:`mlx_lm.utils.load_model` but understands the LittleBit
    packed weight layout.  Set ``fold=False`` (or ``MLX_LITTLEBIT_PACKED=1``)
    to keep the binary factors packed and evaluate them with the Metal kernel.
    """
    from mlx_lm.utils import _get_classes, load_config

    fold = _default_fold(fold)
    model_path = Path(model_path)
    config = load_config(model_path)
    if model_config:
        config.update(model_config)

    weights = _load_weights(model_path)

    if (model_file := config.get("model_file")) is not None:
        if not trust_remote_code:
            raise ValueError(
                f"The model requires running a custom module ({model_file!r}); "
                "pass trust_remote_code=True to allow it."
            )
        spec = importlib.util.spec_from_file_location(
            "custom_model", model_path / model_file
        )
        arch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(arch)
        model_class, model_args_class = arch.Model, arch.ModelArgs
    else:
        classes = get_model_classes or _get_classes
        model_class, model_args_class = classes(config=config)

    model_args = model_args_class.from_dict(config)
    model = model_class(model_args)

    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    model, weights, converted = prepare_littlebit_model(model, weights, fold=fold)
    if not converted:
        raise ValueError(
            f"No LittleBit-quantized layers were found in {model_path}. "
            "Is this really a LittleBit checkpoint?"
        )

    model.eval()
    model.load_weights(list(weights.items()), strict=strict)

    # Release the (possibly still memory-mapped) checkpoint tensors before
    # forcing the folded model to materialize, to keep peak memory lower.
    del weights
    gc.collect()

    if not lazy:
        mx.eval(model.parameters())

    # Surface the quantization metadata to callers (like mlx-lm's config dict).
    config["littlebit"] = read_littlebit_config(model_path)
    config["littlebit"]["converted_layers"] = len(converted)
    config["littlebit"]["mode"] = "folded" if fold else "packed"
    return model, config


__all__ = [
    "is_littlebit_checkpoint",
    "read_littlebit_config",
    "prepare_littlebit_model",
    "load_littlebit_model",
]
