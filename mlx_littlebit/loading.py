"""Load Hugging Face LittleBit checkpoints into MLX / mlx-lm models.

The LittleBit training code saves, for every quantized ``nn.Linear``, the
bit-packed binary factors and their scale vectors instead of a dense
``weight``.  This module detects that layout, rebuilds each linear layer as a
:class:`~mlx_littlebit.layer.LittleBitLinear` with folded dense factors, and
loads the remaining tensors into the matching mlx-lm architecture.

Supported families are those mlx-lm implements and whose module paths match the
Hugging Face checkpoint (Llama/2/3, Qwen2/2.5/3, Gemma 2/3, Phi-3/4, ...),
including fused/split ``qkv_proj`` and ``gate_up_proj`` mappings.  Every
quantized linear is detected by the presence of ``<path>.U_packed`` (or the
legacy unpacked ``<path>.U`` / ``<path>.V`` pair), so no architecture list is
hard-coded.
"""

import gc
import importlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from .binary import as_uint32, pack_binary, unpack_binary
from .layer import (
    FusedLittleBitPackedLinear,
    LittleBitLinear,
    LittleBitPackedLinear,
    fold_littlebit,
)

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
    # Optional runtime options (also accepted in littlebit_config.json).
    "fold",
    "head_bits",
    "head_group_size",
)

# Common fused <-> split projection mappings (e.g., Phi-3, Baichuan, Qwen/Llama).
_FUSED_TO_SPLIT = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "W_pack": ("q_proj", "k_proj", "v_proj"),
    "c_attn": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}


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


def is_littlebit_checkpoint(
    model_path, config: Optional[dict] = None, inspect_tensors: bool = True
) -> bool:
    """Return ``True`` when ``model_path`` looks like a LittleBit checkpoint.

    ``inspect_tensors=False`` skips the safetensors header scan (the expensive
    last-resort check) so callers on a hot loading path can detect config/files
    only. ``littlebit_config.json`` and the config markers are still honoured,
    and the scan is only skipped for checkpoints that carry neither.
    """
    model_path = Path(model_path)
    if not model_path.is_dir():
        return False
    if (model_path / "littlebit_config.json").exists():
        return True

    # Always read config.json (a caller-supplied ``config`` may only contain
    # overrides), then let the override win for the keys it provides.
    merged_config: dict = {}
    config_file = model_path / "config.json"
    if config_file.exists():
        with open(config_file, "r", encoding="utf-8") as f:
            merged_config = json.load(f)
    if config:
        merged_config.update(config)
    config = merged_config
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

    if not inspect_tensors:
        return False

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
    # Prefer the shard index when present: a checkpoint directory may also
    # contain unrelated safetensors files (optimizer state, reference logits,
    # adapters), and blindly loading those makes strict loading fail.
    index_path = model_path / "model.safetensors.index.json"
    weight_files = None
    if index_path.exists():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            names = sorted(set(index["weight_map"].values()))
            weight_files = [model_path / name for name in names]
        except (KeyError, TypeError, ValueError):
            weight_files = None
    if weight_files is None:
        # Match the detection path: any safetensors file counts as a shard.
        weight_files = sorted(model_path.glob("*.safetensors"))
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


def _has_littlebit_factors(weights: dict, path: str) -> bool:
    return (
        f"{path}.U_packed" in weights
        or (f"{path}.U" in weights and f"{path}.V" in weights)
    )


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


def _row(v: mx.array) -> mx.array:
    """``(1, n)`` or ``(n,)`` -> ``(n,)`` float32."""
    return v.astype(mx.float32).reshape(-1)


def _u32_from_legacy(tensor: mx.array) -> mx.array:
    """Binarize a float ``U``/``V`` factor and pack it to ``uint32`` words."""
    signs = mx.where(
        tensor < 0,
        mx.array(-1.0, dtype=mx.float32),
        mx.array(1.0, dtype=mx.float32),
    )
    return as_uint32(pack_binary(signs))


def _extract_packed_factors(weights: dict, path: str, out_dims: int, in_dims: int):
    """Return stacked packed factors + fused scales for one LittleBit linear.

    The main and (optional) residual pairs are stacked along a leading branch
    axis ``G`` so the layer's kernels can sum them in one pass.
    """
    residual = (
        f"{path}.U_R_packed" in weights
        or (f"{path}.U_R" in weights and f"{path}.V_R" in weights)
    )
    suffixes = ("", "_R") if residual else ("",)

    Vs, Us, v2s, v1u2s, u1s, splits = [], [], [], [], [], []
    for sfx in suffixes:
        if f"{path}.U{sfx}_packed" in weights:
            U = as_uint32(weights[f"{path}.U{sfx}_packed"])
            V = as_uint32(weights[f"{path}.V{sfx}_packed"])
            if f"{path}.U{sfx}_shape" in weights:
                split = int(weights[f"{path}.U{sfx}_shape"].tolist()[1])
            elif f"{path}.V{sfx}_shape" in weights:
                split = int(weights[f"{path}.V{sfx}_shape"].tolist()[0])
            elif f"{path}._split_dim_final" in weights:
                split = int(weights[f"{path}._split_dim_final"].tolist())
            else:
                # Packed rows are padded to a multiple of 32; without shape
                # metadata this is the best available estimate.
                split = U.shape[1] * 32
        elif f"{path}.U{sfx}" in weights and f"{path}.V{sfx}" in weights:
            # Legacy unpacked float factors: binarize and pack them once.
            U = _u32_from_legacy(weights[f"{path}.U{sfx}"])
            V = _u32_from_legacy(weights[f"{path}.V{sfx}"])
            split = weights[f"{path}.U{sfx}"].shape[1]
        else:
            raise KeyError(f"No LittleBit factors found for {path}{sfx}")

        splits.append(split)
        Vs.append(V)
        Us.append(U)
        v2s.append(_row(weights[f"{path}.v2{sfx}"]))
        v1u2s.append(
            _row(weights[f"{path}.v1{sfx}"]) * _row(weights[f"{path}.u2{sfx}"])
        )
        u1s.append(_row(weights[f"{path}.u1{sfx}"]))

    if len(set(splits)) != 1:
        raise ValueError(f"{path}: main/residual split_dim mismatch {splits}")
    split = splits[0]

    return dict(
        V_packed=mx.stack(Vs),
        U_packed=mx.stack(Us),
        v2=mx.stack(v2s),
        v1u2=mx.stack(v1u2s),
        u1=mx.stack(u1s),
        split=split,
        residual=residual,
        branches=len(suffixes),
    )


def _split_fused_weights_if_needed(
    leaves: Dict[str, nn.Module], weights: Dict[str, mx.array]
) -> None:
    """Split fused HF LittleBit weights (e.g. ``qkv_proj``) into separate leaves."""
    for path in list(leaves.keys()):
        if _has_littlebit_factors(weights, path):
            continue
        leaf_name = path.rsplit(".", 1)[-1]
        parent = path.rsplit(".", 1)[0] if "." in path else ""
        # Check if this leaf is one of the split targets of a fused key in weights.
        for fused_name, split_names in _FUSED_TO_SPLIT.items():
            if leaf_name not in split_names:
                continue
            fused_path = f"{parent}.{fused_name}" if parent else fused_name
            if not _has_littlebit_factors(weights, fused_path):
                continue
            target_paths = [
                f"{parent}.{s}" if parent else s for s in split_names
            ]
            if not all(
                tp in leaves and isinstance(leaves[tp], nn.Linear)
                for tp in target_paths
            ):
                continue

            # Split U / U_packed / u1 / bias along output dim; share V / v1 / v2 / u2.
            dims = [leaves[tp]["weight"].shape[0] for tp in target_paths]
            is_packed = f"{fused_path}.U_packed" in weights
            has_res = (
                f"{fused_path}.U_R_packed" in weights
                or f"{fused_path}.U_R" in weights
            )

            offset = 0
            for tp, out_d in zip(target_paths, dims):
                sl = slice(offset, offset + out_d)
                offset += out_d
                if is_packed:
                    u_p = weights[f"{fused_path}.U_packed"][sl]
                    weights[f"{tp}.U_packed"] = u_p
                    if f"{fused_path}.U_shape" in weights:
                        split_d = int(weights[f"{fused_path}.U_shape"].tolist()[1])
                        weights[f"{tp}.U_shape"] = mx.array([out_d, split_d])
                    for shared in ("V_packed", "V_shape", "_split_dim_final", "_eff_bit_actual"):
                        if f"{fused_path}.{shared}" in weights:
                            weights[f"{tp}.{shared}"] = weights[f"{fused_path}.{shared}"]
                else:
                    weights[f"{tp}.U"] = weights[f"{fused_path}.U"][sl]
                    weights[f"{tp}.V"] = weights[f"{fused_path}.V"]

                u1 = weights[f"{fused_path}.u1"]
                weights[f"{tp}.u1"] = u1[:, sl] if u1.ndim == 2 else u1[sl]
                for sc in ("u2", "v1", "v2"):
                    weights[f"{tp}.{sc}"] = weights[f"{fused_path}.{sc}"]

                if has_res:
                    if is_packed:
                        weights[f"{tp}.U_R_packed"] = weights[f"{fused_path}.U_R_packed"][sl]
                        if f"{fused_path}.U_R_shape" in weights:
                            split_d = int(weights[f"{fused_path}.U_R_shape"].tolist()[1])
                            weights[f"{tp}.U_R_shape"] = mx.array([out_d, split_d])
                        for shared in ("V_R_packed", "V_R_shape"):
                            if f"{fused_path}.{shared}" in weights:
                                weights[f"{tp}.{shared}"] = weights[f"{fused_path}.{shared}"]
                    else:
                        weights[f"{tp}.U_R"] = weights[f"{fused_path}.U_R"][sl]
                        weights[f"{tp}.V_R"] = weights[f"{fused_path}.V_R"]
                    u1_r = weights[f"{fused_path}.u1_R"]
                    weights[f"{tp}.u1_R"] = u1_r[:, sl] if u1_r.ndim == 2 else u1_r[sl]
                    for sc in ("u2_R", "v1_R", "v2_R"):
                        weights[f"{tp}.{sc}"] = weights[f"{fused_path}.{sc}"]

                if f"{fused_path}.bias" in weights:
                    weights[f"{tp}.bias"] = weights[f"{fused_path}.bias"][sl]

            for key in [k for k in weights if k == fused_path or k.startswith(fused_path + ".")]:
                del weights[key]
            break


def _block_diag(mats: List[mx.array]) -> mx.array:
    """Build a block-diagonal 2-D matrix from ``mats``."""
    total_rows = sum(m.shape[0] for m in mats)
    total_cols = sum(m.shape[1] for m in mats)
    dtype = mats[0].dtype
    rows_out = []
    col_offset = 0
    for m in mats:
        r, c = m.shape
        left = mx.zeros((r, col_offset), dtype=dtype) if col_offset > 0 else None
        right_cols = total_cols - col_offset - c
        right = mx.zeros((r, right_cols), dtype=dtype) if right_cols > 0 else None
        parts = [p for p in (left, m, right) if p is not None]
        rows_out.append(mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0])
        col_offset += c
    return mx.concatenate(rows_out, axis=0)


def _default_fold(fold: Optional[bool], options: Optional[dict] = None) -> bool:
    """Resolve the load mode with precedence explicit > env > config > packed."""
    if fold is not None:
        return fold
    packed = os.environ.get("MLX_LITTLEBIT_PACKED")
    if packed is not None:
        return packed.lower() not in ("1", "true", "yes")
    if options is not None and "fold" in options:
        return bool(options["fold"])
    return False


_FLOAT_DTYPES = (mx.float16, mx.bfloat16, mx.float32)


def _inference_dtype(weights: Dict[str, mx.array], fallback=mx.bfloat16):
    """Pick the activation dtype from the checkpoint's dense tensors.

    Scale vectors alone are not a reliable hint (they may be stored in float32
    even for a bf16 model, which would silently make the whole layer run in
    float32). Prefer well-known dense weights, then any ``*.weight`` tensor.

    float16 is mapped to bfloat16 for LittleBit layers: the packed path does
    not do the folded path's power-of-two scale balancing, and fp16 scale
    products can overflow to inf/nan. bf16 has the same exponent range.
    """
    for key in ("model.embed_tokens.weight", "lm_head.weight",
                "model.norm.weight"):
        value = weights.get(key)
        if value is not None and value.dtype in _FLOAT_DTYPES:
            return _safe_dtype(value.dtype)
    for key, value in weights.items():
        if key.endswith(".weight") and value.dtype in _FLOAT_DTYPES:
            return _safe_dtype(value.dtype)
    return fallback


def _safe_dtype(dtype):
    return mx.bfloat16 if dtype == mx.float16 else dtype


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
        fold: If ``False`` (default) keep the binary factors packed and
            evaluate them with the Metal kernels -- much lower memory and
            faster decode. If ``True`` fold the factors into dense ``W_in`` /
            ``W_out`` matrices (identical math, ~3x the memory).

    Returns:
        ``(model, weights, info)`` where ``info`` describes what was converted.
    """
    updates = []
    converted = []

    leaves = dict(tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    _split_fused_weights_if_needed(leaves, weights)

    # Choose one activation dtype for every converted layer from the dense
    # checkpoint tensors (see _inference_dtype).
    inference_dtype = _inference_dtype(weights)

    for path, module in leaves.items():
        if not isinstance(module, nn.Linear):
            continue

        # Check for direct LittleBit factors or split sources for a fused module.
        if _has_littlebit_factors(weights, path):
            out_dims, in_dims = module["weight"].shape
            bias_key = f"{path}.bias"
            has_bias = bias_key in weights
            dtype = inference_dtype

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
                weights[f"{path}.V_packed"] = pf["V_packed"]
                weights[f"{path}.U_packed"] = pf["U_packed"]
                weights[f"{path}.v2"] = pf["v2"].astype(dtype)
                weights[f"{path}.v1u2"] = pf["v1u2"]
                weights[f"{path}.u1"] = pf["u1"]
                continue

            factors, residual = _extract_factors(weights, path, out_dims, in_dims)
            W_in, W_out = fold_littlebit(
                factors, residual=residual, dtype=dtype, safe_fp16=True
            )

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

            for key in [k for k in weights if k == path or k.startswith(path + ".")]:
                if key != bias_key:
                    del weights[key]
            weights[f"{path}.W_in"] = W_in
            weights[f"{path}.W_out"] = W_out
            continue

        # Handle mlx-lm fused linear (e.g. Phi-3 qkv_proj / gate_up_proj) when
        # the checkpoint stores separate q_proj/k_proj/v_proj or gate_proj/up_proj.
        leaf_name = path.rsplit(".", 1)[-1]
        if leaf_name in _FUSED_TO_SPLIT:
            parent = path.rsplit(".", 1)[0] if "." in path else ""
            sub_names = _FUSED_TO_SPLIT[leaf_name]
            sub_paths = [f"{parent}.{s}" if parent else s for s in sub_names]
            if all(_has_littlebit_factors(weights, sp) for sp in sub_paths):
                total_out, in_dims = module["weight"].shape
                sub_outs = []
                for sp in sub_paths:
                    if f"{sp}.U_shape" in weights:
                        sub_outs.append(int(weights[f"{sp}.U_shape"].tolist()[0]))
                    elif f"{sp}.U_packed" in weights:
                        sub_outs.append(weights[f"{sp}.U_packed"].shape[0])
                    else:
                        sub_outs.append(weights[f"{sp}.U"].shape[0])
                has_bias = all(f"{sp}.bias" in weights for sp in sub_paths)
                dtype = inference_dtype

                if not fold:
                    sub_layers = []
                    for idx, (sp, sub_out) in enumerate(zip(sub_paths, sub_outs)):
                        pf = _extract_packed_factors(weights, sp, sub_out, in_dims)
                        sub_bias = f"{sp}.bias" in weights
                        sub_layers.append(
                            LittleBitPackedLinear(
                                input_dims=in_dims,
                                output_dims=sub_out,
                                split_dim=pf["split"],
                                residual=pf["residual"],
                                dtype=inference_dtype,
                                bias=sub_bias,
                            )
                        )
                        prefix = f"{path}.layers.{idx}"
                        weights[f"{prefix}.V_packed"] = pf["V_packed"]
                        weights[f"{prefix}.U_packed"] = pf["U_packed"]
                        weights[f"{prefix}.v2"] = pf["v2"].astype(
                            inference_dtype
                        )
                        weights[f"{prefix}.v1u2"] = pf["v1u2"]
                        weights[f"{prefix}.u1"] = pf["u1"]
                        if sub_bias:
                            weights[f"{path}.layers.{idx}.bias"] = weights[f"{sp}.bias"]
                        for key in [k for k in weights if k == sp or k.startswith(sp + ".")]:
                            del weights[key]
                    updates.append((path, FusedLittleBitPackedLinear(sub_layers)))
                    converted.append(
                        {
                            "path": path,
                            "split_dim": sum(l.split_dim for l in sub_layers),
                            "residual": any(l.residual for l in sub_layers),
                            "in_features": in_dims,
                            "out_features": total_out,
                            "mode": "packed_fused",
                        }
                    )
                else:
                    w_ins, w_outs, biases = [], [], []
                    any_res = False
                    # The fused module decides whether a bias is needed; some
                    # sub-projections may not store one. Missing sub-biases are
                    # filled with zeros instead of dropping the concat.
                    has_bias = "bias" in module
                    for sp, sub_out in zip(sub_paths, sub_outs):
                        factors, res = _extract_factors(weights, sp, sub_out, in_dims)
                        any_res = any_res or res
                        wi, wo = fold_littlebit(
                            factors, residual=res, dtype=dtype, safe_fp16=True
                        )
                        w_ins.append(wi)
                        w_outs.append(wo)
                        if has_bias:
                            sub_bias = weights.get(f"{sp}.bias")
                            if sub_bias is None:
                                sub_bias = mx.zeros((sub_out,), dtype=dtype)
                            biases.append(sub_bias.astype(dtype))
                        for key in [k for k in weights if k == sp or k.startswith(sp + ".")]:
                            del weights[key]
                    W_in = mx.concatenate(w_ins, axis=0)
                    W_out = _block_diag(w_outs)
                    new_layer = LittleBitLinear(
                        input_dims=in_dims,
                        output_dims=W_out.shape[0],
                        hidden_dims=W_in.shape[0],
                        bias=has_bias,
                    )
                    updates.append((path, new_layer))
                    weights[f"{path}.W_in"] = W_in
                    weights[f"{path}.W_out"] = W_out
                    if has_bias:
                        weights[f"{path}.bias"] = mx.concatenate(biases, axis=0)
                    converted.append(
                        {
                            "path": path,
                            "split_dim": W_in.shape[0],
                            "residual": any_res,
                            "in_features": in_dims,
                            "out_features": W_out.shape[0],
                            "mode": "folded_fused",
                        }
                    )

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
    head_bits: Optional[int] = None,
    head_group_size: int = 64,
):
    """Load a local LittleBit checkpoint as an mlx-lm model.

    Mirrors :func:`mlx_lm.utils.load_model` but understands the LittleBit
    packed weight layout.  The binary factors stay packed by default and are
    evaluated with the Metal kernels; pass ``fold=True`` (or
    ``MLX_LITTLEBIT_PACKED=0``) to fold them into dense matrices instead.

    LittleBit leaves the token embeddings and ``lm_head`` dense (16-bit).  On a
    large-vocabulary model they make up most of the decode bandwidth, so
    ``head_bits=4`` (or ``MLX_LITTLEBIT_HEAD_BITS=4``) quantizes those with
    mlx-lm's group quantization at a small perplexity cost.
    """
    from mlx_lm.utils import _get_classes, load_config

    model_path = Path(model_path)
    options = read_littlebit_config(model_path)
    fold = _default_fold(fold, options)
    if head_bits is None:
        env_bits = os.environ.get("MLX_LITTLEBIT_HEAD_BITS", "").strip()
        if env_bits:
            head_bits = int(env_bits)
        elif "head_bits" in options:
            head_bits = int(options["head_bits"])
    if head_group_size == 64 and "head_group_size" in options:
        head_group_size = int(options["head_group_size"])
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

    # Dense modules (embedding/lm_head) may have been group-quantized when the
    # checkpoint was created (e.g. a `head_bits=8` model saved back). mlx-lm
    # stores that as config["quantization"]; apply it before loading weights so
    # the QuantizedLinear/Embedding modules exist to receive scales/biases.
    # The checkpoint's own quantization layout wins: its tensors are already
    # packed (scales/biases), so head_bits cannot re-quantize them safely.
    quantization = config.get("quantization")
    checkpoint_quantized = isinstance(quantization, dict) and bool(quantization)
    if checkpoint_quantized:
        def class_predicate(path, module):
            if path in quantization:
                return quantization[path]
            if not hasattr(module, "to_quantized"):
                return False
            return f"{path}.scales" in weights

        nn.quantize(
            model,
            group_size=quantization.get("group_size", 64),
            bits=quantization.get("bits", 4),
            mode=quantization.get("mode", "affine"),
            class_predicate=class_predicate,
        )

    model.load_weights(list(weights.items()), strict=strict)

    if head_bits and not checkpoint_quantized:
        # LittleBit keeps embeddings/lm_head dense; quantizing them removes
        # most of the remaining per-token weight bandwidth on large vocabs.
        nn.quantize(
            model,
            group_size=head_group_size,
            bits=head_bits,
            class_predicate=lambda path, module: isinstance(
                module, (nn.Embedding, nn.Linear)
            ),
        )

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
    if head_bits:
        config["littlebit"]["head_bits"] = head_bits
        config["littlebit"]["head_group_size"] = head_group_size
    return model, config


__all__ = [
    "is_littlebit_checkpoint",
    "read_littlebit_config",
    "prepare_littlebit_model",
    "load_littlebit_model",
]
