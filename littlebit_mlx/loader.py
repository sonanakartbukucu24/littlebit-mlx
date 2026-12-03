"""Load a LittleBit checkpoint (Hugging Face format, as written by the PyTorch
code) into an mlx-lm model.

Replaces quantization/utils/quant_util.py:load_quantized_model, which built the
model on the meta device, patched nn.Linear -> LittleBitLinear, unpacked the
bits and moved everything to CUDA. Here mlx-lm builds the architecture, and
every module whose weights are in LittleBit format is swapped for
littlebit_mlx.LittleBitLinear. split_dim and residual are read from the tensor
shapes, so littlebit_config.json is only informational.
"""

import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.utils import _download, _get_classes, load_config, load_tokenizer

from .layers import ConcatLinear, LittleBitLinear

# Per-layer tensors LittleBit adds to a Linear (see LittleBitLinear.state_dict()).
_LB_PARAM = re.compile(
    r"^(?P<prefix>.+)\.(?P<name>(?:U|V)(?:_R)?_(?:packed|shape)|(?:U|V)(?:_R)?|(?:u1|u2|v1|v2)(?:_R)?|_eff_bit_target|_split_dim_final|_eff_bit_actual)$"
)
_DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}


def _split_littlebit(weights: dict):
    """Separate LittleBit layer tensors from ordinary weights, grouped by module path."""
    groups = defaultdict(dict)
    for key, value in weights.items():
        m = _LB_PARAM.match(key)
        if m:
            groups[m["prefix"]][m["name"]] = value
    # A prefix is a LittleBit layer only if it has its binary factors.
    lb = {p: t for p, t in groups.items() if "V_packed" in t or ("V" in t and "v2" in t)}
    rest = {}
    for key, value in weights.items():
        m = _LB_PARAM.match(key)
        if m and m["prefix"] in lb:
            continue
        rest[key] = value
    # Bias belongs with its LittleBit layer.
    for prefix, t in lb.items():
        if f"{prefix}.bias" in rest:
            t["bias"] = rest.pop(f"{prefix}.bias")
    return lb, rest


def _resolve(model: nn.Module, path: str):
    """Return (parent, attribute/index) for a dotted module path, or None."""
    obj = model
    parts = path.split(".")
    for p in parts[:-1]:
        if isinstance(obj, list):
            if not p.isdigit() or int(p) >= len(obj):
                return None
            obj = obj[int(p)]
        elif isinstance(obj, dict) and p in obj:
            obj = obj[p]
        else:
            return None
    last = parts[-1]
    if isinstance(obj, list):
        return (obj, int(last)) if last.isdigit() and int(last) < len(obj) else None
    return obj, last


def _set(parent, key, module):
    if isinstance(parent, list):
        parent[key] = module
    else:
        setattr(parent, key, module)


def _read_quant_info(model_path: Path, config: dict) -> dict:
    info = {}
    lb_cfg = model_path / "littlebit_config.json"
    if lb_cfg.exists():
        info.update(json.loads(lb_cfg.read_text()))
    for k in ("quant_func", "eff_bit", "split_dim", "residual", "kv_factor", "use_itq"):
        if k in config and k not in info:
            info[k] = config[k]
    return info


def load_model(
    path_or_repo: str,
    mode: str = "packed",
    dtype: str | None = None,
    lazy: bool = False,
    verbose: bool = True,
    head_bits: int | None = None,
    head_group_size: int = 64,
    model_config: dict | None = None,
):
    """Load a LittleBit checkpoint into MLX. Returns (model, config).

    model_config overrides entries of config.json, as in mlx_lm.load_model.
    """
    model_path = _download(path_or_repo) if not Path(path_or_repo).is_dir() else Path(path_or_repo)
    config = load_config(model_path)
    if model_config:
        config.update(model_config)
    quant_info = _read_quant_info(model_path, config)

    files = sorted(glob.glob(str(model_path / "model*.safetensors")))
    if not files:
        raise FileNotFoundError(
            f"No model*.safetensors in {model_path}. Older pytorch_model.bin checkpoints "
            "must first be re-saved as safetensors (see README)."
        )
    weights = {}
    for f in files:
        weights.update(mx.load(f))

    if dtype is None:
        floats = [v.dtype for k, v in weights.items() if mx.issubdtype(v.dtype, mx.floating)]
        target = mx.bfloat16 if not floats else max(set(floats), key=floats.count)
    else:
        target = _DTYPES[dtype]

    model_class, args_class = _get_classes(config)
    model = model_class(args_class.from_dict(config))

    # The PyTorch code never touches "lm_head"; embeddings / norms stay dense.
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
    lb_layers, rest = _split_littlebit(weights)
    if not lb_layers:
        raise ValueError(f"{model_path} has no LittleBit layers (no *_packed or U/V/u1/v2 tensors).")

    fused = defaultdict(dict)  # Phi-3 style: parent path -> {"q_proj": layer, ...}
    n_layers, total_bits, total_w = 0, 0.0, 0
    for prefix, tensors in sorted(lb_layers.items()):
        residual = "V_R_packed" in tensors or "V_R" in tensors
        layer = LittleBitLinear.from_checkpoint(tensors, residual=residual, mode=mode, dtype=target)
        n_layers += 1
        total_bits += layer.bits_per_weight * layer.in_features * layer.out_features
        total_w += layer.in_features * layer.out_features

        loc = _resolve(model, prefix)
        parent_path, name = prefix.rsplit(".", 1)
        if loc is not None and (
            isinstance(loc[0], list) or (isinstance(loc[0], dict) and name in loc[0])
        ):
            _set(*loc, layer)
        elif name in ("q_proj", "k_proj", "v_proj"):
            fused[parent_path][name] = layer
        else:
            raise ValueError(f"Model has no module at '{prefix}' for LittleBit weights")

    for parent_path, parts in fused.items():
        loc = _resolve(model, parent_path + ".qkv_proj")
        if loc is None or set(parts) != {"q_proj", "k_proj", "v_proj"}:
            raise ValueError(f"Cannot place split q/k/v LittleBit layers under '{parent_path}'")
        _set(*loc, ConcatLinear([parts["q_proj"], parts["k_proj"], parts["v_proj"]]))

    rest = {k: (v.astype(target) if mx.issubdtype(v.dtype, mx.floating) else v) for k, v in rest.items()}
    model.eval()
    model.load_weights(list(rest.items()), strict=False)

    # strict=False above, so check by hand that every dense parameter was provided.
    expected = {k for k, _ in tree_flatten(model.parameters())}
    lb_keys = {k for k in expected if any(k.startswith(p + ".") for p in lb_layers)}
    lb_keys |= {k for k in expected if ".qkv_proj.parts." in k}
    missing = sorted(expected - lb_keys - set(rest))
    unexpected = sorted(set(rest) - expected)
    if missing:
        raise ValueError(f"Checkpoint is missing weights: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    if unexpected and verbose:
        print(f"[littlebit-mlx] ignoring {len(unexpected)} unused tensors, e.g. {unexpected[:5]}")

    if head_bits:
        # Not part of LittleBit: the original keeps embeddings and lm_head in 16 bits.
        # They are the largest remaining tensors and dominate decode bandwidth.
        nn.quantize(
            model,
            group_size=head_group_size,
            bits=head_bits,
            class_predicate=lambda p, m: isinstance(m, (nn.Embedding, nn.Linear)),
        )

    if not lazy:
        mx.eval(model.parameters())
        mx.clear_cache()
        mx.reset_peak_memory()  # so reported peaks reflect inference, not loading

    if verbose:
        avg = total_bits / max(total_w, 1)
        print(
            f"[littlebit-mlx] {config.get('model_type')}: {n_layers} LittleBit layers, "
            f"{avg:.3f} bits/weight on average, mode={mode}, dtype={target}"
            + (f", embeddings/lm_head {head_bits}-bit" if head_bits else "")
        )
        if quant_info:
            print(f"[littlebit-mlx] littlebit_config: {quant_info}")
    config["littlebit"] = quant_info
    return model, config


def is_littlebit_checkpoint(model_path) -> bool:
    """True if a local checkpoint directory holds LittleBit layers.

    Reads only the safetensors headers, not the tensors.
    """
    model_path = Path(model_path)
    if not model_path.is_dir():
        return False
    if (model_path / "littlebit_config.json").exists():
        return True
    for f in sorted(model_path.glob("model*.safetensors")):
        try:
            with open(f, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                header = json.loads(fh.read(n))
        except (OSError, ValueError):
            continue
        if any(_LB_PARAM.match(k) and k.endswith(("V_packed", ".v2")) for k in header):
            return True
    return False


def load(path_or_repo: str, tokenizer: str | None = None, **kwargs):
    """Load model and tokenizer. Returns (model, tokenizer, config).

    LittleBit checkpoints often ship without tokenizer files; then pass
    `tokenizer=` (e.g. the base model id), or it is taken from base_model.json.
    """
    model, config = load_model(path_or_repo, **kwargs)
    model_path = _download(path_or_repo) if not Path(path_or_repo).is_dir() else Path(path_or_repo)
    tok_src = tokenizer
    if tok_src is None:
        has_tok = any((model_path / f).exists() for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json"))
        base = model_path / "base_model.json"
        if has_tok:
            tok_src = str(model_path)
        elif base.exists():
            tok_src = json.loads(base.read_text())["model_id"]
        else:
            raise ValueError("No tokenizer files in the checkpoint; pass --tokenizer <base model id or path>.")
    return model, load_tokenizer(tok_src), config
