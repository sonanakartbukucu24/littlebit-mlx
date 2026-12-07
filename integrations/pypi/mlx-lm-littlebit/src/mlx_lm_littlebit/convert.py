# Derived from SamsungLabs/LittleBit (CC BY-NC 4.0) through the littlebit-mlx port.

"""Turn a LittleBit checkpoint into a plain dense MLX checkpoint.

Each LittleBit layer becomes one dense ``weight`` (the product of its factors,
the residual pair and a fused LoRA adapter included), so the result loads with
an mlx-lm that does not have this package, and with tools that only read dense
weights. The memory saving of LittleBit is lost: an 8B model goes from about
3 GB to about 16 GB in bfloat16.

The conversion streams: it reads one layer at a time from the input shards and
writes output shards as they fill, so it needs about one output shard of
memory, not the whole dense model.

    mlx_lm.littlebit_dequantize --model <littlebit checkpoint> --mlx-path <output>
"""

import argparse
import glob
import json
import shutil
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

from .layers import LittleBitLinear, _group_littlebit

# Quantization settings that a LittleBit config.json keeps (train.quant_params).
_SKIP_CONFIG_KEYS = (
    "quant_mod", "quant_func", "eff_bit", "split_dim", "residual", "kv_factor",
    "min_split_dim", "use_itq", "itq_n_iter",
)
_SKIP_FILES = ("littlebit_config.json", "model.safetensors.index.json")


def _float_dtype(weights: dict):
    floats = [v.dtype for v in weights.values() if mx.issubdtype(v.dtype, mx.floating)]
    return max(set(floats), key=floats.count) if floats else mx.bfloat16


def _fused_parents(config: dict, prefixes) -> set:
    """Parents whose q/k/v LittleBit layers must be joined into one ``qkv_proj``."""
    by_parent = defaultdict(set)
    for p in prefixes:
        parent, _, name = p.rpartition(".")
        if name in ("q_proj", "k_proj", "v_proj"):
            by_parent[parent].add(name)
    candidates = {p for p, names in by_parent.items() if names == {"q_proj", "k_proj", "v_proj"}}
    if not candidates:
        return set()
    from mlx.utils import tree_flatten
    from mlx_lm import utils

    model_class, args_class = utils._get_classes(config=config)
    # The parameters are lazy and never evaluated: building the model costs no memory.
    names = {k for k, _ in tree_flatten(model_class(args_class.from_dict(config)).parameters())}
    return {p for p in candidates if f"{p}.qkv_proj.weight" in names and f"{p}.q_proj.weight" not in names}


def dequantize_checkpoint(model_path, mlx_path, dtype=None, max_shard_gb: float = 2.0) -> dict:
    """Write a dense copy of the LittleBit checkpoint ``model_path`` to ``mlx_path``.

    ``dtype`` is the output float type (default: the one most tensors of the
    checkpoint use). Returns a summary with the number of converted layers.
    """
    model_path, mlx_path = Path(model_path), Path(mlx_path)
    files = sorted(glob.glob(str(model_path / "model*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors found in {model_path}")
    if mlx_path.exists() and any(mlx_path.iterdir()):
        raise FileExistsError(f"{mlx_path} exists and is not empty")
    mlx_path.mkdir(parents=True, exist_ok=True)
    config = json.loads((model_path / "config.json").read_text())

    # mx.load is lazy: tensors are read from disk only when a layer needs them.
    weights = {}
    for f in files:
        weights.update(mx.load(f))
    dtype = dtype or _float_dtype(weights)
    layers = _group_littlebit(weights)
    for prefix, tensors in layers.items():
        for name in tensors:
            del weights[f"{prefix}.{name}"]
    fused = _fused_parents(config, layers)

    limit = int(max_shard_gb * 2**30)
    shards, shard, size, total_bytes = [], {}, 0, 0

    def add(key, value):
        nonlocal shard, size, total_bytes
        mx.eval(value)
        shard[key] = value
        size += value.nbytes
        total_bytes += value.nbytes
        if size >= limit:
            flush()

    def flush():
        nonlocal shard, size
        if shard:
            shards.append(shard)
            name = f"model-{len(shards):05d}.safetensors"
            mx.save_safetensors(str(mlx_path / name), shard, metadata={"format": "mlx"})
            shards[-1] = (name, list(shard))
        shard, size = {}, 0

    def dense(prefix):
        tensors = layers[prefix]
        bias = weights.pop(f"{prefix}.bias", None)
        layer = LittleBitLinear.from_checkpoint(tensors, mode="packed", dtype=mx.float32)
        W = layer.dense_weight()
        lora_a = weights.pop(f"{prefix}.lora_a", None)
        if lora_a is not None:
            # A LoRA adapter fused by this package, its scale already in lora_b.
            lora_b = weights.pop(f"{prefix}.lora_b")
            W = W + (lora_a.astype(mx.float32) @ lora_b.astype(mx.float32)).T
        return W.astype(dtype), bias

    done = set()
    for parent in sorted(fused):
        parts = [dense(f"{parent}.{n}") for n in ("q_proj", "k_proj", "v_proj")]
        add(f"{parent}.qkv_proj.weight", mx.concatenate([w for w, _ in parts], axis=0))
        if all(b is not None for _, b in parts):
            add(f"{parent}.qkv_proj.bias", mx.concatenate([b for _, b in parts], axis=0))
        done.update(f"{parent}.{n}" for n in ("q_proj", "k_proj", "v_proj"))
    for prefix in sorted(layers):
        if prefix in done:
            continue
        W, bias = dense(prefix)
        add(f"{prefix}.weight", W)
        if bias is not None:
            add(f"{prefix}.bias", bias)
    for key in sorted(weights):
        value = weights[key]
        if mx.issubdtype(value.dtype, mx.floating):
            value = value.astype(dtype)
        add(key, value)
    flush()

    # Name the shards like mlx-lm does and write the index.
    total = len(shards)
    weight_map = {}
    for i, (name, keys) in enumerate(shards, 1):
        final = "model.safetensors" if total == 1 else f"model-{i:05d}-of-{total:05d}.safetensors"
        (mlx_path / name).rename(mlx_path / final)
        weight_map.update({k: final for k in keys})
    if total > 1:
        index = {"metadata": {"total_size": total_bytes}, "weight_map": dict(sorted(weight_map.items()))}
        (mlx_path / "model.safetensors.index.json").write_text(json.dumps(index, indent=4))

    for k in _SKIP_CONFIG_KEYS:
        config.pop(k, None)
    for k in [k for k in config if k.startswith("littlebit")]:
        config.pop(k)
    (mlx_path / "config.json").write_text(json.dumps(config, indent=4))
    for f in model_path.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in _SKIP_FILES + ("config.json",):
            shutil.copy2(f, mlx_path / f.name)
    return {"layers": len(layers), "shards": total, "dtype": str(dtype)}


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="mlx_lm.littlebit_dequantize",
        description="Turn a LittleBit checkpoint into a dense MLX checkpoint that any mlx-lm loads. "
        "The result has the size of the original dense model.",
    )
    p.add_argument("--model", required=True, help="LittleBit checkpoint folder or Hugging Face repo")
    p.add_argument("--mlx-path", required=True, help="Output folder (must be empty or absent)")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default=None,
                   help="Output float type (default: that of the checkpoint)")
    p.add_argument("--max-shard-gb", type=float, default=2.0,
                   help="Output shard size, which is also about the memory the conversion needs")
    args = p.parse_args(argv)
    model_path = Path(args.model)
    if not model_path.exists():
        from huggingface_hub import snapshot_download

        model_path = Path(snapshot_download(args.model))
    summary = dequantize_checkpoint(
        model_path, args.mlx_path, dtype=getattr(mx, args.dtype) if args.dtype else None,
        max_shard_gb=args.max_shard_gb,
    )
    print(f"{summary['layers']} LittleBit layers made dense ({summary['dtype']}), "
          f"{summary['shards']} shard(s) in {args.mlx_path}")


if __name__ == "__main__":
    main()
