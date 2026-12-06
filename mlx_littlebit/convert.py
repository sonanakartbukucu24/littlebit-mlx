"""Convert a LittleBit checkpoint into a plain dense MLX checkpoint.

This is the universal-compatibility path: each folded LittleBit layer is merged
into a single dense weight ``W = W_out @ W_in`` so that *stock* mlx-lm (without
this patch) can load the result.  The trade-off is that the low-rank /
low-bit memory savings are lost; use the runtime loader
(:func:`mlx_littlebit.patch_mlx_lm`) if you want to keep them.

Usage::

    python -m mlx_littlebit.convert --src path/to/littlebit --dst out_dir
    python -m mlx_littlebit.convert --src path/to/littlebit --dst out_dir --tie-embeddings
"""

import argparse
import gc
import json
import shutil
from pathlib import Path
from typing import Optional

import mlx.core as mx

from .layer import fold_littlebit
from .loading import (
    _extract_factors,
    _load_weights,
    is_littlebit_checkpoint,
    read_littlebit_config,
)

_COPY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
)


def _quant_prefixes(weights: dict):
    prefixes = set()
    for key in weights:
        if key.endswith(".U_packed"):
            prefixes.add(key[: -len(".U_packed")])
        elif key.endswith(".U") and f"{key[:-2]}.V" in weights:
            prefixes.add(key[: -len(".U")])
    return sorted(prefixes)


def _dequantize_group_quantized(weights: dict, config: dict, dtype) -> None:
    """Expand any group-quantized dense tensors (e.g. an 8-bit head).

    A checkpoint produced by ``save_model`` after ``load(..., head_bits=8)``
    contains packed ``embed_tokens.weight``/``lm_head.weight`` plus
    ``scales``/``biases`` and a ``config["quantization"]`` block. A dense
    conversion must dequantize those, otherwise the output checkpoint has the
    quantized layout while its config claims nothing is quantized.
    """
    quantization = config.get("quantization")
    if not isinstance(quantization, dict):
        return
    prefixes = {
        key[: -len(".scales")]
        for key in weights
        if key.endswith(".scales")
    }
    for prefix in sorted(prefixes):
        weight = weights.get(f"{prefix}.weight")
        scales = weights.get(f"{prefix}.scales")
        if weight is None or scales is None:
            continue
        if weight.dtype not in (mx.int32, mx.uint32):
            continue  # already dense

        entry = quantization.get(prefix)
        params = {
            key: quantization[key]
            for key in ("group_size", "bits", "mode")
            if key in quantization
        }
        if isinstance(entry, dict):
            params.update(entry)
        group_size = params.get("group_size")
        bits = params.get("bits")
        mode = params.get("mode", "affine")
        if group_size is None:
            raise ValueError(
                f"{prefix}: config['quantization'] has no group_size; "
                "cannot dequantize this layer"
            )
        if bits is None:
            orig_cols = scales.shape[-1] * group_size
            bits = max(1, round(weight.shape[-1] * 32 / orig_cols))

        dense = mx.dequantize(
            weight,
            scales,
            weights.get(f"{prefix}.biases"),
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        weights[f"{prefix}.weight"] = dense.astype(dtype)
        weights.pop(f"{prefix}.scales", None)
        weights.pop(f"{prefix}.biases", None)


def convert_to_dense(
    src,
    dst,
    dtype=mx.bfloat16,
    tie_embeddings: Optional[bool] = None,
) -> Path:
    """Merge LittleBit factors into dense weights and write an mlx-lm model.

    Args:
        src: Source LittleBit checkpoint directory.
        dst: Destination directory for dense MLX safetensors.
        dtype: Output weight dtype (default ``mx.bfloat16``).
        tie_embeddings: If ``True``, drop ``lm_head.weight`` when
            ``model.embed_tokens.weight`` is present and set
            ``tie_word_embeddings: true`` in ``config.json`` (saves ~1.2–2.5 GB
            on large-vocab models like Qwen3-8B). If ``None``, respects the
            source ``config.json`` setting.
    """
    src = Path(src)
    dst = Path(dst)
    if not is_littlebit_checkpoint(src):
        raise ValueError(f"{src} does not look like a LittleBit checkpoint")

    dst.mkdir(parents=True, exist_ok=True)
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    weights = _load_weights(src)

    for path in _quant_prefixes(weights):
        # Infer out/in dims from the checkpoint layout.
        if f"{path}.U_shape" in weights:
            out_dims = int(weights[f"{path}.U_shape"].tolist()[0])
        else:
            out_dims = weights[f"{path}.U"].shape[0]
        if f"{path}.V_shape" in weights:
            in_dims = int(weights[f"{path}.V_shape"].tolist()[1])
        else:
            in_dims = weights[f"{path}.V"].shape[1]

        factors, residual = _extract_factors(weights, path, out_dims, in_dims)
        W_in, W_out = fold_littlebit(
            factors, residual=residual, dtype=mx.float32, safe_fp16=False
        )
        merged = (W_out @ W_in).astype(dtype)
        mx.eval(merged)

        bias = weights.get(f"{path}.bias")
        for key in [k for k in weights if k == path or k.startswith(path + ".")]:
            del weights[key]
        weights[f"{path}.weight"] = merged
        if bias is not None:
            weights[f"{path}.bias"] = bias.astype(dtype) if bias.dtype != dtype else bias

        del factors, W_in, W_out
        gc.collect()

    # Expand a group-quantized head (head_bits) so the output is truly dense.
    _dequantize_group_quantized(weights, config, dtype)

    # Memory optimization for large-vocab models (e.g. Qwen3-8B ~152k vocab):
    # drop redundant lm_head.weight when tying word embeddings.
    should_tie = (
        tie_embeddings
        if tie_embeddings is not None
        else bool(config.get("tie_word_embeddings", False))
    )
    if (
        should_tie
        and "lm_head.weight" in weights
        and "model.embed_tokens.weight" in weights
    ):
        del weights["lm_head.weight"]
        config["tie_word_embeddings"] = True
        gc.collect()

    out_file = dst / "model.safetensors"
    mx.save_safetensors(str(out_file), weights)
    del weights
    gc.collect()

    for key in (
        "quant_func", "quant_mod", "eff_bit", "split_dim", "residual",
        "kv_factor", "min_split_dim", "use_itq", "itq_n_iter",
        "quantization_config", "quantization", "auto_map",
    ):
        config.pop(key, None)
    (dst / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Keep the quantization description for provenance, but stock mlx-lm
    # ignores it.
    littlebit = read_littlebit_config(src)
    (dst / "littlebit_source_config.json").write_text(
        json.dumps(littlebit, indent=2), encoding="utf-8"
    )

    for name in _COPY_FILES:
        candidate = src / name
        if candidate.exists():
            shutil.copy2(candidate, dst / name)

    return dst


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert a LittleBit checkpoint to dense MLX safetensors"
    )
    parser.add_argument("--src", required=True, help="LittleBit checkpoint directory")
    parser.add_argument("--dst", required=True, help="Output directory")
    parser.add_argument(
        "--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"]
    )
    parser.add_argument(
        "--tie-embeddings",
        action="store_true",
        default=None,
        help="Tie lm_head.weight to model.embed_tokens.weight to save memory",
    )
    args = parser.parse_args(argv)

    dtype = {
        "float32": mx.float32,
        "float16": mx.float16,
        "bfloat16": mx.bfloat16,
    }[args.dtype]
    out = convert_to_dense(
        args.src, args.dst, dtype=dtype, tie_embeddings=args.tie_embeddings
    )
    print(f"Wrote dense MLX checkpoint to {out}")


if __name__ == "__main__":
    main()
