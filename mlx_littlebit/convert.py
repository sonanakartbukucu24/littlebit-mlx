"""Convert a LittleBit checkpoint into a plain dense MLX checkpoint.

This is the universal-compatibility path: each folded LittleBit layer is merged
into a single dense weight ``W = W_out @ W_in`` so that *stock* mlx-lm (without
this patch) can load the result.  The trade-off is that the low-rank /
low-bit memory savings are lost; use the runtime loader
(:func:`mlx_littlebit.patch_mlx_lm`) if you want to keep them.

The conversion is **streaming**: checkpoint tensors are read one at a time
from their safetensors shards, merged/folded, and appended to output shards
that are flushed to disk, so peak memory is a few layers instead of the whole
dense model.  Output can be sharded with ``--max-shard-bytes``.

Usage::

    python -m mlx_littlebit.convert --src path/to/littlebit --dst out_dir
    python -m mlx_littlebit.convert --src path/to/littlebit --dst out_dir --tie-embeddings
    python -m mlx_littlebit.convert --src ... --dst ... --max-shard-bytes 1073741824
"""

import argparse
import gc
import json
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

import mlx.core as mx

from .layer import fold_littlebit
from .loading import _extract_factors, is_littlebit_checkpoint, read_littlebit_config

_COPY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
)

_NP_DTYPES = {
    "F16": np.float16,
    "F32": np.float32,
    "F64": np.float64,
    "BF16": np.uint16,  # reinterpreted as bfloat16 below
    "I8": np.int8,
    "U8": np.uint8,
    "I16": np.int16,
    "U16": np.uint16,
    "I32": np.int32,
    "U32": np.uint32,
    "I64": np.int64,
    "U64": np.uint64,
    "BOOL": np.bool_,
}


# ---------------------------------------------------------------------------
# Streaming safetensors reader
# ---------------------------------------------------------------------------
class _SafetensorsReader:
    """Read individual tensors from (possibly sharded) safetensors files.

    ``safe_open`` cannot decode bf16 in every environment, so this parses the
    header and reads raw bytes; only one tensor is materialized at a time.
    """

    def __init__(self, root: Path):
        self._index: Dict[str, Tuple[Path, str, Tuple[int, ...], int, int]] = {}
        self._headers: Dict[Path, int] = {}
        files = sorted(root.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors files in {root}")
        for path in files:
            with open(path, "rb") as f:
                header_len = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(header_len))
                data_start = 8 + header_len
            self._headers[path] = data_start
            for key, info in header.items():
                if key == "__metadata__":
                    continue
                start, end = info["data_offsets"]
                self._index[key] = (
                    path, info["dtype"], tuple(info["shape"]), start, end
                )

    def keys(self):
        return list(self._index)

    def __contains__(self, key):
        return key in self._index

    def dtype(self, key) -> str:
        return self._index[key][1]

    def shape(self, key):
        return self._index[key][2]

    def get(self, key) -> mx.array:
        path, dtype, shape, start, end = self._index[key]
        np_dtype = _NP_DTYPES.get(dtype)
        if np_dtype is None:
            raise TypeError(f"Unsupported safetensors dtype {dtype} for {key}")
        with open(path, "rb") as f:
            f.seek(self._headers[path] + start)
            raw = f.read(end - start)
        array = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
        tensor = mx.array(array)
        if dtype == "BF16":
            tensor = tensor.view(mx.bfloat16)
        return tensor


class _ShardWriter:
    """Buffer output tensors and flush them to ``model*.safetensors`` shards."""

    def __init__(self, dst: Path, limit: int):
        self.dst = dst
        self.limit = limit
        self._current: Dict[str, mx.array] = {}
        self._size = 0
        self._files = []
        self._temp = []
        self.weight_map: Dict[str, str] = {}
        self.total_size = 0
        self.total_parameters = 0

    def add(self, name: str, tensor: mx.array) -> None:
        if self.limit and self.limit > 0 and self._current:
            if self._size + tensor.nbytes > self.limit:
                self._flush()
        self._current[name] = tensor
        self._size += tensor.nbytes
        self.total_size += tensor.nbytes
        self.total_parameters += tensor.size

    def _flush(self) -> None:
        if not self._current:
            return
        temp = self.dst / f".shard-{len(self._files) + 1:05d}.safetensors"
        mx.save_safetensors(str(temp), self._current, metadata={"format": "mlx"})
        for key in self._current:
            self.weight_map[key] = temp.name
        self._temp.append((temp, list(self._current)))
        self._files.append(temp)
        self._current = {}
        self._size = 0
        gc.collect()

    def finalize(self) -> None:
        self._flush()
        total = len(self._temp)
        for idx, (temp, keys) in enumerate(self._temp):
            name = (
                "model.safetensors"
                if total == 1
                else f"model-{idx + 1:05d}-of-{total:05d}.safetensors"
            )
            temp.rename(self.dst / name)
            for key in keys:
                self.weight_map[key] = name


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _lb_prefixes(keys) -> list:
    """``<path>`` prefixes that carry LittleBit factors."""
    key_set = set(keys)
    prefixes = set()
    suffix = ".U_packed"
    for key in keys:
        if key.endswith(suffix):
            prefixes.add(key[: -len(suffix)])
        elif key.endswith(".U") and f"{key[:-2]}.V" in key_set:
            prefixes.add(key[:-2])
    return sorted(prefixes, key=len, reverse=True)


def _quantized_prefixes(keys, config) -> list:
    """Dense prefixes packed by ``nn.quantize`` (e.g. an 8-bit head)."""
    quantization = config.get("quantization")
    if not isinstance(quantization, dict) or not quantization:
        return []
    key_set = set(keys)
    prefixes = {
        key[: -len(".scales")]
        for key in keys
        if key.endswith(".scales") and f"{key[:-7]}.weight" in key_set
    }
    return sorted(prefixes, key=len, reverse=True)


def _match_prefix(key: str, prefixes) -> Optional[str]:
    for prefix in prefixes:
        if key == prefix or key.startswith(prefix + "."):
            return prefix
    return None


def _quant_params(config, prefix) -> dict:
    quantization = config["quantization"]
    params = {
        key: quantization[key]
        for key in ("group_size", "bits", "mode")
        if key in quantization
    }
    entry = quantization.get(prefix)
    if isinstance(entry, dict):
        params.update(entry)
    return params


def _prefix_keys(reader: _SafetensorsReader, prefix: str) -> list:
    return [
        key
        for key in reader.keys()
        if key == prefix or key.startswith(prefix + ".")
    ]


def _dims_from_local(local: dict, path: str):
    if f"{path}.U_shape" in local:
        out_dims = int(local[f"{path}.U_shape"].tolist()[0])
    else:
        out_dims = local[f"{path}.U_packed" if f"{path}.U_packed" in local
                           else f"{path}.U"].shape[0]
    if f"{path}.V_shape" in local:
        in_dims = int(local[f"{path}.V_shape"].tolist()[1])
    else:
        in_dims = local[f"{path}.V_packed" if f"{path}.V_packed" in local
                          else f"{path}.V"].shape[1]
    return out_dims, in_dims


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------
def convert_to_dense(
    src,
    dst,
    dtype=mx.bfloat16,
    tie_embeddings: Optional[bool] = None,
    max_shard_bytes: int = 2 * 1024**3,
) -> Path:
    """Merge LittleBit factors into dense weights and write an mlx-lm model.

    Tensors are streamed from the source shards and written to output shards,
    so peak memory stays near one layer's folded weights instead of the whole
    dense model.  The resulting checkpoint is still the full dense size.

    Args:
        src: Source LittleBit checkpoint directory.
        dst: Destination directory for dense MLX safetensors.
        dtype: Output weight dtype (default ``mx.bfloat16``).
        tie_embeddings: If ``True``, drop ``lm_head`` when
            ``model.embed_tokens`` is present and set
            ``tie_word_embeddings: true`` in ``config.json``. If ``None``,
            respects the source ``config.json`` setting.
        max_shard_bytes: Flush an output shard once it grows beyond this size.
            ``0``/negative writes one file.
    """
    src = Path(src)
    dst = Path(dst)
    if not is_littlebit_checkpoint(src):
        raise ValueError(f"{src} does not look like a LittleBit checkpoint")

    dst.mkdir(parents=True, exist_ok=True)
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    reader = _SafetensorsReader(src)
    keys = reader.keys()

    lb_prefixes = _lb_prefixes(keys)
    quant_prefixes = _quantized_prefixes(keys, config)
    should_tie = (
        tie_embeddings
        if tie_embeddings is not None
        else bool(config.get("tie_word_embeddings", False))
    )
    if should_tie and "model.embed_tokens.weight" in reader:
        config["tie_word_embeddings"] = True

    writer = _ShardWriter(dst, max_shard_bytes)
    handled = set()
    for key in keys:
        if should_tie and key.startswith("lm_head."):
            continue

        prefix = _match_prefix(key, lb_prefixes)
        if prefix is not None:
            if prefix not in handled:
                _convert_littlebit(reader, writer, prefix, dtype)
                handled.add(prefix)
            continue

        prefix = _match_prefix(key, quant_prefixes)
        if prefix is not None:
            if prefix not in handled:
                _dequantize_prefix(reader, writer, config, prefix, dtype)
                handled.add(prefix)
            continue

        writer.add(key, reader.get(key))

    writer.finalize()
    (dst / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": writer.total_size,
                    "total_parameters": writer.total_parameters,
                },
                "weight_map": dict(sorted(writer.weight_map.items())),
            },
            indent=4,
        ),
        encoding="utf-8",
    )

    for key in (
        "quant_func", "quant_mod", "eff_bit", "eff_bit_total", "split_dim",
        "residual", "kv_factor", "min_split_dim", "use_itq", "itq_n_iter",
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


def _convert_littlebit(reader, writer, prefix, dtype) -> None:
    local = {key: reader.get(key) for key in _prefix_keys(reader, prefix)}
    out_dims, in_dims = _dims_from_local(local, prefix)
    factors, residual = _extract_factors(local, prefix, out_dims, in_dims)
    W_in, W_out = fold_littlebit(
        factors, residual=residual, dtype=mx.float32, safe_fp16=False
    )
    merged = (W_out @ W_in).astype(dtype)
    mx.eval(merged)
    writer.add(f"{prefix}.weight", merged)
    if f"{prefix}.bias" in local:
        writer.add(f"{prefix}.bias", local[f"{prefix}.bias"].astype(dtype))
    del local, factors, W_in, W_out, merged
    gc.collect()


def _dequantize_prefix(reader, writer, config, prefix, dtype) -> None:
    weight = reader.get(f"{prefix}.weight")
    scales = reader.get(f"{prefix}.scales")
    params = _quant_params(config, prefix)
    group_size = params.get("group_size")
    bits = params.get("bits")
    mode = params.get("mode", "affine")
    if group_size is None:
        raise ValueError(
            f"{prefix}: config['quantization'] has no group_size; cannot "
            "dequantize this layer"
        )
    if bits is None:
        orig_cols = scales.shape[-1] * group_size
        bits = max(1, round(weight.shape[-1] * 32 / orig_cols))
    biases = (
        reader.get(f"{prefix}.biases")
        if f"{prefix}.biases" in reader
        else None
    )
    dense = mx.dequantize(
        weight,
        scales,
        biases,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )
    mx.eval(dense)
    writer.add(f"{prefix}.weight", dense.astype(dtype))
    del weight, scales, biases, dense
    gc.collect()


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
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=2 * 1024**3,
        help="Flush output shards above this size (0 = single file)",
    )
    args = parser.parse_args(argv)

    dtype = {
        "float32": mx.float32,
        "float16": mx.float16,
        "bfloat16": mx.bfloat16,
    }[args.dtype]
    out = convert_to_dense(
        args.src,
        args.dst,
        dtype=dtype,
        tie_embeddings=args.tie_embeddings,
        max_shard_bytes=args.max_shard_bytes,
    )
    print(f"Wrote dense MLX checkpoint to {out}")


if __name__ == "__main__":
    main()
