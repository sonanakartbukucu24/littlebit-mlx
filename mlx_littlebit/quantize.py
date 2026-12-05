"""Quantize a dense MLX / mlx-lm model to LittleBit factors.

This is the offline half of the training story: it loads a dense checkpoint,
replaces every ``nn.Linear`` with a trainable
:class:`~mlx_littlebit.training.LittleBitTrainableLinear` initialized from a
truncated SVD of that layer's weight, and writes the result in the HF LittleBit
layout.  From there the model can be evaluated directly (the factors are
binarized on export) or fine-tuned with QAT using the helpers in
:mod:`mlx_littlebit.training`.

Usage::

    python -m mlx_littlebit.quantize --model ./dense-model --dst ./littlebit
    python -m mlx_littlebit.quantize --model ./dense-model --dst ./lb \\
        --eff-bit 0.55 --residual
    # explicit latent width instead of a bit budget:
    python -m mlx_littlebit.quantize --model ./dense-model --dst ./lb \\
        --split-dim 160
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import mlx.core as mx

from .api import quantize_model, save_model

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "tokenizer.model",
)

_DTYPES = {
    "float32": mx.float32,
    "float16": mx.float16,
    "bfloat16": mx.bfloat16,
}


def quantize(
    model_path,
    dst,
    eff_bit: float = 0.55,
    split_dim=None,
    residual: bool = False,
    min_split_dim: int = 32,
    dtype=mx.bfloat16,
    scale_iters: int = 4,
    seed: int = 0,
    skip_lm_head: bool = True,
):
    """Load a dense model, quantize it to LittleBit, and save the checkpoint."""
    from mlx_lm import load

    model, _ = load(str(model_path))

    started = time.time()
    model, config = quantize_model(
        model,
        mode="littlebit",
        split_dim=split_dim,
        eff_bit=eff_bit,
        residual=residual,
        min_split_dim=min_split_dim,
        dtype=dtype,
        scale_iters=scale_iters,
        seed=seed,
        skip_lm_head=skip_lm_head,
    )
    infos = config.get("layers", [])
    if not infos:
        raise ValueError(f"No nn.Linear layers found in {model_path}")

    dst = Path(dst)
    save_model(dst, model, dtype=dtype)
    config["source_model"] = str(model_path)
    config["quantize_seconds"] = round(time.time() - started, 2)
    (dst / "littlebit_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    tokenizer_source = Path(model_path)
    for name in _TOKENIZER_FILES:
        candidate = tokenizer_source / name
        if candidate.exists():
            shutil.copy2(candidate, dst / name)
    return dst, infos


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Quantize a dense MLX model to LittleBit factors"
    )
    parser.add_argument("--model", required=True, help="Dense model directory")
    parser.add_argument("--dst", required=True, help="Output checkpoint directory")
    parser.add_argument(
        "--eff-bit",
        type=float,
        default=0.55,
        help="Target bits per weight for the binary factors (default 0.55)",
    )
    parser.add_argument(
        "--split-dim",
        type=int,
        default=None,
        help="Explicit latent width (overrides --eff-bit)",
    )
    parser.add_argument(
        "--residual",
        action="store_true",
        help="Add a residual factor pair",
    )
    parser.add_argument(
        "--min-split-dim", type=int, default=32, help="Lower bound for split_dim"
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=sorted(_DTYPES),
        help="Latent factor dtype (default bfloat16)",
    )
    parser.add_argument(
        "--scale-iters", type=int, default=4, help="ALS iterations for scales"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--keep-lm-head",
        action="store_true",
        help="Also quantize lm_head (off by default, like the reference)",
    )
    args = parser.parse_args(argv)

    out, infos = quantize(
        args.model,
        args.dst,
        eff_bit=args.eff_bit,
        split_dim=args.split_dim,
        residual=args.residual,
        min_split_dim=args.min_split_dim,
        dtype=_DTYPES[args.dtype],
        scale_iters=args.scale_iters,
        seed=args.seed,
        skip_lm_head=not args.keep_lm_head,
    )
    splits = sorted({i["split_dim"] for i in infos})
    print(
        f"Quantized {len(infos)} linear layers "
        f"(split_dim={splits[0] if len(splits) == 1 else splits}, "
        f"residual={args.residual}) -> {out}"
    )


if __name__ == "__main__":
    main()
