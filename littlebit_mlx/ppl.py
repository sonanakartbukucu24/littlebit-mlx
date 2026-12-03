"""Perplexity of a LittleBit checkpoint on MLX (port of the PPL part of eval.py).

    python -m littlebit_mlx.ppl --model ./outputs/Llama-2-7b-LittleBit --dataset wikitext2 --seqlen 2048
    python -m littlebit_mlx.ppl --model ... --dataset c4
    python -m littlebit_mlx.ppl --model ... --text-file my_corpus.txt

The datasets match utils/datautils.py of the original repository:
  wikitext2  get_wikitext2: test split joined with "\\n\\n"
  c4         get_c4: 256 random seqlen windows from the first validation shard,
             chosen with random.seed(0) exactly like the original (eval.py's default "c4")
  c4_new     get_c4_new: the first 1100 validation documents joined with " ", cut to 256 windows
"""

import argparse
import gzip
import json
import math
import random

import mlx.core as mx
import mlx.nn as nn
from tqdm import tqdm

from .loader import load

C4_REPO = "allenai/c4"
C4_VALIDATION = "en/c4-validation.00000-of-00008.json.gz"


def _wikitext2_test():
    try:
        from datasets import load_dataset
    except ImportError:  # no `datasets`: read the parquet file directly
        import pandas as pd
        from huggingface_hub import hf_hub_download

        f = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                            repo_type="dataset")
        return list(pd.read_parquet(f)["text"])
    return load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]


def _c4_validation():
    """Texts of the first C4 validation shard, in file order (same order as datasets.load_dataset)."""
    from huggingface_hub import hf_hub_download

    f = hf_hub_download(C4_REPO, C4_VALIDATION, repo_type="dataset")
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        return [json.loads(line)["text"] for line in fh]


def c4_windows(tokenizer, seqlen):
    """utils/datautils.py:get_c4, step for step: same RNG calls in the same order."""
    valdata = _c4_validation()
    random.seed(0)
    windows = []
    for _ in range(256):
        while True:
            i = random.randint(0, len(valdata) - 1)
            ids = tokenizer.encode(valdata[i])
            if len(ids) >= seqlen:
                break
        i = random.randint(0, len(ids) - seqlen - 1)
        windows.extend(ids[i:i + seqlen])
    return windows


def load_tokens(args, tokenizer):
    if args.text_file:
        return tokenizer.encode(open(args.text_file, encoding="utf-8").read())
    if args.dataset == "wikitext2":
        return tokenizer.encode("\n\n".join(_wikitext2_test()))
    if args.dataset == "c4":
        return c4_windows(tokenizer, args.seqlen)
    if args.dataset == "c4_new":
        return tokenizer.encode(" ".join(_c4_validation()[:1100]))[: 256 * args.seqlen]
    raise ValueError(f"unknown dataset {args.dataset}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--dataset", default="wikitext2", choices=["wikitext2", "c4", "c4_new"])
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--max-samples", type=int, default=-1)
    ap.add_argument("--mode", choices=["packed", "folded"], default="packed")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default=None)
    ap.add_argument("--head-bits", type=int, choices=[4, 6, 8], default=None,
                    help="Quantize embeddings and lm_head (kept 16-bit by LittleBit) with MLX affine quantization")
    args = ap.parse_args()

    model, tokenizer, _ = load(args.model, tokenizer=args.tokenizer, mode=args.mode, dtype=args.dtype,
                               head_bits=args.head_bits)
    ids = mx.array(load_tokens(args, tokenizer))
    n = ids.size // args.seqlen
    if args.max_samples > 0:
        n = min(n, args.max_samples)
    if n == 0:
        raise SystemExit("Not enough tokens for one window")

    nll = 0.0
    for i in tqdm(range(n)):
        batch = ids[i * args.seqlen:(i + 1) * args.seqlen][None]
        logits = model(batch).astype(mx.float32)
        loss = nn.losses.cross_entropy(logits[:, :-1], batch[:, 1:], reduction="sum")
        nll += loss.item()
    ppl = math.exp(nll / (n * (args.seqlen - 1)))
    print(f"[{args.text_file or args.dataset}] PPL = {ppl:.4f}  ({n} x {args.seqlen} tokens)")


if __name__ == "__main__":
    main()
