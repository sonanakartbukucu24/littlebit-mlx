"""Same-memory comparison: a LittleBit checkpoint vs ordinary MLX-quantized models.

Prints one JSON line per model: weight memory (bytes of all parameters), WikiText-2 test
perplexity (the windows of littlebit_mlx.ppl: 2048 tokens, whole test set), decode speed
(128 greedy tokens, median of 3 runs after one warm-up) and peak memory.

    python tests/bench_compare.py LittleBitLLM/littlebit-qwen3-8b-0.55bpw --littlebit --head-bits 4
    python tests/bench_compare.py mlx-community/Qwen3-1.7B-4bit
"""
import argparse, json, math, statistics, sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from littlebit_mlx.ppl import _wikitext2_test  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--littlebit", action="store_true", help="load with littlebit_mlx (packed mode)")
ap.add_argument("--head-bits", type=int, choices=[4, 6, 8], default=None)
ap.add_argument("--seqlen", type=int, default=2048)
args = ap.parse_args()

if args.littlebit:
    from littlebit_mlx import load
    model, tok, _ = load(args.model, mode="packed", head_bits=args.head_bits)
else:
    from mlx_lm import load
    model, tok = load(args.model)
mx.eval(model.parameters())
weight_bytes = sum(v.nbytes for _, v in tree_flatten(model.parameters()))

ids = mx.array(tok.encode("\n\n".join(_wikitext2_test())))
L = args.seqlen
n = ids.size // L
nll = 0.0
for i in range(n):
    batch = ids[i * L:(i + 1) * L][None]
    logits = model(batch).astype(mx.float32)
    nll += nn.losses.cross_entropy(logits[:, :-1], batch[:, 1:], reduction="sum").item()
ppl = math.exp(nll / (n * (L - 1)))

speeds = []
for _ in range(4):
    for r in stream_generate(model, tok, "The history of the Ottoman Empire", max_tokens=128,
                             sampler=make_sampler(temp=0.0)):
        pass
    speeds.append(r.generation_tps)

print(json.dumps(dict(model=args.model, head_bits=args.head_bits, weight_gb=round(weight_bytes / 1e9, 3),
                      wikitext2_ppl=round(ppl, 3), windows=n, decode_tps=round(statistics.median(speeds[1:]), 1),
                      peak_gb=round(mx.get_peak_memory() / 1e9, 2))))
