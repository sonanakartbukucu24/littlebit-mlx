"""Load and run the real LittleBit qwen3-8b-0.55bpw checkpoint with MLX.

Usage: python scripts/run_real_model.py [model_dir] [max_tokens]
"""

import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx_littlebit as lb

_REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else str(_REPO_ROOT / "models/qwen3-8b-littlebit")
MAX_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 16


def mem_gb():
    try:
        return mx.get_active_memory() / 1e9
    except Exception:
        try:
            return mx.metal.get_active_memory() / 1e9
        except Exception:
            return float("nan")


def main():
    lb.patch()
    from mlx_lm import load

    print(f"[load] {MODEL_DIR}", flush=True)
    t0 = time.time()
    model, tokenizer = load(MODEL_DIR)
    t1 = time.time()
    print(f"[load] done in {t1 - t0:.1f}s  active_mem={mem_gb():.2f} GB", flush=True)

    n_lb = 0
    n_packed = 0
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    for _, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if isinstance(m, lb.LittleBitPackedLinear):
            n_packed += 1
        elif isinstance(m, lb.LittleBitLinear):
            n_lb += 1
    print(
        f"[load] {n_lb} folded + {n_packed} packed LittleBit layers "
        f"(mode={'packed' if n_packed else 'folded'})",
        flush=True,
    )

    prompt = "Merhaba! Kendini tek cümleyle tanıt."
    print(f"[gen] prompt={prompt!r} max_tokens={MAX_TOKENS}", flush=True)

    from mlx_lm import stream_generate

    t2 = time.time()
    n = 0
    last = t2
    for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS):
        n += 1
        now = time.time()
        print(
            f"[tok {n}] {(now - last) * 1000:.0f} ms  {resp.text!r}",
            flush=True,
        )
        last = now
    print(
        f"[gen] done {n} tokens in {time.time() - t2:.1f}s  "
        f"active_mem={mem_gb():.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
