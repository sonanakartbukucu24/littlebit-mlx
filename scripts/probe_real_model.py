"""Probe the real LittleBit checkpoint: chat-templated generation + perplexity.

Usage: python scripts/probe_real_model.py [model_dir]
"""

import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx_littlebit as lb

_REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else str(_REPO_ROOT / "models/qwen3-8b-littlebit")


def main():
    lb.patch()
    from mlx_lm import load, stream_generate

    t0 = time.time()
    model, tokenizer = load(MODEL_DIR)
    print(f"[load] {time.time() - t0:.1f}s", flush=True)

    # --- 1. Perplexity on a short Wikipedia-style passage -------------------
    text = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
        "in Paris, France. It is named after the engineer Gustave Eiffel, whose "
        "company designed and built the tower. Constructed from 1887 to 1889 as "
        "the centerpiece of the 1889 World's Fair, it was initially criticized "
        "by some of France's leading artists and intellectuals for its design, "
        "but it has become a global cultural icon of France and one of the most "
        "recognisable structures in the world. The tower is 330 metres tall."
    )
    ids = mx.array(tokenizer.encode(text))
    logits = model(ids[None])[0]
    lp = logits[:-1] - mx.logsumexp(logits[:-1], axis=-1, keepdims=True)
    nll = -mx.take_along_axis(lp, ids[1:, None], axis=-1).mean()
    print(f"[ppl] tokens={ids.size} perplexity={float(mx.exp(nll)):.2f}", flush=True)

    # --- 2. Chat-templated generation --------------------------------------
    messages = [{"role": "user", "content": "Kendini tek cumleyle tanit."}]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
    print(f"[chat] max_tokens=48", flush=True)
    out = ""
    for r in stream_generate(model, tokenizer, prompt=prompt, max_tokens=48):
        out += r.text
    print(f"[chat] {out!r}", flush=True)

    # --- 3. Raw completion --------------------------------------------------
    for raw in ["The capital of France is", "Albert Einstein was born in"]:
        out = ""
        for r in stream_generate(model, tokenizer, prompt=raw, max_tokens=16):
            out += r.text
        print(f"[raw] {raw!r} -> {out!r}", flush=True)


if __name__ == "__main__":
    main()
