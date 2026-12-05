"""Perplexity evaluation CLI for mlx-littlebit checkpoints.

Evaluates token-level negative log-likelihood and perplexity on a passage or
text file using a sliding window, mirroring ``mlx_lm.perplexity``.

Usage::

    python -m mlx_littlebit.perplexity models/qwen3-8b-littlebit
    python -m mlx_littlebit.perplexity models/qwen3-8b-littlebit --file corpus.txt --packed
"""

import argparse
import math
import time
from pathlib import Path
from typing import Optional

import mlx.core as mx

from .patch import patch

_DEFAULT_TEXT = (
    "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
    "in Paris, France. It is named after the engineer Gustave Eiffel, whose "
    "company designed and built the tower. Constructed from 1887 to 1889 as "
    "the centerpiece of the 1889 World's Fair, it was initially criticized "
    "by some of France's leading artists and intellectuals for its design, "
    "but it has become a global cultural icon of France and one of the most "
    "recognisable structures in the world. The tower is 330 metres tall, "
    "about the same height as an 81-storey building, and the tallest "
    "structure in Paris."
)


def compute_perplexity(
    model,
    tokenizer,
    text: str,
    max_length: int = 512,
    stride: int = 256,
) -> tuple[float, int]:
    """Compute perplexity and evaluated token count on ``text``."""
    token_ids = tokenizer.encode(text)
    n_tokens = len(token_ids)
    if n_tokens < 2:
        raise ValueError("Input text must tokenize to at least 2 tokens.")

    total_nll = 0.0
    total_count = 0
    prev_end = 0

    for begin in range(0, n_tokens - 1, stride):
        end = min(begin + max_length, n_tokens)
        trg_len = end - prev_end
        if trg_len <= 0:
            break

        chunk = mx.array(token_ids[begin:end])[None]
        # Predict token t+1 from position t; slice before the float32 cast.
        shift_logits = model(chunk)[0][:-1].astype(mx.float32)
        shift_labels = chunk[0, 1:]
        log_probs = shift_logits - mx.logsumexp(shift_logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(log_probs, shift_labels[:, None], axis=-1).squeeze(-1)

        # Only score the newly covered target tokens to avoid double-counting overlap.
        eval_start = max(0, nll.shape[0] - trg_len)
        scored = nll[eval_start:]
        total_nll += float(mx.sum(scored))
        total_count += int(scored.shape[0])

        prev_end = end
        if end == n_tokens:
            break

    ppl = math.exp(total_nll / max(1, total_count))
    return ppl, total_count


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate perplexity of a LittleBit model"
    )
    parser.add_argument("model_dir", help="Path to LittleBit checkpoint directory")
    parser.add_argument("--text", default=None, help="Inline text to evaluate")
    parser.add_argument("--file", default=None, help="Path to a UTF-8 text file")
    parser.add_argument(
        "--max-length", type=int, default=512, help="Context window size"
    )
    parser.add_argument(
        "--stride", type=int, default=256, help="Sliding window stride"
    )
    parser.add_argument(
        "--packed",
        action="store_true",
        help="Use packed Metal mode (the default; kept for compatibility)",
    )
    parser.add_argument(
        "--head-bits",
        type=int,
        default=None,
        help="Quantize embeddings/lm_head to N bits (e.g. 4) in packed mode",
    )
    args = parser.parse_args(argv)

    if args.file is not None:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text is not None:
        text = args.text
    else:
        text = _DEFAULT_TEXT

    import os

    if args.packed:
        os.environ["MLX_LITTLEBIT_PACKED"] = "1"
    if args.head_bits:
        os.environ["MLX_LITTLEBIT_HEAD_BITS"] = str(args.head_bits)

    patch()
    from mlx_lm import load

    t0 = time.perf_counter()
    model, tokenizer = load(args.model_dir)
    load_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    ppl, n_tok = compute_perplexity(
        model,
        tokenizer,
        text,
        max_length=args.max_length,
        stride=args.stride,
    )
    eval_s = time.perf_counter() - t1

    print(
        f"model={args.model_dir}  load={load_s:.2f}s  eval={eval_s:.2f}s  "
        f"tokens={n_tok}  perplexity={ppl:.4f}"
    )


if __name__ == "__main__":
    main()
