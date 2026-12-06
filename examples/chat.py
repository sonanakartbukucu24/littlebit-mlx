#!/usr/bin/env python3
"""Interactive chat with a LittleBit checkpoint on Apple Silicon.

Works with a stock ``mlx-lm`` install plus this package, or with the drop-in
``mlx-littlebit`` / ``mlx-littlebit-lm`` distributions.

Examples:
    python examples/chat.py models/qwen3-8b-littlebit
    python examples/chat.py LittleBitLLM/littlebit-qwen3-8b-0.55bpw --head-bits 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from any working directory without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx_littlebit  # noqa: E402
from mlx_lm import stream_generate  # noqa: E402
from mlx_lm.generate import make_sampler  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model",
        nargs="?",
        default="models/qwen3-8b-littlebit",
        help="Local checkpoint path or Hugging Face repo id (default: %(default)s)",
    )
    parser.add_argument("--max-tokens", type=int, default=256, help="Tokens per reply")
    parser.add_argument("--temp", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--head-bits", type=int, default=None, help="Quantize embeddings/lm_head")
    parser.add_argument("--fold", action="store_true", help="Use folded dense factors instead of packed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model, tokenizer = mlx_littlebit.load(
        args.model,
        fold=args.fold,
        head_bits=args.head_bits,
    )
    print(f"Loaded {args.model}. Type 'exit' or press Ctrl-D to quit.\n")

    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit", "/exit", "/quit"}:
            break

        print("Assistant: ", end="", flush=True)
        last = None
        for response in stream_generate(
            model,
            tokenizer,
            prompt,
            max_tokens=args.max_tokens,
            sampler=make_sampler(temp=args.temp),
        ):
            print(response.text, end="", flush=True)
            last = response
        print()
        if last is not None:
            print(
                f"[{last.generation_tokens} tokens, "
                f"{last.generation_tps:.1f} tok/s, "
                f"{last.peak_memory:.2f} GB peak]\n"
            )


if __name__ == "__main__":
    main()
