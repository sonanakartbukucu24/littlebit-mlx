"""Command line text generation with a LittleBit checkpoint on MLX.

    python -m littlebit_mlx.generate --model ./outputs/Llama-2-7b-LittleBit \
        --prompt "The capital of France is" --max-tokens 64
"""

import argparse

from mlx_lm import generate
from mlx_lm.sample_utils import make_sampler

from .loader import load


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="LittleBit checkpoint directory or Hugging Face repo id")
    ap.add_argument("--tokenizer", default=None, help="Tokenizer path/repo if the checkpoint has none")
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--mode", choices=["packed", "folded"], default="packed",
                    help="packed: 1-bit weights + Metal kernel (low memory). folded: dense, like PyTorch fold_for_inference")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default=None)
    ap.add_argument("--head-bits", type=int, choices=[4, 6, 8], default=None,
                    help="Quantize embeddings and lm_head (kept 16-bit by LittleBit) with MLX affine quantization")
    ap.add_argument("--chat", action="store_true", help="Wrap the prompt in the tokenizer's chat template")
    args = ap.parse_args()

    model, tokenizer, _ = load(args.model, tokenizer=args.tokenizer, mode=args.mode, dtype=args.dtype, head_bits=args.head_bits)
    prompt = args.prompt
    if args.chat and tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=args.max_tokens,
        sampler=make_sampler(args.temp, args.top_p),
        verbose=True,
    )


if __name__ == "__main__":
    main()
