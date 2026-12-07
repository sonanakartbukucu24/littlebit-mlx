#!/usr/bin/env python3
"""End-to-end LittleBit quantization + QAT demo on WikiText-2.

Downloads a ~0.6B MLX model (default: ``mlx-community/Qwen3-0.6B-bf16``),
quantizes every ``nn.Linear`` to LittleBit factors, then runs quantization-
aware training on WikiText-2 and saves a LittleBit checkpoint in the standard
HF layout.

Examples::

    # full run (defaults)
    python scripts/qat_wikitext.py

    # quick smoke test: 5 steps, tiny batches, no dense baseline
    python scripts/qat_wikitext.py --steps 5 --batch-size 1 --seq-len 128 \
        --eval-batches 1 --log-every 1

    # quantize only (no QAT)
    python scripts/qat_wikitext.py --quantize-only

The saved directory can be loaded with the ordinary mlx-lm API::

    import mlx_lm
    model, tokenizer = mlx_lm.load("littlebit-qwen3-0.6b-qat")

Notes:
    * QAT keeps one float parameter per binary bit, so model size grows while
      training (~16x the packed factors in bf16, ~32x in float32).  The 0.6B
      model fits comfortably on a 16 GB Mac.
    * ``--dtype float32`` doubles latent memory but gives cleaner gradients.
"""

import argparse
import dataclasses
import math
import sys
import time
from pathlib import Path

import numpy as np

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx_littlebit as lb  # noqa: E402

_DTYPES = {"bfloat16": mx.bfloat16, "float32": mx.float32}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_wikitext_tokens(tokenizer, dataset, config, split, max_tokens=None):
    from datasets import load_dataset

    ds = load_dataset(dataset, config, split=split)
    text = "\n\n".join(ds["text"])
    tokens = tokenizer.encode(text)
    if max_tokens:
        tokens = tokens[:max_tokens]
    return np.asarray(tokens, dtype=np.int32)


def batch_from_tokens(tokens, batch_size, seq_len, rng=None):
    """Return ``(batch_size, seq_len + 1)`` windows of token ids."""
    limit = len(tokens) - seq_len - 1
    if limit <= 0:
        raise ValueError(
            f"need more than seq_len+1={seq_len + 1} tokens, got {len(tokens)}"
        )
    rows = []
    for _ in range(batch_size):
        start = int(rng.integers(0, limit)) if rng is not None else 0
        rows.append(tokens[start : start + seq_len + 1])
    return mx.array(np.stack(rows))


def eval_batches(tokens, batch_size, seq_len, count):
    """Deterministic non-overlapping evaluation windows."""
    limit = len(tokens) - seq_len - 1
    n = min(count * batch_size, max(1, limit // (seq_len + 1)))
    out = []
    for i in range(n):
        start = i * (seq_len + 1)
        out.append(tokens[start : start + seq_len + 1])
    if not out:
        return []
    return [mx.array(np.stack(out[i : i + 1])) for i in range(len(out))]


# ---------------------------------------------------------------------------
# Loss / evaluation
# ---------------------------------------------------------------------------
def loss_fn(model, batch):
    logits = model(batch[:, :-1])
    targets = batch[:, 1:]
    return mx.mean(nn.losses.cross_entropy(logits, targets))


def evaluate(model, batches):
    model.eval()
    total = 0.0
    for batch in batches:
        total += loss_fn(model, batch).item()
    model.train()
    return total / max(len(batches), 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Quantize a 0.6B model to LittleBit and QAT it on WikiText-2"
    )
    parser.add_argument(
        "--model",
        default="mlx-community/Qwen3-0.6B-bf16",
        help="HF repo id or local model directory (default: Qwen3-0.6B bf16)",
    )
    parser.add_argument(
        "--dataset", default="Salesforce/wikitext",
        help="HF dataset repo id",
    )
    parser.add_argument(
        "--dataset-config", default="wikitext-2-raw-v1",
    )
    parser.add_argument("--out", default="littlebit-qwen3-0.6b-qat")
    parser.add_argument("--eff-bit", type=float, default=0.55)
    parser.add_argument("--split-dim", type=int, default=None)
    parser.add_argument(
        "--no-residual", action="store_true",
        help="Skip the residual factor pair (half the factors, lower quality)",
    )
    parser.add_argument(
        "--use-itq", action="store_true",
        help="LittleBit-2 joint ITQ initialization (better factors, slower init)",
    )
    parser.add_argument("--itq-n-iter", type=int, default=50)
    parser.add_argument(
        "--quant-func", default="SmoothSign",
        choices=["SmoothSign", "STEBinary"],
        help="Surrogate gradient for the binary forward",
    )
    parser.add_argument(
        "--dtype", default="bfloat16", choices=sorted(_DTYPES),
        help="Latent factor dtype during QAT",
    )
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--baseline", action="store_true",
        help="Evaluate the dense model before quantization",
    )
    parser.add_argument(
        "--quantize-only", action="store_true",
        help="Quantize and save without QAT",
    )
    parser.add_argument(
        "--max-train-tokens", type=int, default=None,
        help="Cap the training corpus (useful for smoke tests)",
    )
    args = parser.parse_args(argv)

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    print(f"Loading model: {args.model}")
    import mlx_lm

    model, tokenizer = mlx_lm.load(args.model)
    config = dataclasses.asdict(model.args)

    print("Loading WikiText-2 ...")
    train_tokens = load_wikitext_tokens(
        tokenizer, args.dataset, args.dataset_config, "train",
        max_tokens=args.max_train_tokens,
    )
    eval_tokens = load_wikitext_tokens(
        tokenizer, args.dataset, args.dataset_config, "validation",
        max_tokens=args.max_train_tokens,
    )
    evals = eval_batches(
        eval_tokens, args.batch_size, args.seq_len, args.eval_batches
    )
    print(f"  train tokens: {len(train_tokens):,}  eval windows: {len(evals)}")
    needed = args.seq_len + 2
    if len(train_tokens) < needed or len(eval_tokens) < needed:
        parser.error(
            f"--max-train-tokens must be at least seq_len+2={needed} "
            f"(train={len(train_tokens)}, eval={len(eval_tokens)})"
        )
    if not evals:
        parser.error(
            f"no evaluation windows fit in {len(eval_tokens)} tokens; "
            f"lower --seq-len or raise --max-train-tokens"
        )

    if args.baseline:
        t0 = time.time()
        dense_loss = evaluate(model, evals)
        print(
            f"Dense baseline: loss {dense_loss:.4f}  "
            f"ppl {math.exp(dense_loss):.2f}  ({time.time() - t0:.1f}s)"
        )

    # ---- Quantize -------------------------------------------------------
    print(
        f"Quantizing to LittleBit (eff_bit={args.eff_bit}, "
        f"split_dim={args.split_dim}, residual={not args.no_residual}) ..."
    )
    t0 = time.time()
    model, lb_config = lb.quantize_model(
        model,
        mode="littlebit",
        eff_bit=args.eff_bit,
        split_dim=args.split_dim,
        residual=not args.no_residual,
        dtype=_DTYPES[args.dtype],
        seed=args.seed,
        use_itq=args.use_itq,
        itq_n_iter=args.itq_n_iter,
        quant_func=args.quant_func,
    )
    mx.eval(model.parameters())
    print(
        f"  converted {lb_config['converted_layers']} layers in "
        f"{time.time() - t0:.1f}s (split_dim={lb_config['split_dim']})"
    )

    lb_loss = evaluate(model, evals)
    print(
        f"LittleBit before QAT: loss {lb_loss:.4f}  "
        f"ppl {math.exp(lb_loss):.2f}"
    )

    if args.quantize_only:
        _save(args, lb, model, tokenizer, config, lb_loss)
        return

    # ---- QAT ------------------------------------------------------------
    prepared = lb.prepare_qat(model)
    trainable = lb.trainable_parameter_count(model)
    print(
        f"QAT: {len(prepared)} layers, {trainable / 1e6:.1f}M trainable "
        f"parameters ({args.dtype} latents)"
    )

    optimizer = optim.AdamW(
        learning_rate=args.lr, weight_decay=args.weight_decay
    )
    value_and_grad = nn.value_and_grad(model, loss_fn)

    def lr_at(step):
        if args.warmup and step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        span = max(1, args.steps - args.warmup)
        t = min(1.0, (step - args.warmup) / span)
        cosine = 0.5 * (1.0 + math.cos(math.pi * t))
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cosine)

    model.train()
    running = None  # accumulate as an array; .item() would sync every micro-batch
    started = time.time()
    for step in range(args.steps):
        optimizer.learning_rate = lr_at(step)
        grads = None
        for _ in range(max(1, args.grad_accum)):
            batch = batch_from_tokens(
                train_tokens, args.batch_size, args.seq_len, rng
            )
            loss, g = value_and_grad(model, batch)
            grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
            running = loss if running is None else running + loss
        grads = tree_map(lambda g: g / max(1, args.grad_accum), grads)
        if args.clip_norm:
            grads, _ = optim.clip_grad_norm(grads, args.clip_norm)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)

        if (step + 1) % args.log_every == 0:
            avg = float(running) / (args.log_every * max(1, args.grad_accum))
            per_step = (time.time() - started) / (step + 1)
            print(
                f"  step {step + 1:5d}/{args.steps}  loss {avg:.4f}  "
                f"lr {lr_at(step):.2e}  {per_step:.2f}s/step"
            )
            running = None

        if args.eval_every and (step + 1) % args.eval_every == 0:
            val = evaluate(model, evals)
            print(
                f"  eval @ {step + 1}: loss {val:.4f}  ppl {math.exp(val):.2f}"
            )
            mx.eval(model.parameters())

    final_loss = evaluate(model, evals)
    print(
        f"LittleBit after QAT: loss {final_loss:.4f}  "
        f"ppl {math.exp(final_loss):.2f}  "
        f"(before: {lb_loss:.4f}, delta {final_loss - lb_loss:+.4f})"
    )
    _save(args, lb, model, tokenizer, config, final_loss)


def _save(args, lb, model, tokenizer, config, loss):
    print(f"Saving LittleBit checkpoint to {args.out} ...")
    lb.save(
        args.out,
        args.model,
        model,
        tokenizer,
        config,
        donate_model=True,
    )
    print("Done. Load it with:")
    print(f'  import mlx_littlebit as lb; model, tok = lb.load_model("{args.out}")')
    print(
        "  # or patch mlx-lm first: "
        "import mlx_littlebit; mlx_littlebit.patch(); mlx_lm.load(...)"
    )
    print(
        "  # with the mlx-littlebit drop-in packages, plain mlx_lm.load works."
    )


if __name__ == "__main__":
    main()
