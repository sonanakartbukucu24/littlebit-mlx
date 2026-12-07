"""LittleBit quantization-aware training on Apple Silicon (port of main.py + KDTrainer).

    python -m littlebit_mlx.train --model Qwen/Qwen3-0.6B --output ./qwen3-0.6b-littlebit \
        --dataset wikitext2 --eff-bit 0.55 --residual --use-itq --epochs 1 --lr 4e-5

What it does, as in the PyTorch code:

* Student: every nn.Linear except lm_head becomes a TrainableLittleBitLinear,
  initialised by SVD (optionally joint ITQ, i.e. LittleBit-2). Embeddings and
  lm_head are frozen; norms and all LittleBit parameters train.
* Teacher: the original model, frozen.
* Loss (utils/kd_utils.py): KL(teacher || student) on the logits with
  reduction "batchmean", plus l2l_scale x the sum over layers of the MSE between
  student and teacher hidden states (outputs of every layer; the last one after
  the final norm, as Hugging Face's hidden_states[1:]).
* AdamW, weight decay 0, linear warmup then cosine decay (HF "cosine").
* Data: WikiText-2 train, C4 train shard 0, or both, tokenized in batches of
  1000 documents and cut into seq_len blocks (utils/datautils.py).
* Output: a Hugging Face directory in the PyTorch LittleBit format (packed bits,
  bf16 scales, littlebit_config.json), loadable by littlebit_mlx and by the
  original eval.py.

Memory on a 16 GB Mac: Qwen3-0.6B at seq 2048 fits; larger models need a
shorter --seq-len. Gradient checkpointing is on per transformer block.
"""

import argparse
import gzip
import json
import math
import shutil
import time
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map
from mlx_lm.utils import _download, load_model, load_tokenizer

from .qat import TrainableLittleBitLinear, convert_to_trainable, export_state

# ----------------------------------------------------------------------------
# Data (utils/datautils.py)
# ----------------------------------------------------------------------------


def _wikitext(split):
    try:
        from datasets import load_dataset

        return load_dataset("wikitext", "wikitext-2-raw-v1", split=split)["text"]
    except ImportError:
        import pandas as pd
        from huggingface_hub import hf_hub_download

        f = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
                            repo_type="dataset")
        return list(pd.read_parquet(f)["text"])


def _c4_train_shard0():
    from huggingface_hub import hf_hub_download

    f = hf_hub_download("allenai/c4", "en/c4-train.00000-of-01024.json.gz", repo_type="dataset")
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        return [json.loads(line)["text"] for line in fh]


def _group(hf_tokenizer, docs, block):
    """datasets.map(tokenize, batched) + map(group_texts, batched): 1000 docs per batch,
    each batch concatenated and cut into blocks, remainder dropped."""
    blocks = []
    for i in range(0, len(docs), 1000):
        ids = hf_tokenizer(docs[i:i + 1000])["input_ids"]
        flat = [t for seq in ids for t in seq]
        n = (len(flat) // block) * block
        blocks.extend(flat[j:j + block] for j in range(0, n, block))
    return blocks


def build_dataset(name, tokenizer, seq_len, text_file=None):
    hf = tokenizer._tokenizer
    if text_file:
        docs = [Path(text_file).read_text(encoding="utf-8")]
    elif name == "wikitext2":
        docs = ["\n\n".join(_wikitext("train"))]
    elif name == "c4":
        docs = _c4_train_shard0()
    elif name == "c4_wiki":
        docs = _c4_train_shard0() + ["\n\n".join(_wikitext("train"))]
    else:
        raise ValueError(f"unknown dataset {name}")
    blocks = _group(hf, docs, seq_len)
    if not blocks:
        raise SystemExit(f"Not enough text for one {seq_len}-token block")
    return np.array(blocks, dtype=np.int32)


# ----------------------------------------------------------------------------
# Hidden states: record the output of every block and of the final norm
# ----------------------------------------------------------------------------


class _Tap(nn.Module):
    """Wraps a module, stores its output in `store`, optionally with gradient checkpointing."""

    def __init__(self, inner, store, index, checkpoint=False):
        super().__init__()
        self.inner = inner
        self._store = store
        self._index = index
        self._fn = nn.utils.checkpoint(inner) if checkpoint else inner

    def __call__(self, *args, **kwargs):
        y = self._fn(*args, **kwargs)
        self._store.outputs[self._index] = y
        return y


def _backbone(model):
    inner = getattr(model, "model", None) or getattr(model, "language_model", None)
    if inner is not None and hasattr(inner, "model"):
        inner = inner.model
    if inner is None or not hasattr(inner, "layers") or not hasattr(inner, "norm"):
        raise ValueError("Training needs a decoder with .layers and .norm (Llama, Qwen, Gemma, Phi-3, ...)")
    return inner


def add_taps(model, checkpoint=False):
    backbone = _backbone(model)
    n = len(backbone.layers)
    store = types.SimpleNamespace(outputs=[None] * (n + 1))
    backbone.layers = [_Tap(layer, store, i, checkpoint) for i, layer in enumerate(backbone.layers)]
    backbone.norm = _Tap(backbone.norm, store, n)
    return store


def remove_taps(model):
    backbone = _backbone(model)
    backbone.layers = [t.inner if isinstance(t, _Tap) else t for t in backbone.layers]
    if isinstance(backbone.norm, _Tap):
        backbone.norm = backbone.norm.inner


def forward_with_hidden(model, store, tokens):
    logits = model(tokens)
    n = len(store.outputs) - 1
    # HF hidden_states[1:]: outputs of blocks 1..N-1, then the final norm instead of block N.
    return logits, store.outputs[: n - 1] + [store.outputs[n]]


# ----------------------------------------------------------------------------
# Loss (KDTrainer.compute_loss)
# ----------------------------------------------------------------------------


def kd_losses(s_logits, s_reps, t_logits, t_reps, l2l_scale):
    B = s_logits.shape[0]
    log_q = nn.log_softmax(s_logits.astype(mx.float32), axis=-1)
    log_p = nn.log_softmax(t_logits.astype(mx.float32), axis=-1)
    kd = (mx.exp(log_p) * (log_p - log_q)).sum() / B  # F.kl_div(..., reduction="batchmean")
    l2l = sum(((s.astype(mx.float32) - t.astype(mx.float32)) ** 2).mean() for s, t in zip(s_reps, t_reps))
    return kd, l2l_scale * l2l


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------


def wikitext2_ppl(model, tokenizer, windows, seq_len=2048):
    if windows <= 0:
        return None
    ids = mx.array(tokenizer.encode("\n\n".join(_wikitext("test"))))
    windows = min(windows, ids.size // seq_len)
    nll = 0.0
    for i in range(windows):
        b = ids[i * seq_len:(i + 1) * seq_len][None]
        nll += nn.losses.cross_entropy(model(b).astype(mx.float32)[:, :-1], b[:, 1:], reduction="sum").item()
    return math.exp(nll / (windows * (seq_len - 1)))


# ----------------------------------------------------------------------------
# Saving (main.py:save_artifacts)
# ----------------------------------------------------------------------------


def save_checkpoint(student, model_path: Path, tokenizer, out_dir: Path, quant_params: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    remove_taps(student)
    state = export_state(student)
    mx.save_safetensors(str(out_dir / "model.safetensors"), state, metadata={"format": "pt"})
    config = json.loads((model_path / "config.json").read_text())
    config.update(quant_params)
    config["use_cache"] = True
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "littlebit_config.json").write_text(json.dumps(quant_params, indent=2))
    for f in ("generation_config.json",):
        if (model_path / f).exists():
            shutil.copy(model_path / f, out_dir / f)
    tokenizer._tokenizer.save_pretrained(str(out_dir))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Dense base model: Hugging Face id or local path")
    ap.add_argument("--output", required=True, help="Directory for the LittleBit checkpoint")
    ap.add_argument("--dataset", default="wikitext2", choices=["wikitext2", "c4", "c4_wiki"])
    ap.add_argument("--text-file", default=None, help="Train on this text file instead of --dataset")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="Stop after this many optimizer steps (0: no limit)")
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.02)
    ap.add_argument("--adam-beta1", type=float, default=0.9)
    ap.add_argument("--adam-beta2", type=float, default=0.999)
    ap.add_argument("--l2l-scale", type=float, default=10.0)
    ap.add_argument("--quant-func", default="SmoothSign", choices=["SmoothSign", "STEBinary"])
    ap.add_argument("--eff-bit", type=float, default=1.0)
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--split-dim", type=int, default=1024)
    ap.add_argument("--kv-factor", type=float, default=1.0)
    ap.add_argument("--min-split-dim", type=int, default=8)
    ap.add_argument("--use-itq", action="store_true", help="LittleBit-2 joint ITQ initialisation")
    ap.add_argument("--itq-n-iter", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--eval-windows", type=int, default=8, help="WikiText-2 test windows for PPL before/after (0: skip)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=0, help="Also save every N steps (0: only at the end)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    mx.random.seed(args.seed)
    np.random.seed(args.seed)
    model_path = Path(args.model) if Path(args.model).is_dir() else _download(args.model)
    out_dir = Path(args.output)

    tokenizer = load_tokenizer(model_path)
    print("[train] preparing data ...", flush=True)
    data = build_dataset(args.dataset, tokenizer, args.seq_len, args.text_file)
    print(f"[train] {len(data)} blocks of {args.seq_len} tokens", flush=True)

    teacher, config = load_model(model_path)
    teacher.freeze()
    teacher.eval()
    student, _ = load_model(model_path)

    t0 = time.perf_counter()
    convert_to_trainable(
        student, config, eff_bit=args.eff_bit, residual=args.residual, split_dim=args.split_dim,
        kv_factor=args.kv_factor, min_split_dim=args.min_split_dim, use_itq=args.use_itq,
        itq_n_iter=args.itq_n_iter, quant_func=args.quant_func, seed=args.seed,
    )
    print(f"[train] initialisation took {time.perf_counter() - t0:.0f} s", flush=True)

    # Frozen embeddings / lm_head are shared with the teacher (no copy). Freeze them
    # before casting, so the cast below never touches the teacher's arrays.
    s_back, t_back = _backbone(student), _backbone(teacher)
    s_back.embed_tokens = t_back.embed_tokens
    if "lm_head" in student and "lm_head" in teacher:
        student.lm_head = teacher.lm_head
    student.unfreeze()
    student.apply_to_modules(lambda k, m: m.freeze() if k.endswith(("embed_tokens", "lm_head")) else None)
    # Everything that trains (norms, LittleBit factors and scales) in fp32.
    student.update(tree_map(lambda p: p.astype(mx.float32) if mx.issubdtype(p.dtype, mx.floating) else p,
                            student.trainable_parameters()))
    student.train()
    mx.eval(student.parameters())

    n_train = sum(v.size for _, v in tree_flatten(student.trainable_parameters()))
    n_lb = sum(1 for _, m in student.named_modules() if isinstance(m, TrainableLittleBitLinear))
    print(f"[train] {n_lb} LittleBit layers, {n_train / 1e6:.1f} M trainable parameters", flush=True)

    quant_params = {
        "quant_func": args.quant_func, "eff_bit": args.eff_bit, "split_dim": args.split_dim,
        "residual": args.residual, "kv_factor": args.kv_factor, "min_split_dim": args.min_split_dim,
        "quant_mod": "LittleBitLinear", "use_itq": args.use_itq, "itq_n_iter": args.itq_n_iter,
    }

    if args.eval_windows:
        print(f"[eval] teacher PPL ({args.eval_windows} windows): {wikitext2_ppl(teacher, tokenizer, args.eval_windows):.3f}", flush=True)
        print(f"[eval] student PPL after init, before training: {wikitext2_ppl(student, tokenizer, args.eval_windows):.3f}", flush=True)

    t_store = add_taps(teacher)
    s_store = add_taps(student, checkpoint=not args.no_grad_checkpoint)

    per_step = args.batch_size * args.grad_accum
    total_steps = max(1, math.ceil(len(data) * args.epochs / per_step))
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = math.ceil(args.warmup_ratio * total_steps)
    sched = optim.join_schedules(
        [optim.linear_schedule(0.0, args.lr, max(warmup, 1)), optim.cosine_decay(args.lr, max(total_steps - warmup, 1), 0.0)],
        [max(warmup, 1)],
    )
    opt = optim.AdamW(learning_rate=sched, betas=[args.adam_beta1, args.adam_beta2], eps=1e-8, weight_decay=0.0)

    def loss_fn(model, tokens, t_logits, t_reps):
        s_logits, s_reps = forward_with_hidden(model, s_store, tokens)
        kd, l2l = kd_losses(s_logits, s_reps, t_logits, t_reps, args.l2l_scale)
        return kd + l2l, (kd, l2l)

    loss_and_grad = nn.value_and_grad(student, loss_fn)

    order = np.concatenate([np.random.permutation(len(data)) for _ in range(math.ceil(args.epochs) + 1)])
    cursor = 0
    print(f"[train] {total_steps} steps x {per_step} blocks, warmup {warmup}", flush=True)
    t_start = time.perf_counter()
    for step in range(1, total_steps + 1):
        grads, logs = None, np.zeros(3)
        for _ in range(args.grad_accum):
            idx = order[cursor:cursor + args.batch_size]
            cursor += args.batch_size
            tokens = mx.array(data[idx])
            t_logits, t_reps = forward_with_hidden(teacher, t_store, tokens)
            t_logits, t_reps = mx.stop_gradient(t_logits), [mx.stop_gradient(r) for r in t_reps]
            mx.eval(t_logits, t_reps)
            (loss, (kd, l2l)), g = loss_and_grad(student, tokens, t_logits, t_reps)
            g = tree_map(lambda a: a / args.grad_accum, g)
            grads = g if grads is None else tree_map(mx.add, grads, g)
            mx.eval(loss, grads)
            logs += np.array([loss.item(), kd.item(), l2l.item()]) / args.grad_accum
        opt.update(student, grads)
        mx.eval(student.parameters(), opt.state)

        if step % args.log_every == 0 or step == 1 or step == total_steps:
            el = time.perf_counter() - t_start
            tok_s = step * per_step * args.seq_len / el
            eta = (total_steps - step) * el / step
            print(f"[train] step {step}/{total_steps}  loss {logs[0]:.4f}  kd {logs[1]:.4f}  l2l {logs[2]:.4f}  "
                  f"lr {float(opt.learning_rate):.2e}  {tok_s:.0f} tok/s  eta {eta / 60:.1f} min  "
                  f"mem {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
        if args.save_every and step % args.save_every == 0 and step != total_steps:
            save_checkpoint(student, model_path, tokenizer, out_dir, quant_params)
            s_store = add_taps(student, checkpoint=not args.no_grad_checkpoint)

    save_checkpoint(student, model_path, tokenizer, out_dir, quant_params)
    print(f"[train] saved to {out_dir}", flush=True)

    if args.eval_windows:
        remove_taps(teacher)
        student.eval()
        print(f"[eval] student PPL after training: {wikitext2_ppl(student, tokenizer, args.eval_windows):.3f}", flush=True)


if __name__ == "__main__":
    main()
