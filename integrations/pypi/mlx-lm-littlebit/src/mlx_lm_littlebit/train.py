# Derived from SamsungLabs/LittleBit (CC BY-NC 4.0) through the littlebit-mlx port.

"""Quantization-aware training of LittleBit sub-1-bit models.

Port of the training code in https://github.com/SamsungLabs/LittleBit
(main.py, utils/kd_utils.py and the training path of LittleBitLinear).
Every linear layer except lm_head gets SVD-initialized sign factors and
scales. The model then learns from the original model by distillation.
The output has the format of the PyTorch code, so mlx_lm.load and the
original LittleBit evaluation both load it.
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

from mlx_lm import utils as mlx_lm_utils

from .layers import pack_signs

SMOOTH_SIGN_ALPHA = 100.0


def _sign(x):
    return mx.where(x < 0, -1.0, 1.0).astype(x.dtype)


def _primal(primals):
    return primals[0] if isinstance(primals, (tuple, list)) else primals


@mx.custom_function
def smooth_sign(x):
    return _sign(x)


@smooth_sign.vjp
def _smooth_sign_vjp(primals, cotangent, output):
    x = _primal(primals)
    t = mx.tanh(SMOOTH_SIGN_ALPHA * x)
    return (cotangent * SMOOTH_SIGN_ALPHA * (1 - t * t)).astype(x.dtype)


@mx.custom_function
def ste_binary(x):
    return _sign(x)


@ste_binary.vjp
def _ste_binary_vjp(primals, cotangent, output):
    x = _primal(primals)
    return (cotangent * ((x > -1) & (x < 1))).astype(x.dtype)


QUANT_FUNCS = {"SmoothSign": smooth_sign, "STEBinary": ste_binary}


def split_dim(in_f, out_f, eff_bit, residual, default=1024, ratio=1.0, min_dim=8):
    """The rank that LittleBitLinear selects for a bit budget."""
    s = None
    if eff_bit is not None and in_f * out_f:
        base = in_f + out_f + 16
        if residual:
            s = (in_f * out_f * eff_bit - 32 * (in_f + out_f)) / (2 * base)
        else:
            s = (in_f * out_f * eff_bit - 16 * (in_f + out_f)) / base
    if s:
        s *= ratio
    s = int(s if s is not None else default) // 8 * 8
    return max(s or min_dim, min_dim)


def eff_bits(in_f, out_f, s, residual):
    if residual:
        return (s * 2 * (in_f + out_f + 16) + 32 * (in_f + out_f)) / (in_f * out_f)
    return (s * (in_f + out_f + 16) + 16 * (in_f + out_f)) / (in_f * out_f)


def _svd(x):
    """Thin SVD: U (m, k), S (k,), Vt (k, n) with k = min(m, n).

    The SVD of the small QR factor gives the same singular triplets as the
    full SVD, without the (m, m) or (n, n) factor that mx.linalg.svd returns.
    """
    m, n = x.shape
    if m > n:
        Q, R = mx.linalg.qr(x, stream=mx.cpu)
        Ur, S, Vt = mx.linalg.svd(R, stream=mx.cpu)
        return Q @ Ur, S, Vt
    if m < n:
        U, S, Vt = _svd(x.T)
        return Vt.T, S, U.T
    return mx.linalg.svd(x, stream=mx.cpu)


def randomized_svd(W, k, oversample=16, n_iter=2, key=None):
    """Top-k singular triplets of W by randomized range finding (Halko et al. 2011).

    The products with W run on the GPU; only (n, k + oversample) QR factors
    and a (k + oversample)-square SVD run on the CPU.
    """
    m, n = W.shape
    l = min(k + oversample, m, n)
    Y = W @ mx.random.normal((n, l), key=key)
    for _ in range(n_iter):  # power iterations sharpen the spectrum
        Q, _ = mx.linalg.qr(Y, stream=mx.cpu)
        Q, _ = mx.linalg.qr(W.T @ Q, stream=mx.cpu)
        Y = W @ Q
    Q, _ = mx.linalg.qr(Y, stream=mx.cpu)
    Ub, S, Vt = _svd(Q.T @ W)
    return (Q @ Ub)[:, :k], S[:k], Vt[:k]


def _polar(A, n_iter=15):
    """Orthogonal polar factor of a square A by Newton-Schulz iterations, on the GPU."""
    Y = A / mx.linalg.norm(A)
    I3 = 3.0 * mx.eye(A.shape[0], dtype=A.dtype)
    for _ in range(n_iter):
        Y = 0.5 * Y @ (I3 - Y.T @ Y)
    return Y


def itq_rotation(X, n_iter, key=None):
    """Rotation R that brings X @ R near the corners of the binary hypercube.

    Each ITQ step solves an orthogonal Procrustes problem: R is the polar
    factor of (sign(X R)^T X)^T. Newton-Schulz iterations compute it on the
    GPU, without a CPU SVD per step; if they have not converged (the result
    is not orthogonal), the SVD path of the PyTorch code is used instead.
    """
    d = X.shape[1]
    Q, Rq = mx.linalg.qr(mx.random.normal((d, d), key=key), stream=mx.cpu)
    R0 = Q * mx.sign(mx.diagonal(Rq))[None, :]
    R = R0
    for _ in range(n_iter):
        R = _polar((mx.sign(X @ R).T @ X).T)
    if mx.abs(R.T @ R - mx.eye(d)).max().item() < 1e-4:
        return R
    R = R0
    for _ in range(n_iter):
        Up, _, Vtp = _svd(mx.sign(X @ R).T @ X)
        R = Vtp.T @ Up.T
        mx.eval(R)
    return R


def rank_one(X):
    """Leading singular pair of a non-negative matrix, with a positive sign."""
    U, S, Vt = _svd(X)
    r = mx.sqrt(S[0])
    u, v = (U[:, 0] * r)[None], (Vt[0] * r)[None]
    if u.sum().item() < 0:
        u, v = -u, -v
    return u, v


def decompose(W, s, use_itq=False, itq_n_iter=50, key=None, svd="full"):
    """W (out, in) -> U, V, u1, u2, v1, v2.

    ``svd="randomized"`` computes only the top ``s`` singular triplets of W
    (faster on large layers, slightly less exact); ``"full"`` is the exact
    SVD of the PyTorch code.
    """
    if s > min(W.shape):
        raise ValueError(f"Rank {s} is larger than the weight {W.shape} allows")
    if svd == "randomized":
        k_svd, key = mx.random.split(key) if key is not None else (None, None)
        Ut, S, Vt = randomized_svd(W, s, key=k_svd)
    elif svd == "full":
        Ut, S, Vt = _svd(W)
    else:
        raise ValueError(f"svd must be 'full' or 'randomized', not {svd!r}")
    sq = mx.sqrt(S[:s])
    U, V = Ut[:, :s] * sq, sq[:, None] * Vt[:s]
    if use_itq:
        R = itq_rotation(mx.concatenate([U, V.T]), itq_n_iter, key)
        U, V = U @ R, R.T @ V
    v1, v2 = rank_one(mx.abs(V))
    u1, u2 = rank_one(mx.abs(U))
    mx.eval(U, V, u1, u2, v1, v2)
    return U, V, u1, u2, v1, v2


def approximation(U, V, u1, u2, v1, v2):
    return (_sign(U) * (u1.T @ u2)) @ (_sign(V) * (v1.T @ v2))


_NAMES = ("U", "V", "u1", "u2", "v1", "v2")


class TrainableLittleBitLinear(nn.Module):
    """LittleBit linear layer with float latent factors, signed in the forward pass."""

    def __init__(self, in_f, out_f, s, residual=False, bias=False, quant_func="SmoothSign", eff_bit=None):
        super().__init__()
        self.in_features, self.out_features, self.split_dim = in_f, out_f, s
        self.residual = residual
        self.quant_func = quant_func
        self.eff_bit_target = eff_bit
        self.compute_dtype = None  # None: the dtype of the input
        shapes = {"U": (out_f, s), "V": (s, in_f), "u1": (1, out_f), "u2": (1, s), "v1": (1, s), "v2": (1, in_f)}
        for sfx in self._suffixes():
            for n in _NAMES:
                setattr(self, n + sfx, mx.zeros(shapes[n]))
        if bias:
            self.bias = mx.zeros((out_f,))

    def _suffixes(self):
        return ("", "_R") if self.residual else ("",)

    def _branch(self, x, sfx):
        """One factor pair applied to x, scaling the activations (reference form)."""
        q, dt = QUANT_FUNCS[self.quant_func], x.dtype
        Vq = q(self["V" + sfx]).astype(dt)
        Uq = q(self["U" + sfx]).astype(dt)
        h = ((x * self["v2" + sfx].astype(dt)) @ Vq.T) * (self["v1" + sfx] * self["u2" + sfx]).astype(dt)
        return (h @ Uq.T) * self["u1" + sfx].astype(dt)

    def folded_factors(self, dtype):
        """W_in (b*s, in) and W_out (out, b*s) with the scales in them, b = 1 or 2 pairs.

        y = x @ W_in.T @ W_out.T is the layer: the main and residual pairs
        become one pair of matmuls, and the scales cost one product over
        the factors instead of three over the activations.
        """
        q = QUANT_FUNCS[self.quant_func]
        W_in, W_out = [], []
        for sfx in self._suffixes():
            mid = (self["v1" + sfx] * self["u2" + sfx]).astype(dtype).T  # (s, 1)
            W_in.append(q(self["V" + sfx]).astype(dtype) * self["v2" + sfx].astype(dtype) * mid)
            W_out.append(q(self["U" + sfx]).astype(dtype) * self["u1" + sfx].astype(dtype).T)
        if len(W_in) == 1:
            return W_in[0], W_out[0]
        return mx.concatenate(W_in, axis=0), mx.concatenate(W_out, axis=1)

    def __call__(self, x):
        # Mixed precision: the parameters stay in their own dtype (float32 for
        # training); the products run in compute_dtype (bfloat16 for mlx-lm
        # models), even when a float32 norm weight has promoted x.
        if self.compute_dtype is not None:
            x = x.astype(self.compute_dtype)
        W_in, W_out = self.folded_factors(x.dtype)
        y = (x @ W_in.T) @ W_out.T
        if "bias" in self:
            y = y + self.bias.astype(y.dtype)
        return y

    @classmethod
    def from_weight(cls, W, bias=None, eff_bit=None, residual=False, ratio=1.0, default_split=1024,
                    min_split=8, use_itq=False, itq_n_iter=50, quant_func="SmoothSign", key=None, svd="full"):
        out_f, in_f = W.shape
        s = split_dim(in_f, out_f, eff_bit, residual, default_split, ratio, min_split)
        layer = cls(in_f, out_f, s, residual, bias is not None, quant_func, eff_bit)
        W = W.astype(mx.float32)
        k1, k2 = mx.random.split(key) if key is not None else (None, None)
        main = decompose(W, s, use_itq, itq_n_iter, k1, svd)
        layer.update(dict(zip(_NAMES, main)))
        if residual:
            res = decompose(W - approximation(*main), s, use_itq, itq_n_iter, k2, svd)
            layer.update({n + "_R": t for n, t in zip(_NAMES, res)})
        if bias is not None:
            layer.bias = bias.astype(mx.float32)
        return layer

    def dense_weight(self):
        W = approximation(*(self[n] for n in _NAMES))
        if self.residual:
            W = W + approximation(*(self[n + "_R"] for n in _NAMES))
        return W

    def to_lora(self, r=8, scale=20.0, dropout=0.0):
        from .lora import LoRALittleBitLinear

        return LoRALittleBitLinear(self, r=r, scale=scale, dropout=dropout)

    def export(self, dtype=mx.bfloat16):
        """Tensors in the format of the PyTorch LittleBitLinear.state_dict()."""
        target = -1.0 if self.eff_bit_target is None else float(self.eff_bit_target)
        out = {
            "_eff_bit_target": mx.array(target, dtype=dtype),
            "_split_dim_final": mx.array(self.split_dim, dtype=mx.int64),
            "_eff_bit_actual": mx.array(
                eff_bits(self.in_features, self.out_features, self.split_dim, self.residual), dtype=dtype
            ),
        }
        for sfx in self._suffixes():
            for n in ("u1", "u2", "v1", "v2"):
                out[n + sfx] = self[n + sfx].astype(dtype)
            for n in ("U", "V"):
                p = self[n + sfx]
                out[f"{n}{sfx}_packed"] = pack_signs(p).view(mx.int32)
                out[f"{n}{sfx}_shape"] = mx.array(list(p.shape), dtype=mx.int64)
        if "bias" in self:
            out["bias"] = self.bias.astype(dtype)
        return out


class TrainableConcat(nn.Module):
    """A fused projection (Phi-3 qkv_proj) as separate LittleBit layers."""

    def __init__(self, parts: dict):
        super().__init__()
        self.names = list(parts)
        self.parts = list(parts.values())

    def __call__(self, x):
        return mx.concatenate([p(x) for p in self.parts], axis=-1)


def _parent(model, path):
    obj = model
    *head, last = path.split(".")
    for p in head:
        obj = obj[int(p)] if isinstance(obj, list) else obj[p]
    return obj, last


def convert_to_trainable(model, config, args, verbose=True):
    """Replace each nn.Linear except lm_head with an initialized trainable layer."""
    key = mx.random.key(args.seed)
    linears = [
        (p, m)
        for p, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
        if isinstance(m, nn.Linear) and "lm_head" not in p
    ]
    common = dict(
        eff_bit=args.eff_bit, residual=args.residual, default_split=args.split_dim,
        min_split=args.min_split_dim, use_itq=args.use_itq, itq_n_iter=args.itq_n_iter,
        quant_func=args.quant_func, svd=getattr(args, "svd", "full"),
    )
    for i, (path, lin) in enumerate(linears):
        key, sub = mx.random.split(key)
        W = lin.weight.astype(mx.float32)
        b = lin["bias"] if "bias" in lin else None
        parent, name = _parent(model, path)
        if name == "qkv_proj":
            # The PyTorch code splits Phi-3's fused projection before it quantizes.
            n_h, n_kv = config["num_attention_heads"], config["num_key_value_heads"]
            hd = config.get("head_dim") or config["hidden_size"] // n_h
            q, kv = n_h * hd, n_kv * hd
            spans = {"q_proj": (0, q, 1.0), "k_proj": (q, q + kv, args.kv_factor),
                     "v_proj": (q + kv, q + 2 * kv, args.kv_factor)}
            parts = {}
            for (n, (a, z, ratio)), k in zip(spans.items(), mx.random.split(sub, 3)):
                parts[n] = TrainableLittleBitLinear.from_weight(
                    W[a:z], None if b is None else b[a:z], ratio=ratio, key=k, **common
                )
            setattr(parent, name, TrainableConcat(parts))
        else:
            ratio = args.kv_factor if path.endswith((".k_proj", ".v_proj")) else 1.0
            layer = TrainableLittleBitLinear.from_weight(W, b, ratio=ratio, key=sub, **common)
            if isinstance(parent, list):
                parent[int(name)] = layer
            else:
                setattr(parent, name, layer)
        if verbose:
            print(f"\r[INFO] Initialized {i + 1}/{len(linears)} layers", end="", flush=True)
    if verbose:
        print()


def export_state(model, dtype=mx.bfloat16):
    """All tensors with the names that the PyTorch LittleBit checkpoints use."""
    from .api import littlebit_state

    return littlebit_state(model, dtype)


def quant_params(args):
    """The quantization settings that config.json of a LittleBit checkpoint keeps."""
    return {
        "quant_func": args.quant_func,
        "eff_bit": args.eff_bit,
        "split_dim": args.split_dim,
        "residual": args.residual,
        "kv_factor": args.kv_factor,
        "min_split_dim": args.min_split_dim,
        "quant_mod": "LittleBitLinear",
        "use_itq": args.use_itq,
        "itq_n_iter": args.itq_n_iter,
    }


# Data, grouped as in utils/datautils.py of the PyTorch code.


def _wikitext(split):
    try:
        from datasets import load_dataset

        return load_dataset("wikitext", "wikitext-2-raw-v1", split=split)["text"]
    except ImportError:
        import pandas as pd
        from huggingface_hub import hf_hub_download

        f = hf_hub_download(
            "Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", repo_type="dataset"
        )
        return list(pd.read_parquet(f)["text"])


def _c4_train():
    from huggingface_hub import hf_hub_download

    f = hf_hub_download("allenai/c4", "en/c4-train.00000-of-01024.json.gz", repo_type="dataset")
    with gzip.open(f, "rt", encoding="utf-8") as fid:
        return [json.loads(line)["text"] for line in fid]


def load_blocks(name, tokenizer, seq_len, text_file=None):
    if text_file:
        docs = [Path(text_file).read_text(encoding="utf-8")]
    elif name == "wikitext2":
        docs = ["\n\n".join(_wikitext("train"))]
    elif name == "c4":
        docs = _c4_train()
    elif name == "c4_wiki":
        docs = _c4_train() + ["\n\n".join(_wikitext("train"))]
    else:
        raise ValueError(f"Unknown dataset {name}")
    hf = tokenizer._tokenizer
    blocks = []
    # Tokenize 1000 documents at a time and drop the remainder of each group.
    for i in range(0, len(docs), 1000):
        flat = [t for ids in hf(docs[i : i + 1000])["input_ids"] for t in ids]
        n = len(flat) // seq_len * seq_len
        blocks.extend(flat[j : j + seq_len] for j in range(0, n, seq_len))
    if not blocks:
        raise ValueError(f"Not enough text for one block of {seq_len} tokens")
    return np.array(blocks, dtype=np.int32)


# Hidden states: record the output of each block and of the final norm.


class _Tap(nn.Module):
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
        raise ValueError("LittleBit training needs a model with .layers and .norm")
    return inner


def add_taps(model, checkpoint=False):
    bb = _backbone(model)
    store = types.SimpleNamespace(outputs=[None] * (len(bb.layers) + 1))
    bb.layers = [_Tap(l, store, i, checkpoint) for i, l in enumerate(bb.layers)]
    bb.norm = _Tap(bb.norm, store, len(bb.layers))
    return store


def remove_taps(model):
    bb = _backbone(model)
    bb.layers = [l.inner if isinstance(l, _Tap) else l for l in bb.layers]
    if isinstance(bb.norm, _Tap):
        bb.norm = bb.norm.inner


def forward_with_hidden(model, store, tokens):
    logits = model(tokens)
    n = len(store.outputs) - 1
    # As hidden_states[1:] in Transformers: the last block output is normalized.
    return logits, store.outputs[: n - 1] + [store.outputs[n]]


def kd_losses(s_logits, s_reps, t_logits, t_reps, l2l_scale):
    log_q = nn.log_softmax(s_logits.astype(mx.float32), axis=-1)
    log_p = nn.log_softmax(t_logits.astype(mx.float32), axis=-1)
    kd = (mx.exp(log_p) * (log_p - log_q)).sum() / s_logits.shape[0]
    l2l = sum(((s.astype(mx.float32) - t.astype(mx.float32)) ** 2).mean() for s, t in zip(s_reps, t_reps))
    return kd, l2l_scale * l2l


def save(student, model_path, tokenizer, out_dir, quant_params):
    out_dir.mkdir(parents=True, exist_ok=True)
    remove_taps(student)
    mx.save_safetensors(str(out_dir / "model.safetensors"), export_state(student), metadata={"format": "pt"})
    config = json.loads((model_path / "config.json").read_text())
    config.update(quant_params)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "littlebit_config.json").write_text(json.dumps(quant_params, indent=2))
    if (model_path / "generation_config.json").exists():
        shutil.copy(model_path / "generation_config.json", out_dir)
    tokenizer._tokenizer.save_pretrained(str(out_dir))


def train(args):
    mx.random.seed(args.seed)
    np.random.seed(args.seed)
    model_path = mlx_lm_utils._download(args.model)
    tokenizer = mlx_lm_utils.load_tokenizer(model_path)
    if args.init_only:
        model, config = mlx_lm_utils.load_model(model_path)
        tic = time.perf_counter()
        convert_to_trainable(model, config, args)
        print(f"[INFO] Initialization took {time.perf_counter() - tic:.0f} s")
        save(model, model_path, tokenizer, Path(args.mlx_path), quant_params(args))
        print(f"[INFO] Saved the initialized (untrained) LittleBit model to {args.mlx_path}")
        return
    data = load_blocks(args.dataset, tokenizer, args.seq_len, args.data_path)
    print(f"[INFO] {len(data)} blocks of {args.seq_len} tokens")

    teacher, config = mlx_lm_utils.load_model(model_path)
    teacher.freeze()
    student, _ = mlx_lm_utils.load_model(model_path)
    tic = time.perf_counter()
    convert_to_trainable(student, config, args)
    print(f"[INFO] Initialization took {time.perf_counter() - tic:.0f} s")

    # Embeddings and lm_head are frozen and shared with the teacher.
    s_bb, t_bb = _backbone(student), _backbone(teacher)
    s_bb.embed_tokens = t_bb.embed_tokens
    if "lm_head" in student and "lm_head" in teacher:
        student.lm_head = teacher.lm_head
    from .api import prepare_qat

    prepare_qat(
        student, only_littlebit=args.only_littlebit, dtype=getattr(mx, getattr(args, "train_dtype", "float32")),
        compute_dtype=getattr(mx, args.compute_dtype) if getattr(args, "compute_dtype", None) else None,
    )
    params = quant_params(args)

    t_store = add_taps(teacher)
    s_store = add_taps(student, checkpoint=args.grad_checkpoint)
    per_step = args.batch_size * args.grad_accum
    steps = max(1, math.ceil(len(data) * args.epochs / per_step))
    if args.iters:
        steps = min(steps, args.iters)
    warmup = max(1, math.ceil(args.warmup_ratio * steps))
    schedule = optim.join_schedules(
        [optim.linear_schedule(0.0, args.learning_rate, warmup),
         optim.cosine_decay(args.learning_rate, max(steps - warmup, 1), 0.0)],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=schedule, betas=[0.9, 0.999], eps=1e-8, weight_decay=0.0)

    def loss_fn(model, tokens, t_logits, t_reps):
        s_logits, s_reps = forward_with_hidden(model, s_store, tokens)
        kd, l2l = kd_losses(s_logits, s_reps, t_logits, t_reps, args.l2l_scale)
        return kd + l2l, (kd, l2l)

    value_and_grad = nn.value_and_grad(student, loss_fn)

    def loss_and_grad(tokens, t_logits, t_reps):
        return value_and_grad(student, tokens, t_logits, t_reps)

    if getattr(args, "compile", True):
        loss_and_grad = mx.compile(loss_and_grad, inputs=student.state, outputs=student.state)
    order = np.concatenate([np.random.permutation(len(data)) for _ in range(math.ceil(args.epochs) + 1)])
    cursor = 0
    tic = time.perf_counter()
    for step in range(1, steps + 1):
        grads, logs = None, np.zeros(3)
        for _ in range(args.grad_accum):
            tokens = mx.array(data[order[cursor : cursor + args.batch_size]])
            cursor += args.batch_size
            t_logits, t_reps = forward_with_hidden(teacher, t_store, tokens)
            mx.eval(t_logits, t_reps)
            (loss, (kd, l2l)), g = loss_and_grad(tokens, t_logits, t_reps)
            g = tree_map(lambda a: a / args.grad_accum, g)
            grads = g if grads is None else tree_map(mx.add, grads, g)
            mx.eval(loss, grads)
            logs += np.array([loss.item(), kd.item(), l2l.item()]) / args.grad_accum
        if getattr(args, "grad_clip", 0) > 0:
            grads, _ = optim.clip_grad_norm(grads, args.grad_clip)
        opt.update(student, grads)
        mx.eval(student.parameters(), opt.state)
        if step % args.steps_per_report == 0 or step in (1, steps):
            tps = step * per_step * args.seq_len / (time.perf_counter() - tic)
            print(
                f"[INFO] Step {step}/{steps}: loss {logs[0]:.3f}, kd {logs[1]:.3f}, "
                f"l2l {logs[2]:.3f}, lr {float(opt.learning_rate):.2e}, {tps:.0f} tok/s, "
                f"peak mem {mx.get_peak_memory() / 1e9:.1f} GB",
                flush=True,
            )

    save(student, model_path, tokenizer, Path(args.mlx_path), params)
    remove_taps(teacher)
    print(f"[INFO] Saved the LittleBit model to {args.mlx_path}")


def main():
    parser = argparse.ArgumentParser(description="LittleBit quantization-aware training.")
    parser.add_argument("--model", "-m", required=True, help="Dense model: path or Hugging Face repo.")
    parser.add_argument("--mlx-path", default="mlx_model", help="Output path for the LittleBit model.")
    parser.add_argument("--dataset", default="wikitext2", choices=["wikitext2", "c4", "c4_wiki"])
    parser.add_argument("--data-path", default=None, help="Train on this text file instead of --dataset.")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--iters", type=int, default=0, help="Stop after this many steps (0: no limit).")
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--l2l-scale", type=float, default=10.0)
    parser.add_argument("--quant-func", default="SmoothSign", choices=list(QUANT_FUNCS))
    parser.add_argument("--eff-bit", type=float, default=1.0, help="Target bits per weight.")
    parser.add_argument("--residual", action="store_true", help="Add the residual factor pair.")
    parser.add_argument("--split-dim", type=int, default=1024)
    parser.add_argument("--kv-factor", type=float, default=1.0)
    parser.add_argument("--min-split-dim", type=int, default=8)
    parser.add_argument("--use-itq", action="store_true", help="LittleBit-2 joint ITQ initialization.")
    parser.add_argument("--itq-n-iter", type=int, default=50)
    parser.add_argument("--svd", default="full", choices=["full", "randomized"],
                        help="randomized: top-k SVD of each weight, a faster initialization.")
    parser.add_argument("--init-only", action="store_true",
                        help="Only initialize the LittleBit layers (SVD, ITQ) and save, without training.")
    parser.add_argument("--only-littlebit", action="store_true",
                        help="Train only the LittleBit layers; keep the norms frozen too.")
    parser.add_argument("--train-dtype", default="float32", choices=["float32", "bfloat16"],
                        help="dtype of the trained parameters; bfloat16 saves memory.")
    parser.add_argument("--compute-dtype", default=None, choices=["bfloat16", "float16", "float32"],
                        help="dtype of the LittleBit products (default: that of the model, bfloat16).")
    parser.add_argument("--grad-clip", type=float, default=1.0,
                        help="Clip the global gradient norm (max_grad_norm of the PyTorch code); 0: off.")
    parser.add_argument("--no-compile", dest="compile", action="store_false",
                        help="Run the training step without mx.compile.")
    parser.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    parser.add_argument("--steps-per-report", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    # Under ``python -m`` this file runs as __main__: use the package's own
    # classes, so that saving recognizes the LittleBit layers.
    from mlx_lm_littlebit.train import main as _main

    _main()
