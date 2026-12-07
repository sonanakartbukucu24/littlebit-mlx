"""Tests that need only MLX (no PyTorch reference data).

    python -m pytest tests/test_features.py      # or
    python tests/test_features.py

* fp16 safety of folded mode (power-of-two balancing, packed fallback)
* mlx_lm.load patch: detection, LittleBit and plain checkpoints
* speed regressions: ratios against MLX's own dense matmul on the same
  machine, so the thresholds hold on any Apple Silicon GPU
"""

import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import littlebit_mlx  # noqa: E402
import littlebit_mlx.layers as layers_mod  # noqa: E402
from littlebit_mlx import LittleBitLinear, is_littlebit_checkpoint, pack_signs  # noqa: E402

METAL = mx.metal.is_available()  # speed tests and the packed fallback need the GPU kernels


def _random_layer_tensors(a, b, s, scale_in=1.0, scale_out=1.0, residual=True, seed=0):
    mx.random.seed(seed)
    t = {}
    for sfx in ["", "_R"] if residual else [""]:
        t[f"V{sfx}"] = mx.random.normal((s, a))
        t[f"U{sfx}"] = mx.random.normal((b, s))
        t[f"v2{sfx}"] = mx.random.uniform(0.01, 0.1, (1, a))
        t[f"v1{sfx}"] = mx.random.uniform(0.01, 0.1, (1, s)) * scale_in
        t[f"u2{sfx}"] = mx.random.uniform(0.01, 0.1, (1, s))
        t[f"u1{sfx}"] = mx.random.uniform(0.01, 0.1, (1, b)) * scale_out
    return t


def _rel_err(y, ref):
    return float(mx.abs(y.astype(mx.float32) - ref).max() / mx.abs(ref).max())


# --------------------------------------------------------------------- fp16
def test_fp16_folded_balancing():
    """Scales that put W_in far above the fp16 range and W_out far below it."""
    t = _random_layer_tensors(512, 384, 64, scale_in=3e7, scale_out=3e-8)
    x = mx.random.normal((40, 512))
    ref = LittleBitLinear.from_checkpoint(t, residual=True, mode="folded", dtype=mx.float32)(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # balancing alone must suffice: no fallback warning
        layer = LittleBitLinear.from_checkpoint(t, residual=True, mode="folded", dtype=mx.float16)
    assert layer.mode == "folded"
    # Without balancing the folded W_in would be inf in fp16.
    assert _rel_err(layer(x.astype(mx.float16)), ref) < 5e-3


def test_fp16_folded_fallback_to_packed():
    if not METAL:
        return
    t = _random_layer_tensors(512, 384, 64)
    ref_layer = LittleBitLinear.from_checkpoint(t, residual=True, mode="folded", dtype=mx.float32)
    saved = layers_mod.FP16_SAFE_MAX
    layers_mod.FP16_SAFE_MAX = 1e-9  # force the unsafe branch
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            layer = LittleBitLinear.from_checkpoint(t, residual=True, mode="folded", dtype=mx.float16)
    finally:
        layers_mod.FP16_SAFE_MAX = saved
    assert layer.mode == "packed" and len(caught) == 1
    for M in (1, 40):  # decode kernel and tiled prefill kernel
        x = mx.random.normal((M, 512))
        assert _rel_err(layer(x.astype(mx.float16)), ref_layer(x)) < 5e-3


# ------------------------------------------------------------ mlx_lm patch
_TINY_LLAMA = dict(
    model_type="llama", hidden_size=64, intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=96, rms_norm_eps=1e-5,
    rope_theta=10000.0, tie_word_embeddings=False, max_position_embeddings=64,
)


def _write_tiny_checkpoints(root: Path):
    """A random LittleBit Llama and the dense Llama with the same effective weights."""
    from mlx_lm.utils import _get_classes

    Model, Args = _get_classes(_TINY_LLAMA)
    mx.random.seed(1)
    dense_model = Model(Args.from_dict(_TINY_LLAMA))
    params = dict(tree_flatten(dense_model.parameters()))
    lb, dense = {}, {}
    for k, v in params.items():
        mod = k.rsplit(".", 1)[0]
        if k.endswith(".weight") and v.ndim == 2 and "embed" not in k and "lm_head" not in k:
            out_f, in_f = v.shape
            t = _random_layer_tensors(in_f, out_f, 16, seed=len(lb))
            layer = LittleBitLinear.from_checkpoint(t, residual=True, mode="folded", dtype=mx.float32)
            dense[k] = layer.W_out @ layer.W_in
            for sfx in ("", "_R"):
                for n in ("U", "V"):
                    lb[f"{mod}.{n}{sfx}_packed"] = pack_signs(t[f"{n}{sfx}"]).view(mx.int32)
                    lb[f"{mod}.{n}{sfx}_shape"] = mx.array(list(t[f"{n}{sfx}"].shape), dtype=mx.int64)
                for n in ("u1", "u2", "v1", "v2"):
                    lb[f"{mod}.{n}{sfx}"] = t[f"{n}{sfx}"]
        else:
            lb[k] = dense[k] = v
    for name, w in (("littlebit", lb), ("dense", dense)):
        (root / name).mkdir(parents=True)
        mx.save_safetensors(str(root / name / "model.safetensors"), w)
        (root / name / "config.json").write_text(json.dumps(_TINY_LLAMA))
    return root / "littlebit", root / "dense"


def test_mlx_lm_patch():
    import mlx_lm.utils

    with tempfile.TemporaryDirectory() as tmp:
        lb_dir, dense_dir = _write_tiny_checkpoints(Path(tmp))
        assert is_littlebit_checkpoint(lb_dir) and not is_littlebit_checkpoint(dense_dir)
        littlebit_mlx.patch_mlx_lm(verbose=False, mode="packed" if METAL else "folded")
        try:
            lb_model, _ = mlx_lm.utils.load_model(lb_dir)
            dense_model, _ = mlx_lm.utils.load_model(dense_dir)  # plain models load as before
        finally:
            littlebit_mlx.unpatch_mlx_lm()
        n_lb = sum(isinstance(m, LittleBitLinear)
                   for _, m in tree_flatten(lb_model.leaf_modules(), is_leaf=nn.Module.is_module))
        assert n_lb == 14
        assert not any(isinstance(m, LittleBitLinear)
                       for _, m in tree_flatten(dense_model.leaf_modules(), is_leaf=nn.Module.is_module))
        tokens = mx.array([[1, 5, 9, 12, 3, 7, 2, 11, 40, 41]])
        assert _rel_err(lb_model(tokens), dense_model(tokens).astype(mx.float32)) < 1e-4
        assert mlx_lm.utils.load_model.__name__ == "load_model"  # unpatched again


# ----------------------------------------------------------------- speed
def _time_per_call(fn, x, depth=32, reps=10):
    """Average seconds per call, chaining `depth` calls per eval like a model does."""
    def run():
        y = x
        for _ in range(depth):
            y = fn(y) * 0.01
        mx.eval(y)
    for _ in range(3):
        run()
    t = time.perf_counter()
    for _ in range(reps):
        run()
    return (time.perf_counter() - t) / (reps * depth)


def _speed_layers():
    a = 4096
    s = 544  # ~0.55 bits per weight with residual
    t = _random_layer_tensors(a, a, s)
    packed = LittleBitLinear.from_checkpoint(t, residual=True, mode="packed")
    folded = LittleBitLinear.from_checkpoint(t, residual=True, mode="folded")
    W = mx.random.normal((a, a)).astype(mx.bfloat16)
    mx.eval(packed.parameters(), folded.parameters(), W)
    return packed, folded, W


def test_speed_decode():
    """Skipped without a Metal GPU.

    Packed decode reads ~1/29 of the bytes of a dense bf16 layer: it must beat it clearly.

    Measured on M4: 0.19x. A regression like a single-threadgroup kernel gives > 1x.
    """
    if not METAL:
        return
    packed, _, W = _speed_layers()
    x = mx.random.normal((1, 4096)).astype(mx.bfloat16)
    ratio = _time_per_call(packed, x) / _time_per_call(lambda v: v @ W.T, x)
    print(f"  decode: packed / dense bf16 = {ratio:.2f}")
    assert ratio < 0.6, ratio


def test_speed_prefill():
    """Skipped without a Metal GPU.

    Packed prefill (tiled kernel) against folded (MLX matmul on dense factors).

    Measured on M4: 1.21x. Re-reading weights per token gives > 5x.
    """
    if not METAL:
        return
    packed, folded, _ = _speed_layers()
    x = mx.random.normal((512, 4096)).astype(mx.bfloat16)
    ratio = _time_per_call(packed, x, depth=8, reps=5) / _time_per_call(folded, x, depth=8, reps=5)
    print(f"  prefill: packed / folded = {ratio:.2f}")
    assert ratio < 1.6, ratio


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("ALL PASS" if not failed else f"{failed} FAILED")
    sys.exit(bool(failed))
