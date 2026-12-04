"""Self-contained tests for mlx_littlebit (run: python tests/run_tests.py).

Covers:
  * binary pack/unpack against an independent NumPy implementation of the
    reference (PyTorch) packer,
  * folded layer math against a NumPy reference of LittleBitLinear.forward,
  * an end-to-end load of a synthetic LittleBit Llama checkpoint through the
    mlx-lm patch, compared with the equivalent dense model.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx_littlebit as lb  # noqa: E402


# ---------------------------------------------------------------------------
# Independent NumPy reference implementations
# ---------------------------------------------------------------------------
def np_pack(t):
    rows, cols = t.shape
    words = (cols + 31) // 32
    pad = words * 32 - cols
    tt = np.concatenate([t, np.ones((rows, pad), t.dtype)], axis=1)
    bits = ((1 - tt.astype(np.int64)) // 2).reshape(rows, words, 32)
    w = (1 << np.arange(32)).astype(np.int64)
    return (bits * w).sum(2).astype(np.int32)


def np_unpack(packed, shape):
    rows, cols = shape
    shifts = np.arange(32, dtype=np.int64)
    bits = (packed.astype(np.int64)[:, :, None] >> shifts) & 1
    bits = bits.reshape(rows, -1)[:, :cols]
    return (1 - 2 * bits).astype(np.float32)


def np_fold(U, V, u1, u2, v1, v2):
    Uq = np.where(U < 0, -1.0, 1.0).astype(np.float32)
    Vq = np.where(V < 0, -1.0, 1.0).astype(np.float32)
    W_in = v1.reshape(-1, 1) * Vq * v2.reshape(1, -1)
    W_out = u1.reshape(-1, 1) * Uq * u2.reshape(1, -1)
    return W_in, W_out


def test_binary_roundtrip():
    rng = np.random.default_rng(0)
    for shape in [(3, 70), (5, 32), (2, 33), (4, 128)]:
        t = rng.choice([-1, 1], size=shape).astype(np.int8)
        np_packed = np_pack(t)
        mx_packed = np.array(lb.pack_binary(mx.array(t)).astype(mx.int32))
        assert np.array_equal(np_packed, mx_packed), (shape, np_packed, mx_packed)
        back = np.array(lb.unpack_binary(mx.array(np_packed), shape))
        assert np.array_equal(back, t.astype(np.float32)), shape

    # Top bit set / negative int32 words must unpack correctly.
    t = np.random.default_rng(1).choice([-1, 1], size=(2, 64)).astype(np.int8)
    p = np_pack(t)
    assert p.min() < 0  # exercise two's-complement words
    back = np.array(lb.unpack_binary(mx.array(p), t.shape))
    assert np.array_equal(back, t.astype(np.float32))
    print("ok  binary pack/unpack")


def test_fold_math():
    rng = np.random.default_rng(2)
    out_d, in_d, s = 12, 20, 8
    U = rng.choice([-1.0, 1.0], size=(out_d, s)).astype(np.float32)
    V = rng.choice([-1.0, 1.0], size=(s, in_d)).astype(np.float32)
    u1 = rng.standard_normal((1, out_d)).astype(np.float32)
    u2 = rng.standard_normal((1, s)).astype(np.float32)
    v1 = rng.standard_normal((1, s)).astype(np.float32)
    v2 = rng.standard_normal((1, in_d)).astype(np.float32)

    W_in_np, W_out_np = np_fold(U, V, u1, u2, v1, v2)
    W_in, W_out = lb.fold_factors(
        mx.array(U), mx.array(V), mx.array(u1), mx.array(u2),
        mx.array(v1), mx.array(v2),
    )
    assert np.allclose(np.array(W_in), W_in_np, atol=1e-6)
    assert np.allclose(np.array(W_out), W_out_np, atol=1e-6)

    x = rng.standard_normal((3, in_d)).astype(np.float32)
    ref = (x @ W_in_np.T) @ W_out_np.T
    layer = lb.LittleBitLinear(in_d, out_d, s, bias=False)
    layer.W_in = W_in
    layer.W_out = W_out
    got = np.array(layer(mx.array(x)))
    assert np.allclose(got, ref, atol=1e-5), np.abs(got - ref).max()

    # Residual: stacked fold must equal main + residual.
    Ur = rng.choice([-1.0, 1.0], size=(out_d, s)).astype(np.float32)
    Vr = rng.choice([-1.0, 1.0], size=(s, in_d)).astype(np.float32)
    ur1 = rng.standard_normal((1, out_d)).astype(np.float32)
    ur2 = rng.standard_normal((1, s)).astype(np.float32)
    vr1 = rng.standard_normal((1, s)).astype(np.float32)
    vr2 = rng.standard_normal((1, in_d)).astype(np.float32)
    Wi_r, Wo_r = np_fold(Ur, Vr, ur1, ur2, vr1, vr2)
    ref_r = ref + (x @ Wi_r.T) @ Wo_r.T
    factors = dict(
        U=mx.array(U), V=mx.array(V), u1=mx.array(u1), u2=mx.array(u2),
        v1=mx.array(v1), v2=mx.array(v2),
        U_R=mx.array(Ur), V_R=mx.array(Vr), u1_R=mx.array(ur1),
        u2_R=mx.array(ur2), v1_R=mx.array(vr1), v2_R=mx.array(vr2),
    )
    Win2, Wout2 = lb.fold_littlebit(factors, residual=True)
    layer2 = lb.LittleBitLinear(in_d, out_d, 2 * s, bias=False)
    layer2.W_in, layer2.W_out = Win2, Wout2
    got2 = np.array(layer2(mx.array(x)))
    assert np.allclose(got2, ref_r, atol=1e-5), np.abs(got2 - ref_r).max()
    print("ok  fold math (main + residual)")


# ---------------------------------------------------------------------------
# End-to-end synthetic checkpoint
# ---------------------------------------------------------------------------
def _make_synthetic_checkpoint(root: Path, seed=3):
    from mlx_lm.models.llama import Model, ModelArgs

    cfg = dict(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        rms_norm_eps=1e-5,
        vocab_size=128,
        tie_word_embeddings=False,
        max_position_embeddings=64,
    )
    args = ModelArgs.from_dict(cfg)
    model = Model(args)

    rng = np.random.default_rng(seed)
    params = dict(tree_flatten(model.parameters()))
    leaves = dict(tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    weights = {}

    split = 16
    expected_dense = {}
    quant_count = 0
    for name, arr in params.items():
        if name.endswith(".weight") and name != "lm_head.weight":
            leaf = leaves.get(name[: -len(".weight")])
            if isinstance(leaf, nn.Linear):
                out_d, in_d = arr.shape
                s = split
                U = rng.choice([-1.0, 1.0], size=(out_d, s)).astype(np.float32)
                V = rng.choice([-1.0, 1.0], size=(s, in_d)).astype(np.float32)
                u1 = rng.standard_normal((1, out_d)).astype(np.float32) * 0.1
                u2 = rng.standard_normal((1, s)).astype(np.float32) * 0.1
                v1 = rng.standard_normal((1, s)).astype(np.float32) * 0.1
                v2 = rng.standard_normal((1, in_d)).astype(np.float32) * 0.1
                residual = quant_count % 3 == 0

                W_in, W_out = np_fold(U, V, u1, u2, v1, v2)
                W = W_out @ W_in
                weights[f"{name[:-len('.weight')]}.U_packed"] = mx.array(np_pack(U.astype(np.int8)))
                weights[f"{name[:-len('.weight')]}.U_shape"] = mx.array([out_d, s])
                weights[f"{name[:-len('.weight')]}.V_packed"] = mx.array(np_pack(V.astype(np.int8)))
                weights[f"{name[:-len('.weight')]}.V_shape"] = mx.array([s, in_d])
                for k, v in dict(u1=u1, u2=u2, v1=v1, v2=v2).items():
                    weights[f"{name[:-len('.weight')]}.{k}"] = mx.array(v)
                weights[f"{name[:-len('.weight')]}._eff_bit_actual"] = mx.array([1.0])
                weights[f"{name[:-len('.weight')]}._split_dim_final"] = mx.array([s])

                if residual:
                    Ur = rng.choice([-1.0, 1.0], size=(out_d, s)).astype(np.float32)
                    Vr = rng.choice([-1.0, 1.0], size=(s, in_d)).astype(np.float32)
                    ur1 = rng.standard_normal((1, out_d)).astype(np.float32) * 0.1
                    ur2 = rng.standard_normal((1, s)).astype(np.float32) * 0.1
                    vr1 = rng.standard_normal((1, s)).astype(np.float32) * 0.1
                    vr2 = rng.standard_normal((1, in_d)).astype(np.float32) * 0.1
                    Wir, Wor = np_fold(Ur, Vr, ur1, ur2, vr1, vr2)
                    W = W + Wor @ Wir
                    p = name[:-len(".weight")]
                    weights[f"{p}.U_R_packed"] = mx.array(np_pack(Ur.astype(np.int8)))
                    weights[f"{p}.U_R_shape"] = mx.array([out_d, s])
                    weights[f"{p}.V_R_packed"] = mx.array(np_pack(Vr.astype(np.int8)))
                    weights[f"{p}.V_R_shape"] = mx.array([s, in_d])
                    for k, v in dict(u1_R=ur1, u2_R=ur2, v1_R=vr1, v2_R=vr2).items():
                        weights[f"{p}.{k}"] = mx.array(v)

                expected_dense[name] = mx.array(W.astype(np.float32))
                quant_count += 1
                continue
        weights[name] = arr
        expected_dense[name] = arr

    root.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(root / "model.safetensors"), weights)
    config = dict(cfg)
    config.update(quant_func="STEBinary", quant_mod="LittleBitLinear", eff_bit=1.0,
                  split_dim=split, residual=True, kv_factor=1.0, min_split_dim=8,
                  use_itq=False, itq_n_iter=50)
    (root / "config.json").write_text(json.dumps(config, indent=2))
    (root / "littlebit_config.json").write_text(json.dumps({k: config[k] for k in
        ("quant_func", "quant_mod", "eff_bit", "split_dim", "residual")}, indent=2))
    return cfg, expected_dense, quant_count


def test_end_to_end_load():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "tiny-littlebit"
        cfg, expected_dense, nq = _make_synthetic_checkpoint(root)

        # Load through the patched mlx-lm entry point.
        lb.patch()
        from mlx_lm.utils import load_model

        model, config = load_model(root, fold=True)
        assert config["littlebit"]["converted_layers"] == nq, (
            config["littlebit"]["converted_layers"], nq)

        n_lb = sum(1 for _, m in tree_flatten(model.leaf_modules(),
                   is_leaf=nn.Module.is_module) if isinstance(m, lb.LittleBitLinear))
        assert n_lb == nq, (n_lb, nq)

        # Build the equivalent dense model with the same non-quant weights.
        from mlx_lm.models.llama import Model, ModelArgs

        dense = Model(ModelArgs.from_dict(cfg))
        dense.load_weights(list(expected_dense.items()), strict=True)
        dense.eval()
        model.eval()

        ids = mx.array([[1, 5, 9, 12, 3, 7, 2, 11]])
        out_dense = dense(ids)
        out_lb = model(ids)
        diff = float(mx.max(mx.abs(out_dense - out_lb)))
        assert diff < 1e-3, f"max abs diff {diff}"
        print(f"ok  end-to-end load ({nq} layers, max abs diff {diff:.2e})")


def test_detection():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "m"
        _make_synthetic_checkpoint(root)
        assert lb.is_littlebit_checkpoint(root)
        assert lb.read_littlebit_config(root)["split_dim"] == 16
    print("ok  detection/config")


def test_convert_to_dense():
    from mlx_littlebit.convert import convert_to_dense

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "tiny-littlebit"
        dst = Path(tmp) / "dense"
        cfg, expected_dense, _ = _make_synthetic_checkpoint(src)
        convert_to_dense(src, dst, dtype=mx.float32)

        # Stock mlx-lm must load the converted checkpoint.
        lb.patch_mlx_lm()  # no-op for dense; detection must return False
        from mlx_lm.utils import load_model

        assert not lb.is_littlebit_checkpoint(dst)
        model, _ = load_model(dst)
        got = dict(tree_flatten(model.parameters()))
        for name, want in expected_dense.items():
            assert name in got, name
            diff = float(mx.max(mx.abs(got[name] - want)))
            assert diff < 1e-4, (name, diff)
    print("ok  convert_to_dense -> stock mlx-lm load")


def _u32(np_packed):
    return mx.array(np_packed).view(mx.uint32)


def test_packed_metal_layer():
    rng = np.random.default_rng(4)
    out_d, in_d, s = 24, 40, 16
    pairs = []
    for _ in range(2):
        pairs.append(
            dict(
                U=rng.choice([-1.0, 1.0], size=(out_d, s)).astype(np.float32),
                V=rng.choice([-1.0, 1.0], size=(s, in_d)).astype(np.float32),
                u1=rng.standard_normal((1, out_d)).astype(np.float32),
                u2=rng.standard_normal((1, s)).astype(np.float32),
                v1=rng.standard_normal((1, s)).astype(np.float32),
                v2=rng.standard_normal((1, in_d)).astype(np.float32),
            )
        )

    for residual in (False, True):
        used = pairs if residual else pairs[:1]
        layer = lb.LittleBitPackedLinear(
            in_d, out_d, s, residual=residual, dtype=mx.float32
        )
        layer.V_packed = mx.stack(
            [_u32(np_pack(p["V"].astype(np.int8))) for p in used]
        )
        layer.U_packed = mx.stack(
            [_u32(np_pack(p["U"].astype(np.int8))) for p in used]
        )
        layer.v2 = mx.stack(
            [mx.array(p["v2"].reshape(-1)) for p in used]
        )
        layer.v1u2 = mx.stack(
            [mx.array(p["v1"].reshape(-1) * p["u2"].reshape(-1)) for p in used]
        )
        layer.u1 = mx.stack([mx.array(p["u1"].reshape(-1)) for p in used])

        # Decode path (M <= MAX_M) and tiled prefill path (M > MAX_M).
        for M in (1, 3, 40):
            x = rng.standard_normal((M, in_d)).astype(np.float32)
            ref = np.zeros((M, out_d), dtype=np.float32)
            for p in used:
                W_in, W_out = np_fold(
                    p["U"], p["V"], p["u1"], p["u2"], p["v1"], p["v2"]
                )
                ref += (x @ W_in.T) @ W_out.T
            got = np.array(layer(mx.array(x)))
            assert np.allclose(got, ref, atol=1e-4), (residual, M, np.abs(got - ref).max())
    print("ok  packed Metal kernels (decode + tiled, main + residual)")


def test_end_to_end_packed_load():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "tiny-littlebit"
        cfg, expected_dense, nq = _make_synthetic_checkpoint(root)

        model, config = lb.load_littlebit_model(root, fold=False)
        assert config["littlebit"]["mode"] == "packed"
        assert config["littlebit"]["converted_layers"] == nq
        n_packed = sum(
            1 for _, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
            if isinstance(m, lb.LittleBitPackedLinear)
        )
        assert n_packed == nq, (n_packed, nq)

        from mlx_lm.models.llama import Model, ModelArgs

        dense = Model(ModelArgs.from_dict(cfg))
        dense.load_weights(list(expected_dense.items()), strict=True)
        dense.eval()
        model.eval()

        ids = mx.array([[1, 5, 9, 12, 3, 7, 2, 11]])
        diff = float(mx.max(mx.abs(dense(ids) - model(ids))))
        assert diff < 1e-3, f"max abs diff {diff}"
        print(f"ok  end-to-end packed load ({nq} layers, max abs diff {diff:.2e})")


def test_head_quantization():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "tiny-littlebit"
        cfg, _, _ = _make_synthetic_checkpoint(root)
        model, config = lb.load_littlebit_model(
            root, fold=False, head_bits=8, head_group_size=32
        )
        assert config["littlebit"]["head_bits"] == 8
        assert isinstance(model.lm_head, nn.QuantizedLinear)
        assert isinstance(model.model.embed_tokens, nn.QuantizedEmbedding)
        out = model(mx.array([[1, 5, 9, 12]]))
        mx.eval(out)
        assert out.shape[-1] == cfg["vocab_size"]
    print("ok  head quantization (8-bit embeddings/lm_head)")


if __name__ == "__main__":
    test_binary_roundtrip()
    test_fold_math()
    test_packed_metal_layer()
    test_detection()
    test_end_to_end_load()
    test_end_to_end_packed_load()
    test_head_quantization()
    test_convert_to_dense()
    print("\nAll tests passed.")
