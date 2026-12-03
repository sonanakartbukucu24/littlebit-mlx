"""pytest suite for mlx_littlebit.

Run with::

    pytest
"""

import json
from pathlib import Path

import numpy as np
import pytest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

import mlx_littlebit as lb

REAL_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "qwen3-8b-littlebit"


def _np_pack(t: np.ndarray) -> np.ndarray:
    rows, cols = t.shape
    words = (cols + 31) // 32
    pad = words * 32 - cols
    tt = np.concatenate([t, np.ones((rows, pad), t.dtype)], axis=1)
    bits = ((1 - tt.astype(np.int64)) // 2).reshape(rows, words, 32)
    w = (1 << np.arange(32)).astype(np.int64)
    return (bits * w).sum(2).astype(np.int32)


def _np_fold(U, V, u1, u2, v1, v2):
    Uq = np.where(U < 0, -1.0, 1.0).astype(np.float32)
    Vq = np.where(V < 0, -1.0, 1.0).astype(np.float32)
    W_in = v1.reshape(-1, 1) * Vq * v2.reshape(1, -1)
    W_out = u1.reshape(-1, 1) * Uq * u2.reshape(1, -1)
    return W_in, W_out


@pytest.fixture
def synthetic_checkpoint(tmp_path: Path):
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
    model = Model(ModelArgs.from_dict(cfg))
    rng = np.random.default_rng(3)
    params = dict(tree_flatten(model.parameters()))
    leaves = dict(tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    weights = {}
    expected_dense = {}
    split = 16
    quant_count = 0

    for name, arr in params.items():
        if name.endswith(".weight") and name != "lm_head.weight":
            leaf = leaves.get(name[: -len(".weight")])
            if isinstance(leaf, nn.Linear):
                out_d, in_d = arr.shape
                p = name[: -len(".weight")]
                U = rng.choice([-1.0, 1.0], size=(out_d, split)).astype(np.float32)
                V = rng.choice([-1.0, 1.0], size=(split, in_d)).astype(np.float32)
                u1 = rng.standard_normal((1, out_d)).astype(np.float32) * 0.1
                u2 = rng.standard_normal((1, split)).astype(np.float32) * 0.1
                v1 = rng.standard_normal((1, split)).astype(np.float32) * 0.1
                v2 = rng.standard_normal((1, in_d)).astype(np.float32) * 0.1
                residual = quant_count % 3 == 0

                W_in, W_out = _np_fold(U, V, u1, u2, v1, v2)
                W = W_out @ W_in
                weights[f"{p}.U_packed"] = mx.array(_np_pack(U.astype(np.int8)))
                weights[f"{p}.U_shape"] = mx.array([out_d, split])
                weights[f"{p}.V_packed"] = mx.array(_np_pack(V.astype(np.int8)))
                weights[f"{p}.V_shape"] = mx.array([split, in_d])
                for k, v in dict(u1=u1, u2=u2, v1=v1, v2=v2).items():
                    weights[f"{p}.{k}"] = mx.array(v)
                weights[f"{p}._eff_bit_actual"] = mx.array([1.0])
                weights[f"{p}._split_dim_final"] = mx.array([split])

                if residual:
                    Ur = rng.choice([-1.0, 1.0], size=(out_d, split)).astype(np.float32)
                    Vr = rng.choice([-1.0, 1.0], size=(split, in_d)).astype(np.float32)
                    ur1 = rng.standard_normal((1, out_d)).astype(np.float32) * 0.1
                    ur2 = rng.standard_normal((1, split)).astype(np.float32) * 0.1
                    vr1 = rng.standard_normal((1, split)).astype(np.float32) * 0.1
                    vr2 = rng.standard_normal((1, in_d)).astype(np.float32) * 0.1
                    Wir, Wor = _np_fold(Ur, Vr, ur1, ur2, vr1, vr2)
                    W = W + Wor @ Wir
                    weights[f"{p}.U_R_packed"] = mx.array(_np_pack(Ur.astype(np.int8)))
                    weights[f"{p}.U_R_shape"] = mx.array([out_d, split])
                    weights[f"{p}.V_R_packed"] = mx.array(_np_pack(Vr.astype(np.int8)))
                    weights[f"{p}.V_R_shape"] = mx.array([split, in_d])
                    for k, v in dict(u1_R=ur1, u2_R=ur2, v1_R=vr1, v2_R=vr2).items():
                        weights[f"{p}.{k}"] = mx.array(v)

                expected_dense[name] = mx.array(W.astype(np.float32))
                quant_count += 1
                continue
        weights[name] = arr
        expected_dense[name] = arr

    root = tmp_path / "tiny-littlebit"
    root.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(root / "model.safetensors"), weights)
    config = dict(cfg)
    config.update(
        quant_func="STEBinary",
        quant_mod="LittleBitLinear",
        eff_bit=1.0,
        split_dim=split,
        residual=True,
    )
    (root / "config.json").write_text(json.dumps(config, indent=2))
    (root / "littlebit_config.json").write_text(
        json.dumps(
            {k: config[k] for k in ("quant_func", "quant_mod", "eff_bit", "split_dim", "residual")},
            indent=2,
        )
    )
    return root, cfg, expected_dense, quant_count


def test_binary_roundtrip():
    rng = np.random.default_rng(0)
    for shape in [(3, 70), (5, 32), (2, 33), (4, 128)]:
        t = rng.choice([-1, 1], size=shape).astype(np.int8)
        np_packed = _np_pack(t)
        mx_packed = np.array(lb.pack_binary(mx.array(t)).astype(mx.int32))
        assert np.array_equal(np_packed, mx_packed)
        back = np.array(lb.unpack_binary(mx.array(np_packed), shape))
        assert np.array_equal(back, t.astype(np.float32))


def test_fold_and_fp16_safety():
    rng = np.random.default_rng(2)
    out_d, in_d, s = 12, 20, 8
    U = rng.choice([-1.0, 1.0], size=(out_d, s)).astype(np.float32)
    V = rng.choice([-1.0, 1.0], size=(s, in_d)).astype(np.float32)
    # Deliberately imbalanced scales that would overflow fp16 without balancing.
    u1 = np.full((1, out_d), 1e-3, dtype=np.float32)
    u2 = np.full((1, s), 1.0, dtype=np.float32)
    v1 = np.full((1, s), 1e5, dtype=np.float32)
    v2 = np.full((1, in_d), 1.0, dtype=np.float32)

    W_in, W_out = lb.fold_factors(
        mx.array(U), mx.array(V), mx.array(u1), mx.array(u2),
        mx.array(v1), mx.array(v2), dtype=mx.float16, safe_fp16=True,
    )
    assert mx.all(mx.isfinite(W_in)) and mx.all(mx.isfinite(W_out))
    W_in_ref, W_out_ref = _np_fold(U, V, u1, u2, v1, v2)
    prod = np.array(W_out.astype(mx.float32) @ W_in.astype(mx.float32))
    ref_prod = W_out_ref @ W_in_ref
    assert np.allclose(prod, ref_prod, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("batch", [1, 3, 18])
@pytest.mark.parametrize("residual", [False, True])
def test_packed_fused_kernel_and_cache(batch: int, residual: bool):
    rng = np.random.default_rng(4)
    out_d, in_d, s = 24, 40, 16
    U = rng.choice([-1.0, 1.0], size=(out_d, s)).astype(np.float32)
    V = rng.choice([-1.0, 1.0], size=(s, in_d)).astype(np.float32)
    u1 = rng.standard_normal((1, out_d)).astype(np.float32)
    u2 = rng.standard_normal((1, s)).astype(np.float32)
    v1 = rng.standard_normal((1, s)).astype(np.float32)
    v2 = rng.standard_normal((1, in_d)).astype(np.float32)
    W_in, W_out = _np_fold(U, V, u1, u2, v1, v2)
    x = rng.standard_normal((batch, in_d)).astype(np.float32)
    ref = (x @ W_in.T) @ W_out.T

    layer = lb.LittleBitPackedLinear(
        in_d, out_d, s, residual=residual, dtype=mx.float32, cache_unpacked=True
    )
    layer.V = mx.array(_np_pack(V.astype(np.int8)))
    layer.U = mx.array(_np_pack(U.astype(np.int8)))
    for name, val in dict(u1=u1, u2=u2, v1=v1, v2=v2).items():
        setattr(layer, name, mx.array(val))

    if residual:
        Ur = rng.choice([-1.0, 1.0], size=(out_d, s)).astype(np.float32)
        Vr = rng.choice([-1.0, 1.0], size=(s, in_d)).astype(np.float32)
        ur1 = rng.standard_normal((1, out_d)).astype(np.float32)
        ur2 = rng.standard_normal((1, s)).astype(np.float32)
        vr1 = rng.standard_normal((1, s)).astype(np.float32)
        vr2 = rng.standard_normal((1, in_d)).astype(np.float32)
        Wi_r, Wo_r = _np_fold(Ur, Vr, ur1, ur2, vr1, vr2)
        ref = ref + (x @ Wi_r.T) @ Wo_r.T
        layer.V_R = mx.array(_np_pack(Vr.astype(np.int8)))
        layer.U_R = mx.array(_np_pack(Ur.astype(np.int8)))
        for name, val in dict(u1_R=ur1, u2_R=ur2, v1_R=vr1, v2_R=vr2).items():
            setattr(layer, name, mx.array(val))

    got = np.array(layer(mx.array(x)))
    assert np.allclose(got, ref, atol=1e-4), np.abs(got - ref).max()
    if batch >= 16:
        assert layer._cached_folded is not None
        layer.clear_cache()
        assert layer._cached_folded is None


def test_end_to_end_folded_and_packed(synthetic_checkpoint):
    root, cfg, expected_dense, nq = synthetic_checkpoint
    lb.patch()
    from mlx_lm.models.llama import Model, ModelArgs
    from mlx_lm.utils import load_model

    dense = Model(ModelArgs.from_dict(cfg))
    dense.load_weights(list(expected_dense.items()), strict=True)
    dense.eval()

    ids = mx.array([[1, 5, 9, 12, 3, 7, 2, 11]])
    out_dense = dense(ids)

    model_f, cfg_f = load_model(root)
    assert cfg_f["littlebit"]["converted_layers"] == nq
    assert float(mx.max(mx.abs(out_dense - model_f(ids)))) < 1e-3

    model_p, cfg_p = lb.load_littlebit_model(root, fold=False)
    assert cfg_p["littlebit"]["mode"] == "packed"
    assert float(mx.max(mx.abs(out_dense - model_p(ids)))) < 1e-3


def test_convert_to_dense_and_tie_embeddings(synthetic_checkpoint, tmp_path: Path):
    from mlx_littlebit.convert import convert_to_dense

    root, _, _, _ = synthetic_checkpoint
    dst = tmp_path / "dense-tied"
    convert_to_dense(root, dst, dtype=mx.float32, tie_embeddings=True)

    saved_cfg = json.loads((dst / "config.json").read_text())
    assert saved_cfg["tie_word_embeddings"] is True
    saved_weights = mx.load(str(dst / "model.safetensors"))
    assert "lm_head.weight" not in saved_weights


def test_fused_qkv_mapping_roundtrip():
    """Verify fused qkv_proj <-> separate q/k/v_proj preparation."""
    class SplitAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(32, 16, bias=False)
            self.k_proj = nn.Linear(32, 8, bias=False)
            self.v_proj = nn.Linear(32, 8, bias=False)

    rng = np.random.default_rng(7)
    s = 8
    U = rng.choice([-1.0, 1.0], size=(32, s)).astype(np.float32)
    V = rng.choice([-1.0, 1.0], size=(s, 32)).astype(np.float32)
    weights = {
        "qkv_proj.U_packed": mx.array(_np_pack(U.astype(np.int8))),
        "qkv_proj.U_shape": mx.array([32, s]),
        "qkv_proj.V_packed": mx.array(_np_pack(V.astype(np.int8))),
        "qkv_proj.V_shape": mx.array([s, 32]),
        "qkv_proj.u1": mx.ones((1, 32), dtype=mx.float32),
        "qkv_proj.u2": mx.ones((1, s), dtype=mx.float32),
        "qkv_proj.v1": mx.ones((1, s), dtype=mx.float32),
        "qkv_proj.v2": mx.ones((1, 32), dtype=mx.float32),
    }
    m = SplitAttn()
    m, weights, converted = lb.prepare_littlebit_model(m, weights, fold=True)
    assert len(converted) == 3
    m.load_weights(list(weights.items()), strict=True)
    x = mx.ones((2, 32))
    assert m.q_proj(x).shape == (2, 16)
    assert m.k_proj(x).shape == (2, 8)
    assert m.v_proj(x).shape == (2, 8)


@pytest.mark.skipif(
    not REAL_MODEL_DIR.exists(),
    reason="Real LittleBit checkpoint not downloaded under models/qwen3-8b-littlebit",
)
def test_real_model_smoke():
    model, config = lb.load_littlebit_model(REAL_MODEL_DIR, fold=False)
    assert config["littlebit"]["converted_layers"] > 0
