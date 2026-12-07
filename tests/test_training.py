"""Tests for the training / QAT / LoRA additions (mlx_littlebit.training)."""

import dataclasses
import json
import math
import tempfile
from pathlib import Path

import pytest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

import mlx_littlebit as lb


def _metal_available() -> bool:
    metal = getattr(mx, "metal", None)
    try:
        return bool(metal is not None and metal.is_available())
    except Exception:
        return False


HAS_METAL = _metal_available()
NEEDS_METAL = pytest.mark.skipif(not HAS_METAL, reason="Metal GPU not available")


TINY_LLAMA = dict(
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


def _tiny_llama():
    from mlx_lm.models.llama import Model, ModelArgs

    return Model(ModelArgs.from_dict(TINY_LLAMA))


def _rel_error(a, b):
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    return (mx.linalg.norm(a - b) / mx.linalg.norm(b)).item()


def test_trainable_forward_matches_dense_factors():
    mx.random.seed(0)
    layer = lb.LittleBitTrainableLinear.from_linear(
        nn.Linear(24, 30, bias=False), split_dim=8, residual=True,
        dtype=mx.float32,
    )
    x = mx.random.normal((3, 24))
    y = layer(x)

    W_in, W_out = layer._branch("", True)
    y_ref = (x @ W_in.T) @ W_out.T
    W_in_r, W_out_r = layer._branch("_R", True)
    y_ref = y_ref + (x @ W_in_r.T) @ W_out_r.T
    assert _rel_error(y, y_ref) < 1e-4


def test_empty_batch_is_safe():
    mx.random.seed(0)
    packed = lb.LittleBitTrainableLinear.from_linear(
        nn.Linear(16, 20), split_dim=8, dtype=mx.float32
    ).to_packed(dtype=mx.float32)
    assert packed(mx.zeros((0, 16))).shape == (0, 20)
    assert packed(mx.zeros((2, 0, 16))).shape == (2, 0, 20)

    folded = lb.LittleBitLinear(16, 20, 8, bias=True)
    assert folded(mx.zeros((0, 16))).shape == (0, 20)


def test_pack_binary_uses_sign_semantics():
    # Anything below zero is -1, everything else +1 (like binarize()).
    raw = mx.array([[-2.0, 3.0, 0.0, -0.5]])
    expected = mx.array([[-1.0, 1.0, 1.0, -1.0]])
    assert (
        lb.pack_binary(raw).tolist() == lb.pack_binary(expected).tolist()
    )
    assert lb.unpack_binary(lb.pack_binary(raw), [1, 4]).tolist() == [
        [-1.0, 1.0, 1.0, -1.0]
    ]


def test_inference_dtype_prefers_dense_weights():
    from mlx_littlebit.loading import _inference_dtype

    weights = {
        "model.embed_tokens.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "layer.v1": mx.zeros((4,), dtype=mx.float32),
    }
    assert _inference_dtype(weights) == mx.bfloat16
    weights["model.embed_tokens.weight"] = mx.zeros((4, 4), dtype=mx.float16)
    # fp16 checkpoints run the LittleBit layers in bf16 (no scale overflow).
    assert _inference_dtype(weights) == mx.bfloat16
    weights["model.embed_tokens.weight"] = mx.zeros((4, 4), dtype=mx.float32)
    assert _inference_dtype(weights) == mx.float32


def test_folded_layer_keeps_fp16_input_dtype():
    layer = lb.LittleBitLinear(16, 20, 6, bias=True)
    layer.W_in = mx.random.normal((6, 16)).astype(mx.bfloat16)
    layer.W_out = mx.random.normal((20, 6)).astype(mx.bfloat16)
    layer.bias = mx.zeros((20,), dtype=mx.bfloat16)
    y = layer(mx.random.normal((2, 16)).astype(mx.float16))
    assert y.dtype == mx.float16


def test_quantize_model_converts_quantized_linears():
    model = _tiny_llama()
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda path, module: isinstance(module, nn.Linear)
        and path.endswith("q_proj"),
    )
    assert any(
        isinstance(m, nn.QuantizedLinear) for _, m in model.named_modules()
    )
    model, info = lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    assert info["converted_layers"] > 0
    assert not any(
        isinstance(m, nn.QuantizedLinear) for _, m in model.named_modules()
    )


def test_quantized_head_checkpoint_roundtrip(tmp_path: Path):
    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    dst = tmp_path / "lb"
    lb.save_model(dst, model)

    with_head, _ = lb.load_model(dst, head_bits=8)
    assert isinstance(with_head.model.embed_tokens, nn.QuantizedEmbedding)
    assert isinstance(with_head.lm_head, nn.QuantizedLinear)

    dst2 = tmp_path / "lb-head"
    lb.save_model(dst2, with_head)
    reloaded, config = lb.load_model(dst2)
    assert isinstance(reloaded.model.embed_tokens, nn.QuantizedEmbedding)
    assert isinstance(reloaded.lm_head, nn.QuantizedLinear)
    assert "quantization" in config
    assert config["quantization"]["bits"] == 8

    tokens = mx.array([[1, 2, 3]])
    assert _rel_error(reloaded(tokens), with_head(tokens)) < 5e-3


def test_load_weights_accepts_any_safetensors_name(tmp_path: Path):
    from mlx_littlebit.loading import _load_weights

    mx.save_safetensors(
        str(tmp_path / "weights-00001.safetensors"), {"a": mx.zeros((2,))}
    )
    assert set(_load_weights(tmp_path)) == {"a"}


def test_checkpoint_quantization_wins_over_head_bits(tmp_path: Path):
    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    d1 = tmp_path / "a"
    lb.save_model(d1, model)
    with_head, _ = lb.load_model(d1, head_bits=8)
    d2 = tmp_path / "b"
    lb.save_model(d2, with_head)

    # The checkpoint already stores 8-bit head tensors; head_bits=4 must not
    # try to quantize them again (that used to fail under strict=True).
    reloaded, config = lb.load_model(d2, head_bits=4)
    assert config["quantization"]["bits"] == 8
    assert isinstance(reloaded.lm_head, nn.QuantizedLinear)
    assert reloaded.lm_head.bits == 8


def test_quantize_model_requires_explicit_littlebit():
    with pytest.raises(ValueError, match="mode='littlebit'"):
        lb.quantize_model(_tiny_llama())
    # Rejected even when the LittleBit mode is explicit.
    with pytest.raises(ValueError, match="quant_predicate"):
        lb.quantize_model(
            _tiny_llama(),
            mode="littlebit",
            quant_predicate=lambda path, module: False,
        )
    # An explicit LittleBit selector without a mode still works.
    model, info = lb.quantize_model(_tiny_llama(), split_dim=8)
    assert info["converted_layers"] == 14


def test_eff_bit_total_includes_residual():
    model = _tiny_llama()
    _, config = lb.quantize_model(
        model, mode="littlebit", split_dim=16, residual=True, dtype=mx.float32
    )
    assert config["eff_bit_total"] == pytest.approx(2 * config["eff_bit"])

    out = Path(tempfile.mkdtemp()) / "lb"
    lb.save_model(out, model)
    saved = json.loads((out / "littlebit_config.json").read_text())
    assert saved["eff_bit_total"] == pytest.approx(2 * saved["eff_bit"])


def test_folded_fused_partial_bias_is_kept():
    from mlx_littlebit.binary import pack_binary
    from mlx_littlebit.loading import prepare_littlebit_model

    in_dims, split, sub_out = 16, 4, 4
    weights = {}
    for sp in ("q_proj", "k_proj", "v_proj"):
        U = mx.ones((sub_out, split))
        V = mx.ones((split, in_dims))
        weights[f"{sp}.U_packed"] = pack_binary(U)
        weights[f"{sp}.V_packed"] = pack_binary(V)
        weights[f"{sp}.U_shape"] = mx.array([sub_out, split])
        weights[f"{sp}.V_shape"] = mx.array([split, in_dims])
        for name in ("u1", "u2", "v1", "v2"):
            weights[f"{sp}.{name}"] = mx.ones(
                (sub_out if name == "u1" else split if name != "v2" else in_dims,)
            )
    q_bias = mx.arange(sub_out, dtype=mx.float32) + 1
    weights["q_proj.bias"] = q_bias

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = nn.Linear(in_dims, 3 * sub_out, bias=True)

    model = M()
    model, weights, converted = prepare_littlebit_model(model, weights, fold=True)
    assert converted and converted[0]["mode"] == "folded_fused"
    model.load_weights(list(weights.items()), strict=True)
    bias = mx.array(model.qkv_proj.bias)
    assert bias.shape == (3 * sub_out,)
    assert bias[:sub_out].tolist() == q_bias.tolist()
    assert bias[sub_out:].tolist() == [0.0] * (2 * sub_out)


def test_save_pipeline_preserves_quantization_config(tmp_path: Path):
    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    d1 = tmp_path / "a"
    lb.save_model(d1, model)
    with_head, _ = lb.load_model(d1, head_bits=8)

    src = tmp_path / "src"
    src.mkdir()
    (src / "generation_config.json").write_text("{}")

    class DummyTokenizer:
        def save_pretrained(self, path):
            Path(path, "tokenizer.json").write_text("{}")

    out = tmp_path / "out"
    lb.save(
        out, src, with_head, DummyTokenizer(),
        dataclasses.asdict(with_head.args),
    )
    config = json.loads((out / "config.json").read_text())
    assert config["quantization"]["bits"] == 8
    reloaded, _ = lb.load_model(out)
    assert isinstance(reloaded.lm_head, nn.QuantizedLinear)


def test_convert_to_dense_expands_quantized_head(tmp_path: Path):
    from mlx_littlebit.convert import convert_to_dense

    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    d1 = tmp_path / "a"
    lb.save_model(d1, model)
    with_head, _ = lb.load_model(d1, head_bits=8)
    d2 = tmp_path / "b"
    lb.save_model(d2, with_head)

    dense = tmp_path / "dense"
    convert_to_dense(d2, dense, dtype=mx.float32, tie_embeddings=False)
    config = json.loads((dense / "config.json").read_text())
    assert "quantization" not in config
    weights = mx.load(str(dense / "model.safetensors"))
    assert not any(k.endswith((".scales", ".biases")) for k in weights)

    import mlx_lm.utils as utils

    loaded, _ = utils.load_model(dense)
    assert loaded(mx.array([[1, 2, 3]])).shape == (1, 3, 128)


def test_convert_to_dense_streams_shards(tmp_path: Path):
    from mlx_littlebit.convert import convert_to_dense

    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    src = tmp_path / "lb"
    lb.save_model(src, model)

    out = tmp_path / "sharded"
    convert_to_dense(src, out, dtype=mx.float32, max_shard_bytes=1024)
    shards = sorted(out.glob("model-*-of-*.safetensors"))
    assert len(shards) > 1
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"].values()) == {p.name for p in shards}
    assert not (out / "model.safetensors").exists()

    import mlx_lm.utils as utils

    loaded, _ = utils.load_model(out)
    assert loaded(mx.array([[1, 2, 3]])).shape == (1, 3, 128)


def test_tiled_kernel_validates_block_size():
    from mlx_littlebit.kernels import binary_matmul_tiled

    x = mx.zeros((2, 64))
    w = mx.zeros((1, 8, 2), dtype=mx.uint32)
    # BK must divide 32 (word shifts) and be a multiple of 8 (unroll/vector).
    for bk in (0, -8, 24, 48, 64, 96):
        with pytest.raises(ValueError, match="divide 32"):
            binary_matmul_tiled(x, w, 64, bk=bk)


def test_lora_fuse_uses_folded_dtype():
    base = lb.LittleBitLinear(16, 20, 6, bias=True)
    base.W_in = mx.ones((6, 16), dtype=mx.bfloat16)
    base.W_out = mx.ones((20, 6), dtype=mx.bfloat16)
    base.bias = mx.zeros((20,), dtype=mx.bfloat16)
    fused = base.to_lora(r=4).fuse()
    assert fused.weight.dtype == mx.bfloat16


def test_lora_fuse_works_on_folded_layer():
    mx.random.seed(0)
    base = lb.LittleBitLinear(16, 20, 6, bias=True)
    base.W_in = mx.random.normal((6, 16))
    base.W_out = mx.random.normal((20, 6))
    base.bias = mx.zeros((20,))
    lora = base.to_lora(r=4, scale=2.0)
    lora.lora_b = mx.ones((4, 20))
    fused = lora.fuse()  # used to raise AttributeError (no `dtype` on base)
    x = mx.random.normal((2, 16))
    assert _rel_error(fused(x), lora(x)) < 1e-4


def test_binarize_ste_value_and_gradient():
    x = mx.array([-2.0, -0.0, 0.0, 0.5, 3.0])
    q = lb.binarize_ste(x)
    assert q.tolist() == [-1.0, 1.0, 1.0, 1.0, 1.0]
    # Straight-through: d(sum(q))/dx == 1 everywhere, including at 0.
    grad = mx.grad(lambda v: mx.sum(lb.binarize_ste(v)))(x)
    assert grad.tolist() == [1.0] * 5


def test_split_dim_for_bitrate():
    # 4096x4096 at 0.55 bpw -> 1126, rounded down to a multiple of 32.
    assert lb.split_dim_for_bitrate(4096, 4096, eff_bit=0.55) == 1120
    assert (
        lb.split_dim_for_bitrate(
            16, 16, eff_bit=0.55, min_split_dim=4, multiple_of=1
        )
        == 4
    )
    assert lb.split_dim_for_bitrate(16, 16) <= 16


def test_init_recovers_low_rank_weight():
    rng = mx.random.key(7)
    A = mx.random.normal((40, 6), key=rng)
    B = mx.random.normal((6, 30), key=mx.random.key(8))
    W = A @ B + 0.01 * mx.random.normal((40, 30), key=mx.random.key(9))

    factors = lb.init_factors(W, split_dim=6, residual=False, dtype=mx.float32)
    layer = lb.LittleBitTrainableLinear(30, 40, 6, dtype=mx.float32)
    for k, v in factors.items():
        layer[k] = v

    # QAT disabled: the SVD pair should reproduce W closely.
    layer.quantize_on_forward = False
    assert _rel_error(layer.dequantized_weight(), W) < 0.01

    # QAT enabled: 1-bit factors at 6/30 latent width are coarse but the
    # fitted scales must at least beat a zero approximation.
    layer.quantize_on_forward = True
    assert _rel_error(layer.dequantized_weight(), W) < 0.9


def test_quantize_model_replaces_linear_leaves():
    model = _tiny_llama()
    model, info = lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    assert info["converted_layers"] == 14  # 2 layers * 7 projections
    assert isinstance(model.lm_head, nn.Linear)  # head stays dense
    types = [type(m).__name__ for _, m in model.named_modules()]
    assert types.count("LittleBitTrainableLinear") == 14
    out = model(mx.array([[1, 2, 3]]))
    assert out.shape == (1, 3, TINY_LLAMA["vocab_size"])
    assert mx.all(mx.isfinite(out))


def test_quantize_mode_argument_dispatches():
    assert lb.is_littlebit_mode("littlebit")
    assert lb.is_littlebit_mode("Little-Bit")
    assert lb.is_littlebit_mode("lb")
    assert not lb.is_littlebit_mode("affine")

    model = _tiny_llama()
    model, config = lb.quantize_model(model, mode="littlebit")
    assert config["mode"] == "littlebit"
    assert config["converted_layers"] == 14

    # eff_bit/residual can come from the config dict, like mlx-lm's API.
    model2 = _tiny_llama()
    model2, config2 = lb.quantize_model(
        model2, {"eff_bit": 0.5, "residual": True}, None, None,
        mode="little-bit",
    )
    assert config2["residual"] is True
    assert config2["converted_layers"] == 14

    # Any other mode keeps mlx-lm's own quantizer in charge.
    model3 = _tiny_llama()
    quantized, qconfig = lb.quantize_model(
        model3, {"hidden_size": 64}, 64, 4, mode="affine"
    )
    assert isinstance(
        quantized.model.layers[0].self_attn.q_proj, nn.QuantizedLinear
    )
    assert qconfig["quantization"]["bits"] == 4


def test_qat_freezes_everything_but_littlebit():
    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    lb.prepare_qat(model)
    trainable = dict(tree_flatten(model.trainable_parameters()))
    assert trainable
    assert all(
        k.rsplit(".", 1)[-1]
        in {"U", "V", "u1", "u2", "v1", "v2", "U_R", "V_R",
            "u1_R", "u2_R", "v1_R", "v2_R"}
        for k in trainable
    )
    assert "model.embed_tokens.weight" not in trainable
    assert "lm_head.weight" not in trainable


def test_qat_step_reduces_loss():
    mx.random.seed(0)
    target = nn.Linear(24, 32)
    layer = lb.LittleBitTrainableLinear.from_linear(
        target, split_dim=8, dtype=mx.float32
    )
    x = mx.random.normal((4, 24))
    y = target(x)
    mx.eval(y)

    def loss(model, x, y):
        return mx.mean((model(x) - y) ** 2)

    before = loss(layer, x, y).item()
    value_and_grad = nn.value_and_grad(layer, loss)
    optimizer = __import__("mlx.optimizers", fromlist=["SGD"]).SGD(1e-1)
    for _ in range(15):
        _, grads = value_and_grad(layer, x, y)
        optimizer.update(layer, grads)
        mx.eval(layer.parameters(), optimizer.state)
    after = loss(layer, x, y).item()
    assert after < before * 0.9


def test_packed_roundtrip_matches_trainable():
    mx.random.seed(0)
    layer = lb.LittleBitTrainableLinear.from_linear(
        nn.Linear(40, 56), split_dim=12, residual=True, dtype=mx.float32
    )
    x = mx.random.normal((3, 40))
    W = layer.dequantized_weight()

    packed = layer.to_packed(dtype=mx.float32)
    assert isinstance(packed, lb.LittleBitPackedLinear)
    assert packed.residual
    assert packed.V_packed.dtype == mx.uint32
    assert _rel_error(packed.dequantized_weight(), W) < 1e-4

    back = packed.to_trainable()
    assert _rel_error(back.dequantized_weight(), W) < 1e-4
    if HAS_METAL:
        assert _rel_error(packed(x), layer(x)) < 1e-4


def test_lora_adapter_and_stock_mlx_lm_hook():
    mx.random.seed(0)
    layer = lb.LittleBitTrainableLinear.from_linear(
        nn.Linear(24, 32), split_dim=8, dtype=mx.float32
    )
    base = layer(mx.ones((1, 24)))
    lora = layer.to_lora(r=4, scale=20.0)
    assert isinstance(lora, lb.LoRALittleBitLinear)
    assert lora.lora_a.shape == (24, 4)
    assert lora.lora_b.shape == (4, 32)
    # lora_b is zero, so the adapter starts as an exact no-op.
    assert _rel_error(lora(mx.ones((1, 24))), base) < 1e-6

    # The stock mlx-lm hook (hasattr(layer, "to_lora")) must find it.
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    model.freeze()
    linear_to_lora_layers(
        model, 1, {"rank": 4, "scale": 20.0, "dropout": 0.0}
    )
    trainable = dict(tree_flatten(model.trainable_parameters()))
    assert trainable
    assert all(k.endswith(("lora_a", "lora_b")) for k in trainable)


def test_apply_lora_num_layers_uses_absolute_paths():
    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    keys = lb.apply_lora(model, r=4, num_layers=1)
    assert keys
    assert all(k.startswith("model.layers.1.") for k in keys)
    assert not any(k.startswith("model.layers.0.") for k in keys)


def test_apply_lora_zero_layers_adapts_nothing():
    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    # blocks[-0:] would be every block; an explicit 0 must mean none.
    assert lb.apply_lora(model, r=4, num_layers=0) == []
    assert not any(
        isinstance(m, lb.LoRALittleBitLinear) for _, m in model.named_modules()
    )


def test_apply_lora_finds_nested_layers():
    class Wrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner

        def __call__(self, x):
            return self.model(x)

    inner = _tiny_llama()
    lb.quantize_model(inner, split_dim=16, dtype=mx.float32)
    wrapper = Wrapper(inner)
    assert not hasattr(wrapper, "layers")
    keys = lb.apply_lora(wrapper, r=4, num_layers=1)
    assert keys
    assert all(k.startswith("model.model.layers.1.") for k in keys)
    assert not any(k.startswith("model.model.layers.0.") for k in keys)


def test_fused_layers_export_split_checkpoint_names():
    from mlx_littlebit.layer import FusedLittleBitPackedLinear

    subs = [
        lb.LittleBitTrainableLinear.from_linear(
            nn.Linear(16, 8), split_dim=4, dtype=mx.float32
        ).to_packed()
        for _ in range(3)
    ]

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = FusedLittleBitPackedLinear(subs)

    weights, converted = lb.littlebit_state(M())
    assert "q_proj.U_packed" in weights
    assert "k_proj.U_packed" in weights
    assert "v_proj.U_packed" in weights
    assert not any(k.startswith("qkv_proj.layers.") for k in weights)
    assert [c["path"] for c in converted] == ["q_proj", "k_proj", "v_proj"]


def test_lora_fuse_merges_dense_weight():
    layer = lb.LittleBitTrainableLinear.from_linear(
        nn.Linear(16, 20, bias=True), split_dim=6, dtype=mx.float32
    )
    lora = layer.to_lora(r=4, scale=2.0)
    lora.lora_b = mx.ones((4, 20))
    fused = lora.fuse()
    assert isinstance(fused, nn.Linear)
    x = mx.random.normal((2, 16))
    assert _rel_error(fused(x), lora(x)) < 1e-4


def test_littlebit_state_checkpoint_layout(tmp_path: Path):
    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    weights, converted = lb.littlebit_state(model)
    assert len(converted) == 14
    prefix = "model.layers.0.self_attn.q_proj"
    assert f"{prefix}.U_packed" in weights
    assert f"{prefix}.V_packed" in weights
    assert f"{prefix}.U_shape" in weights
    assert weights[f"{prefix}.U_shape"].tolist() == [64, 16]
    assert f"{prefix}.weight" not in weights

    dst = tmp_path / "out"
    lb.save_model(dst, model)
    assert (dst / "littlebit_config.json").exists()
    assert lb.is_littlebit_checkpoint(dst)


def test_save_load_roundtrip_preserves_logits(tmp_path: Path):
    mx.random.seed(0)
    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    model.eval()
    tokens = mx.array([[1, 2, 3, 4, 5]])
    ref = model(tokens)
    mx.eval(ref)

    dst = tmp_path / "lb"
    lb.save_model(dst, model)
    loaded, config = lb.load_model(dst)
    assert config["littlebit"]["mode"] == "packed"
    assert config["littlebit"]["converted_layers"] == 14
    out = loaded(tokens)
    assert mx.allclose(out, ref, atol=2e-2)


def test_smooth_sign_value_and_gradient():
    from mlx_littlebit.training import SMOOTH_SIGN_ALPHA, smooth_sign

    x = mx.array([-2.0, -0.3, 0.0, 0.7, 3.0])
    g = mx.array([1.0, -2.0, 0.5, 3.0, -1.0])
    value = smooth_sign(x)
    expected_value = mx.where(x < 0, -1.0, 1.0)
    assert mx.array_equal(value, expected_value)

    grad = mx.grad(lambda z: (smooth_sign(z) * g).sum())(x)
    t = mx.tanh(SMOOTH_SIGN_ALPHA * x)
    expected_grad = g * SMOOTH_SIGN_ALPHA * (1 - t * t)
    assert mx.allclose(grad, expected_grad, atol=1e-6)


def test_itq_rotation_is_orthogonal_and_deterministic():
    from mlx_littlebit.training import itq_rotation

    x = mx.random.normal((32, 8), key=mx.random.key(0))
    r = itq_rotation(x, n_iter=3, seed=1)
    eye = mx.eye(8)
    assert mx.allclose(r.T @ r, eye, atol=1e-4)
    again = itq_rotation(x, n_iter=3, seed=1)
    assert mx.allclose(r, again, atol=0)


def test_quantize_model_use_itq_roundtrip(tmp_path: Path):
    model = _tiny_llama()
    lb.quantize_model(
        model,
        split_dim=16,
        dtype=mx.float32,
        use_itq=True,
        itq_n_iter=2,
        quant_func="SmoothSign",
    )
    dst = tmp_path / "lb-itq"
    lb.save_model(dst, model)
    config = json.loads((dst / "littlebit_config.json").read_text())
    assert config["use_itq"] is True
    assert config["itq_n_iter"] == 2
    assert config["train_quant_func"] == "SmoothSign"


def test_unpack_loaded_checkpoint_for_qat(tmp_path: Path):
    model = _tiny_llama()
    lb.quantize_model(model, split_dim=16, dtype=mx.float32)
    dst = tmp_path / "lb"
    lb.save_model(dst, model)

    loaded, _ = lb.load_model(dst)
    assert any(
        isinstance(m, lb.LittleBitPackedLinear) for _, m in loaded.named_modules()
    )
    lb.dequantize_model(loaded)
    assert not any(
        isinstance(m, lb.LittleBitPackedLinear) for _, m in loaded.named_modules()
    )
    prepared = lb.prepare_qat(loaded)
    assert len(prepared) == 14
    assert lb.trainable_parameter_count(loaded) > 0

    tokens = mx.array([[1, 2, 3]])
    value, grads = nn.value_and_grad(
        loaded, lambda m: mx.mean(m(tokens) ** 2)
    )(loaded)
    assert mx.isfinite(value)
    assert grads
