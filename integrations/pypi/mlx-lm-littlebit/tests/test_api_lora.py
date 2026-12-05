"""Building-block API, saving through mlx-lm, and LoRA with mlx-lm's own tuner."""

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

import mlx_lm.utils
from mlx_lm.models import llama
from mlx_lm.tuner.utils import linear_to_lora_layers

import mlx_lm_littlebit
from mlx_lm_littlebit import train as qat
from mlx_lm_littlebit.layers import ConcatLinear, LittleBitLinear, pack_signs
from mlx_lm_littlebit.lora import LoRALittleBitLinear

mlx_lm_littlebit.install()

# Checkpoints written by the original PyTorch LittleBit code, in the littlebit-mlx repo.
FIXTURES = Path(__file__).resolve().parents[4] / "tests" / "fixtures" / "models"
METAL = mx.metal.is_available()


def rel_err(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / mx.abs(b).max()).item()


def llama_config():
    return {
        "model_type": "llama", "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 96, "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0, "tie_word_embeddings": False, "max_position_embeddings": 64,
    }


def ce_loss(model, tokens):
    return nn.losses.cross_entropy(model(tokens)[:, :-1], tokens[:, 1:]).mean()


def littlebit_checkpoint(root: Path):
    """A tiny Llama quantized with the API and saved with mlx_lm's save_model."""
    mx.random.seed(0)
    config = llama_config()
    model = llama.Model(llama.ModelArgs.from_dict(config))
    params = mlx_lm_littlebit.quantize_model(
        model, eff_bit=0.55, residual=True, use_itq=True, itq_n_iter=5, seed=0
    )
    mlx_lm.utils.save_model(root, model)
    config.update(params)
    (root / "config.json").write_text(json.dumps(config))
    return model


def random_layer(G=2, out_f=96, s=40, in_f=200):
    return LittleBitLinear(
        pack_signs(mx.random.normal((G, s, in_f))),
        pack_signs(mx.random.normal((G, out_f, s))),
        mx.random.uniform(0.5, 1.5, (G, in_f)),
        mx.random.uniform(0.5, 1.5, (G, s)),
        mx.random.uniform(0.5, 1.5, (G, out_f)),
        in_f, out_f, bias=mx.random.normal((out_f,)), dtype=mx.float32,
    )


@unittest.skipUnless(METAL, "LittleBit kernels need Metal")
class TestPackedLayer(unittest.TestCase):
    def test_dense_weight_and_input_gradient(self):
        mx.random.seed(1)
        layer = random_layer()
        W = layer.dense_weight()
        for M in (1, 40):  # decode kernel, prefill kernel
            x = mx.random.normal((M, 200))
            g = mx.random.normal((M, 96))
            self.assertLess(rel_err(layer(x), x @ W.T + layer.bias), 1e-5)
            layer.train()  # the input gradient of the kernels is there in training mode
            grad = mx.grad(lambda v: (layer(v) * g).sum())(x)
            self.assertLess(rel_err(grad, g @ W), 1e-5)
            self.assertLess(rel_err(layer(x), x @ W.T + layer.bias), 1e-5)
            layer.eval()


class TestQuantizeAPI(unittest.TestCase):
    def test_quantize_model_matches_cli_path(self):
        config = llama_config()
        a = llama.Model(llama.ModelArgs.from_dict(config))
        b = llama.Model(llama.ModelArgs.from_dict(config))
        b.update(a.parameters())
        params = mlx_lm_littlebit.quantize_model(a, eff_bit=0.55, residual=True, use_itq=True, itq_n_iter=5, seed=3)
        args = qat.argparse.Namespace(
            seed=3, eff_bit=0.55, residual=True, split_dim=1024, min_split_dim=8,
            use_itq=True, itq_n_iter=5, quant_func="SmoothSign", kv_factor=1.0,
        )
        qat.convert_to_trainable(b, config, args, verbose=False)
        self.assertEqual(params, qat.quant_params(args))
        for (ka, va), (kb, vb) in zip(tree_flatten(a.parameters()), tree_flatten(b.parameters())):
            self.assertEqual(ka, kb)
            self.assertTrue(mx.array_equal(va, vb), ka)
        # The bit budget counts the residual pair and the scales.
        s = qat.split_dim(4096, 4096, 0.55, True)
        self.assertEqual(s, 544)
        self.assertLessEqual(qat.eff_bits(4096, 4096, s, True), 0.55)

    def test_thin_and_randomized_svd(self):
        mx.random.seed(4)
        for shape in ((300, 80), (80, 300), (90, 90)):
            X = mx.random.normal(shape)
            U, S, Vt = qat._svd(X)
            k = min(shape)
            self.assertEqual((U.shape, S.shape, Vt.shape), ((shape[0], k), (k,), (k, shape[1])))
            self.assertLess(rel_err(S, mx.linalg.svd(X, stream=mx.cpu)[1][:k]), 1e-4)
            self.assertLess(rel_err((U * S) @ Vt, X), 1e-4)
        # A decaying spectrum, as in trained weights: the top singular values are recovered.
        A, _ = mx.linalg.qr(mx.random.normal((400, 120)), stream=mx.cpu)
        B, _ = mx.linalg.qr(mx.random.normal((200, 120)), stream=mx.cpu)
        W = (A * (1.0 / mx.arange(1, 121))) @ B.T
        U, S, Vt = qat.randomized_svd(W, 16, key=mx.random.key(0))
        self.assertEqual((U.shape, S.shape, Vt.shape), ((400, 16), (16,), (16, 200)))
        self.assertLess(rel_err(S, 1.0 / mx.arange(1, 17)), 1e-3)

    def test_randomized_init_and_bf16_training(self):
        config = llama_config()
        mx.random.seed(5)
        a = llama.Model(llama.ModelArgs.from_dict(config))
        b = llama.Model(llama.ModelArgs.from_dict(config))
        b.update(a.parameters())
        W = a.model.layers[0].mlp.gate_proj.weight.astype(mx.float32)
        mlx_lm_littlebit.quantize_model(a, eff_bit=1.0, residual=True, use_itq=True, itq_n_iter=5)
        mlx_lm_littlebit.quantize_model(b, eff_bit=1.0, residual=True, use_itq=True, itq_n_iter=5, svd="randomized")
        err = lambda m: rel_err(m.model.layers[0].mlp.gate_proj.dense_weight(), W)
        self.assertLess(err(b), 1.1 * err(a))  # about as close to W as the full SVD
        mlx_lm_littlebit.prepare_qat(b, only_littlebit=True, dtype=mx.bfloat16)
        params = tree_flatten(b.trainable_parameters())
        self.assertTrue(params and all(v.dtype == mx.bfloat16 for _, v in params))
        tokens = mx.random.randint(0, 96, (2, 12))
        loss, grads = nn.value_and_grad(b, ce_loss)(b, tokens)
        self.assertTrue(all(mx.isfinite(g).all().item() for _, g in tree_flatten(grads)))

    def test_folded_training_forward(self):
        """The two-matmul forward equals the per-branch reference, values and gradients."""
        mx.random.seed(6)
        for residual in (False, True):
            W = mx.random.normal((96, 200)) * 0.05
            layer = qat.TrainableLittleBitLinear.from_weight(
                W, mx.random.normal((96,)), eff_bit=1.0, residual=residual, use_itq=True, itq_n_iter=5
            )
            x, g = mx.random.normal((7, 200)), mx.random.normal((7, 96))

            def ref(m, x):
                y = m._branch(x, "") + m.bias
                return y + m._branch(x, "_R") if m.residual else y

            self.assertLess(rel_err(layer(x), ref(layer, x)), 1e-5)
            self.assertLess(rel_err(layer(x), x @ layer.dense_weight().T + layer.bias), 1e-5)
            ga = tree_flatten(nn.value_and_grad(layer, lambda m, x: (m(x) * g).sum())(layer, x)[1])
            gb = tree_flatten(nn.value_and_grad(layer, lambda m, x: (ref(m, x) * g).sum())(layer, x)[1])
            for (k, a), (_, b) in zip(ga, gb):
                self.assertLess(rel_err(a, b), 1e-5, k)

    def test_mixed_precision_compute_dtype(self):
        config = llama_config()
        model = llama.Model(llama.ModelArgs.from_dict(config))
        model.set_dtype(mx.bfloat16)
        mlx_lm_littlebit.quantize_model(model, eff_bit=1.0, residual=True, itq_n_iter=5)
        mlx_lm_littlebit.prepare_qat(model)  # float32 parameters, norms included
        layers = [m for _, m in model.named_modules() if isinstance(m, qat.TrainableLittleBitLinear)]
        self.assertTrue(all(m.compute_dtype == mx.bfloat16 for m in layers))
        self.assertEqual(model.model.norm.weight.dtype, mx.float32)
        q = model.model.layers[0].self_attn.q_proj
        self.assertEqual(q(mx.ones((1, 64), mx.float32)).dtype, mx.bfloat16)

    def test_prepare_qat(self):
        model = llama.Model(llama.ModelArgs.from_dict(llama_config()))
        mlx_lm_littlebit.quantize_model(model, eff_bit=1.0, residual=True, itq_n_iter=5)
        mlx_lm_littlebit.prepare_qat(model)
        names = [k for k, _ in tree_flatten(model.trainable_parameters())]
        self.assertFalse(any("embed_tokens" in k or "lm_head" in k for k in names))
        self.assertTrue(any("norm" in k for k in names))
        mlx_lm_littlebit.prepare_qat(model, only_littlebit=True)
        names = [k for k, _ in tree_flatten(model.trainable_parameters())]
        self.assertFalse(any("norm" in k for k in names))
        self.assertTrue(all(v.dtype == mx.float32 for _, v in tree_flatten(model.trainable_parameters())))


@unittest.skipUnless(METAL, "LittleBit kernels need Metal")
class TestSaveAndLoRA(unittest.TestCase):
    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            trained = littlebit_checkpoint(Path(tmp) / "a")
            tokens = mx.random.randint(0, 96, (1, 12))
            model, _ = mlx_lm.utils.load_model(Path(tmp) / "a")
            self.assertLess(rel_err(model(tokens), trained(tokens)), 1e-2)
            # Save the loaded (packed) model again: same tensors, same outputs.
            mlx_lm.utils.save_model(Path(tmp) / "b", model)
            (Path(tmp) / "b" / "config.json").write_text((Path(tmp) / "a" / "config.json").read_text())
            again, _ = mlx_lm.utils.load_model(Path(tmp) / "b")
            self.assertLess(rel_err(again(tokens), model(tokens)), 1e-3)

    def test_unpack_and_continue_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            littlebit_checkpoint(Path(tmp) / "a")
            tokens = mx.random.randint(0, 96, (1, 12))
            model, _ = mlx_lm.utils.load_model(Path(tmp) / "a", model_config={})
            ref = model(tokens)
            mlx_lm_littlebit.unpack_model(model)
            self.assertFalse(any(isinstance(m, LittleBitLinear) for _, m in model.named_modules()))
            self.assertLess(rel_err(model(tokens), ref), 1e-2)
            mlx_lm_littlebit.prepare_qat(model)
            loss, grads = nn.value_and_grad(model, ce_loss)(model, tokens)
            g = dict(tree_flatten(grads))
            self.assertGreater(mx.abs(g["model.layers.0.self_attn.q_proj.U"]).sum().item(), 0)

    def test_lora_with_mlx_lm_tuner_and_fuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            littlebit_checkpoint(Path(tmp) / "a")
            tokens = mx.random.randint(0, 96, (2, 12))
            model, config = mlx_lm.utils.load_model(Path(tmp) / "a")
            model.freeze()
            linear_to_lora_layers(model, 2, {"rank": 4, "scale": 10.0, "dropout": 0.0})
            model.train()  # as mlx_lm.lora does
            loras = [m for _, m in model.named_modules() if isinstance(m, LoRALittleBitLinear)]
            self.assertEqual(len(loras), 14)
            names = [k for k, _ in tree_flatten(model.trainable_parameters())]
            self.assertTrue(names and all(k.endswith(("lora_a", "lora_b")) for k in names))

            opt = optim.Adam(learning_rate=1e-2)
            step = nn.value_and_grad(model, ce_loss)
            first, grads = step(model, tokens)
            # The gradient reaches the first block through packed layers
            # (lora_a has none yet: lora_b starts at zero).
            g = dict(tree_flatten(grads))
            self.assertGreater(mx.abs(g["model.layers.0.self_attn.q_proj.lora_b"]).sum().item(), 0)
            for _ in range(10):
                loss, grads = step(model, tokens)
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state)
            self.assertLess(ce_loss(model, tokens).item(), first.item())
            model.eval()
            ref = model(tokens)

            # fuse() keeps the factors packed; the adapter is saved next to them.
            fused = [(n, m.fuse()) for n, m in model.named_modules() if hasattr(m, "fuse")]
            model.update_modules(tree_unflatten(fused))
            self.assertLess(rel_err(model(tokens), ref), 1e-4)
            mlx_lm.utils.save_model(Path(tmp) / "f", model)
            (Path(tmp) / "f" / "config.json").write_text(json.dumps(config))
            keys = mx.load(str(Path(tmp) / "f" / "model.safetensors"))
            self.assertIn("model.layers.0.self_attn.q_proj.V_packed", keys)
            self.assertIn("model.layers.0.self_attn.q_proj.lora_a", keys)
            loaded, _ = mlx_lm.utils.load_model(Path(tmp) / "f")
            self.assertLess(rel_err(loaded(tokens), ref), 1e-2)

            # fuse(dequantize=True) gives dense layers with the same outputs.
            dense = loras[0].fuse(dequantize=True)
            self.assertIsInstance(dense, nn.Linear)
            x = mx.random.normal((3, 64))
            self.assertLess(rel_err(dense(x), loras[0](x)), 1e-4)


@unittest.skipUnless(METAL and FIXTURES.exists(), "needs Metal and the littlebit-mlx fixtures")
class TestOriginalCheckpoints(unittest.TestCase):
    def test_saved_checkpoint_matches_original_layout(self):
        """Load a PyTorch LittleBit checkpoint and save it: same names, shapes, signs and scales."""
        for name in ("llama", "phi3"):
            src = FIXTURES / name
            orig = mx.load(str(src / "model.safetensors"))
            model, _ = mlx_lm.utils.load_model(src)
            if name == "phi3":
                self.assertTrue(any(isinstance(m, ConcatLinear) for _, m in model.named_modules()))
            with tempfile.TemporaryDirectory() as tmp:
                mlx_lm.utils.save_model(tmp, model)
                saved = mx.load(str(Path(tmp) / "model.safetensors"))
            self.assertEqual(set(saved), set(orig), name)
            for k, v in orig.items():
                self.assertEqual(saved[k].shape, v.shape, k)
                if k.endswith(("_packed", "_shape", "u1", "u1_R", "v2", "v2_R", "_split_dim_final")):
                    self.assertTrue(mx.array_equal(saved[k], v), k)
            for prefix in {k.rsplit(".", 1)[0] for k in orig if k.endswith(".V_packed")}:
                for sfx in ("", "_R"):
                    if f"{prefix}.v1{sfx}" in orig:
                        a = saved[f"{prefix}.v1{sfx}"] * saved[f"{prefix}.u2{sfx}"]
                        b = orig[f"{prefix}.v1{sfx}"].astype(mx.float32) * orig[f"{prefix}.u2{sfx}"]
                        self.assertLess(rel_err(a, b), 1e-2, prefix)


if __name__ == "__main__":
    unittest.main()
