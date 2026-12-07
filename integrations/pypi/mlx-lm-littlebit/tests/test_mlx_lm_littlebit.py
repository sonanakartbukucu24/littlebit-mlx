import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

import mlx_lm.utils
from mlx_lm.models import llama

import mlx_lm_littlebit
from mlx_lm_littlebit import train as qat
from mlx_lm_littlebit.kernels import binary_gemm, binary_gemv, binary_gemv_sum
from mlx_lm_littlebit.layers import LittleBitLinear, pack_signs, unpack_signs

mlx_lm_littlebit.install()


def load_model(path, **kwargs):
    # Through mlx-lm's own entry point, as mlx_lm.load uses it.
    return mlx_lm.utils.load_model(path, **kwargs)


def rel_err(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / mx.abs(b).max()).item()


def signs(x):
    return mx.where(x < 0, -1.0, 1.0)


def llama_config():
    return {
        "model_type": "llama",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 96,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "max_position_embeddings": 64,
    }


def qat_args(**kw):
    args = dict(
        seed=0, eff_bit=0.55, residual=True, split_dim=1024, min_split_dim=8,
        use_itq=True, itq_n_iter=5, quant_func="SmoothSign", kv_factor=1.0,
    )
    args.update(kw)
    return argparse.Namespace(**args)


@unittest.skipUnless(mx.metal.is_available(), "LittleBit kernels need Metal")
class TestLittleBitKernels(unittest.TestCase):
    def test_pack(self):
        x = mx.random.normal((5, 77))
        self.assertEqual(rel_err(unpack_signs(pack_signs(x), 77), signs(x)), 0.0)

    def test_gemv(self):
        for G, M, N, K in [(1, 1, 64, 32), (2, 8, 33, 200), (2, 3, 300, 13)]:
            x = mx.random.normal((G, M, K))
            s = mx.random.normal((G, N, K))
            ref = x @ signs(s).swapaxes(1, 2)
            self.assertLess(rel_err(binary_gemv(x, pack_signs(s), K), ref), 1e-5)

    def test_gemv_sum(self):
        for G, M, N, K in [(1, 1, 64, 32), (2, 1, 1024, 208), (3, 5, 77, 200)]:
            x = mx.random.normal((G, M, K))
            s = mx.random.normal((G, N, K))
            sc = mx.random.uniform(0.5, 1.5, (G, N))
            ref = ((x @ signs(s).swapaxes(1, 2)) * sc[:, None]).sum(0)
            out = binary_gemv_sum(x, pack_signs(s), K, sc)
            self.assertLess(rel_err(out, ref), 1e-5)

    def test_gemm(self):
        for G, M, N, K in [(2, 100, 77, 200), (1, 70, 130, 33), (2, 513, 300, 1000)]:
            x = mx.random.normal((M, K))
            s = mx.random.normal((G, N, K))
            xs = mx.random.uniform(0.5, 1.5, (G, K))
            ws = mx.random.uniform(0.5, 1.5, (G, N))
            ref = ((x[None] * xs[:, None]) @ signs(s).swapaxes(1, 2)) * ws[:, None]
            out = binary_gemm(x, pack_signs(s), K, in_scale=xs, out_scale=ws)
            self.assertLess(rel_err(out, ref), 1e-5)
            out = binary_gemm(x, pack_signs(s), K, in_scale=xs, out_scale=ws, sum_branches=True)
            self.assertLess(rel_err(out, ref.sum(0)), 1e-5)


class TestLittleBitTraining(unittest.TestCase):
    def test_split_dim(self):
        # Values from LittleBitLinear._estimate_split_dim / _finalize_split_dim.
        self.assertEqual(qat.split_dim(200, 136, 1.0, True), 16)
        self.assertEqual(qat.split_dim(512, 384, 0.55, False), 96)
        self.assertEqual(qat.split_dim(1024, 768, 0.1, True), 8)
        self.assertEqual(qat.split_dim(4096, 12288, 0.55, True), 824)

    def test_smooth_sign_grad(self):
        x = mx.array([-0.02, 0.0, 0.005, 0.3])
        g = mx.grad(lambda v: qat.smooth_sign(v).sum())(x)
        ref = 100.0 * (1 - mx.tanh(100.0 * x) ** 2)
        self.assertLess(rel_err(g, ref), 1e-6)
        g = mx.grad(lambda v: qat.ste_binary(v).sum())(mx.array([-2.0, -0.5, 0.5, 2.0]))
        self.assertEqual(g.tolist(), [0.0, 1.0, 1.0, 0.0])

    def test_init_approximates_weight(self):
        mx.random.seed(0)
        W = mx.random.normal((96, 32)) @ mx.random.normal((32, 128)) / 32
        layer = qat.TrainableLittleBitLinear.from_weight(
            W, eff_bit=1.0, residual=True, use_itq=True, itq_n_iter=5, key=mx.random.key(0)
        )
        err = (mx.linalg.norm(W - layer.dense_weight()) / mx.linalg.norm(W)).item()
        self.assertLess(err, 1.0)


@unittest.skipUnless(mx.metal.is_available(), "LittleBit kernels need Metal")
class TestLittleBitModel(unittest.TestCase):
    def _trained_checkpoint(self, root: Path):
        """A tiny Llama with trainable LittleBit layers, one training step, saved."""
        mx.random.seed(0)
        config = llama_config()
        model = llama.Model(llama.ModelArgs.from_dict(config))
        qat.convert_to_trainable(model, config, qat_args(), verbose=False)
        tokens = mx.random.randint(0, config["vocab_size"], (1, 16))

        def loss_fn(m, t):
            return nn.losses.cross_entropy(m(t)[:, :-1], t[:, 1:]).mean()

        loss, grads = nn.value_and_grad(model, loss_fn)(model, tokens)
        self.assertTrue(mx.isfinite(loss).item())
        self.assertGreater(sum(mx.abs(g).sum().item() for _, g in tree_flatten(grads)), 0)
        root.mkdir()
        mx.save_safetensors(str(root / "model.safetensors"), qat.export_state(model, mx.float32))
        config.update(quant_mod="LittleBitLinear", eff_bit=0.55, residual=True)
        (root / "config.json").write_text(json.dumps(config))
        return model, tokens

    def test_load_trained_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            student, tokens = self._trained_checkpoint(Path(tmp) / "lb")
            ref = student(tokens)
            for mode in ("packed", "folded"):
                model, _ = load_model(Path(tmp) / "lb", model_config={"littlebit_mode": mode})
                layers = [
                    m for _, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
                    if isinstance(m, LittleBitLinear)
                ]
                self.assertEqual(len(layers), 14)
                self.assertLess(rel_err(model(tokens), ref), 1e-4)
                self.assertLess(rel_err(model(tokens[:, :1]), ref[:, :1]), 1e-4)

    def test_head_bits(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._trained_checkpoint(Path(tmp) / "lb")
            model, _ = load_model(Path(tmp) / "lb", model_config={"littlebit_head_bits": 8})
            self.assertIsInstance(model.lm_head, nn.QuantizedLinear)
            self.assertIsInstance(model.model.embed_tokens, nn.QuantizedEmbedding)


class TestPlugin(unittest.TestCase):
    def test_startup_hook_is_light(self):
        # The .pth hook runs in every Python process: it must not import mlx.
        import _mlx_lm_littlebit_startup

        code = "import _mlx_lm_littlebit_startup, sys; print(any(m.startswith('mlx') and not m.startswith('mlx_lm_littlebit') for m in sys.modules))"
        env = dict(os.environ, PYTHONPATH=os.path.dirname(_mlx_lm_littlebit_startup.__file__))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(out.stdout.strip(), "False", out.stderr)

    def test_startup_hook_patches_mlx_lm(self):
        import _mlx_lm_littlebit_startup

        code = "import _mlx_lm_littlebit_startup, mlx_lm.utils as u; print(hasattr(u.load_model, '_mlx_lm_littlebit_original'))"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            [os.path.dirname(_mlx_lm_littlebit_startup.__file__), os.path.dirname(os.path.dirname(mlx_lm_littlebit.__file__))]))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "True", out.stderr)
        env["MLX_LM_LITTLEBIT_DISABLE"] = "1"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False", out.stderr)

    @unittest.skipUnless(mx.metal.is_available(), "LittleBit kernels need Metal")
    def test_plain_checkpoint_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = llama_config()
            model = llama.Model(llama.ModelArgs.from_dict(config))
            mx.save_safetensors(str(Path(tmp) / "model.safetensors"), dict(tree_flatten(model.parameters())))
            (Path(tmp) / "config.json").write_text(json.dumps(config))
            self.assertFalse(mlx_lm_littlebit.is_littlebit_checkpoint(tmp))
            loaded, _ = load_model(Path(tmp))
            self.assertIsInstance(loaded.lm_head, nn.Linear)


if __name__ == "__main__":
    unittest.main()
