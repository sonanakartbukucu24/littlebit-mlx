"""mlx_lm.littlebit_dequantize: LittleBit checkpoints to dense ones that a plain mlx-lm loads."""

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

import mlx_lm.utils
from mlx_lm.tuner.utils import linear_to_lora_layers

import mlx_lm_littlebit
from mlx_lm_littlebit.convert import main as dequantize_main
from mlx_lm_littlebit.layers import ConcatLinear, LittleBitLinear
from mlx_lm_littlebit.lora import LoRALittleBitLinear

from test_api_lora import FIXTURES, METAL, littlebit_checkpoint, rel_err

mlx_lm_littlebit.install()


def plain_load(path):
    """mlx-lm's own load_model, as if this package were not installed."""
    mlx_lm_littlebit.uninstall()
    try:
        return mlx_lm.utils.load_model(path)
    finally:
        mlx_lm_littlebit.install()


def assert_dense(test, model):
    test.assertFalse(
        any(isinstance(m, (LittleBitLinear, ConcatLinear, LoRALittleBitLinear)) for _, m in model.named_modules())
    )


@unittest.skipUnless(METAL, "LittleBit kernels need Metal")
class TestDequantize(unittest.TestCase):
    def test_api_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            littlebit_checkpoint(Path(tmp) / "lb")
            ref_model, _ = mlx_lm.utils.load_model(Path(tmp) / "lb")
            summary = mlx_lm_littlebit.dequantize_checkpoint(Path(tmp) / "lb", Path(tmp) / "d", dtype=mx.float32)
            self.assertEqual(summary["layers"], 14)
            self.assertFalse(mlx_lm_littlebit.is_littlebit_checkpoint(Path(tmp) / "d"))
            config = json.loads((Path(tmp) / "d" / "config.json").read_text())
            self.assertNotIn("quant_mod", config)
            self.assertNotIn("eff_bit", config)
            dense, _ = plain_load(Path(tmp) / "d")
            assert_dense(self, dense)
            tokens = mx.random.randint(0, 96, (2, 12))
            self.assertLess(rel_err(dense(tokens), ref_model(tokens)), 1e-3)
            # The output directory must be new or empty.
            with self.assertRaises(FileExistsError):
                mlx_lm_littlebit.dequantize_checkpoint(Path(tmp) / "lb", Path(tmp) / "d")

    def test_shards_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            littlebit_checkpoint(Path(tmp) / "lb")
            ref_model, _ = mlx_lm.utils.load_model(Path(tmp) / "lb")
            dequantize_main(["--model", str(Path(tmp) / "lb"), "--mlx-path", str(Path(tmp) / "d"),
                             "--dtype", "float32", "--max-shard-gb", str(20000 / 2**30)])
            shards = sorted(p.name for p in (Path(tmp) / "d").glob("model*.safetensors"))
            self.assertGreater(len(shards), 1)
            index = json.loads((Path(tmp) / "d" / "model.safetensors.index.json").read_text())
            self.assertEqual(set(index["weight_map"].values()), set(shards))
            self.assertEqual(index["metadata"]["total_size"],
                             sum(v.nbytes for s in shards for v in mx.load(str(Path(tmp) / "d" / s)).values()))
            dense, _ = plain_load(Path(tmp) / "d")
            tokens = mx.random.randint(0, 96, (1, 10))
            self.assertLess(rel_err(dense(tokens), ref_model(tokens)), 1e-3)

    def test_fused_lora(self):
        with tempfile.TemporaryDirectory() as tmp:
            littlebit_checkpoint(Path(tmp) / "lb")
            model, config = mlx_lm.utils.load_model(Path(tmp) / "lb")
            model.freeze()
            linear_to_lora_layers(model, 2, {"rank": 4, "scale": 10.0, "dropout": 0.0})
            for _, m in model.named_modules():
                if isinstance(m, LoRALittleBitLinear):
                    m.lora_b = 0.05 * mx.random.normal(m.lora_b.shape)
            model.eval()
            fused = [(n, m.fuse()) for n, m in model.named_modules() if hasattr(m, "fuse")]
            model.update_modules(tree_unflatten(fused))
            mlx_lm.utils.save_model(Path(tmp) / "f", model)
            (Path(tmp) / "f" / "config.json").write_text(json.dumps(config))
            mlx_lm_littlebit.dequantize_checkpoint(Path(tmp) / "f", Path(tmp) / "d", dtype=mx.float32)
            dense, _ = plain_load(Path(tmp) / "d")
            assert_dense(self, dense)
            self.assertNotIn("lora", " ".join(k for k, _ in tree_flatten(dense.parameters())))
            tokens = mx.random.randint(0, 96, (2, 12))
            self.assertLess(rel_err(dense(tokens), model(tokens)), 1e-3)


@unittest.skipUnless(METAL and FIXTURES.exists(), "needs Metal and the littlebit-mlx fixtures")
class TestDequantizeOriginalCheckpoints(unittest.TestCase):
    def test_pytorch_checkpoints(self):
        """Llama, Phi-3 (q/k/v joined back into qkv_proj) and Qwen3 from the PyTorch code."""
        for name in ("llama", "phi3", "qwen3"):
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                # Logits of the Hugging Face model with the PyTorch LittleBit layers, in float32.
                ref = mx.load(str(FIXTURES / name / "torch_logits.safetensors"))
                mlx_lm_littlebit.dequantize_checkpoint(FIXTURES / name, Path(tmp) / "d", dtype=mx.float32)
                self.assertFalse((Path(tmp) / "d" / "littlebit_config.json").exists())
                dense, _ = plain_load(Path(tmp) / "d")
                assert_dense(self, dense)
                err = rel_err(dense(ref["tokens"].astype(mx.int32)), ref["logits"])
                # The packed and folded layers are within 2e-2 of these (tests of littlebit-mlx).
                self.assertLess(err, 1e-2, name)


if __name__ == "__main__":
    unittest.main()
