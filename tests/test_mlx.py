"""Compare littlebit_mlx with the original PyTorch LittleBit code, using stored references.

    python -m pytest tests/test_mlx.py      # or
    python tests/test_mlx.py

tests/fixtures holds outputs computed with PyTorch (regenerate with
tests/make_fixtures.sh), so this needs only MLX:

  layers/  original LittleBitLinear: packed checkpoint, inputs and outputs
  models/  tiny Llama / Qwen3 / Phi-3 LittleBit checkpoints and the logits that
           Hugging Face transformers gives for their dense equivalents
  qat/     training: parameters, and the PyTorch forward output and gradients
"""

import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from littlebit_mlx import LittleBitLinear, load_model, pack_signs, unpack_signs, binary_matmul  # noqa: E402
from littlebit_mlx.kernels import binary_matmul_sum, binary_matmul_tiled  # noqa: E402
from littlebit_mlx.loader import _split_littlebit  # noqa: E402
from littlebit_mlx.qat import TrainableLittleBitLinear  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
# The packed path runs custom Metal kernels. Without a GPU (e.g. CI virtual machines)
# only the folded path and training are tested.
METAL = mx.metal.is_available()
MODES = ("packed", "folded") if METAL else ("folded",)


def rel_err(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return float(mx.abs(a - b).max() / mx.maximum(mx.abs(b).max(), 1e-12))


# ------------------------------------------------------------- primitives
def test_pack_roundtrip():
    x = mx.random.normal((5, 77))
    assert rel_err(unpack_signs(pack_signs(x), 77), mx.where(x < 0, -1.0, 1.0)) == 0


def test_kernels_against_dense():
    if not METAL:
        return
    for G, M, N, K in [(1, 1, 64, 4096), (2, 8, 33, 200), (2, 3, 300, 13), (2, 100, 77, 200), (1, 70, 130, 33)]:
        x = mx.random.normal((G, M, K))
        s = mx.random.normal((G, N, K))
        ref = x @ mx.where(s < 0, -1.0, 1.0).swapaxes(1, 2)
        fn = binary_matmul if M <= 8 else binary_matmul_tiled
        assert rel_err(fn(x, pack_signs(s), K), ref) < 1e-5, (G, M, N, K)


def test_stage2_sum_kernel():
    """Branches + per-branch output scale + branch sum in one kernel."""
    if not METAL:
        return
    cases = [  # (branches, tokens, out rows, rank, input dtype)
        (1, 1, 64, 32, mx.float32), (2, 1, 1024, 208, mx.float32), (2, 8, 300, 13, mx.float32),
        (3, 5, 77, 200, mx.bfloat16), (2, 3, 12288, 824, mx.float32),
    ]
    for G, M, N, K, dt in cases:
        x = mx.random.normal((G, M, K)).astype(dt)
        s = mx.random.normal((G, N, K))
        sc = mx.random.uniform(0.5, 1.5, (G, N))
        ref = ((x.astype(mx.float32) @ mx.where(s < 0, -1.0, 1.0).swapaxes(1, 2)) * sc[:, None, :]).sum(axis=0)
        assert rel_err(binary_matmul_sum(x, pack_signs(s), K, sc), ref) < 1e-5, (G, M, N, K, dt)


# ----------------------------------------------- layers vs original PyTorch
def _layer_cases():
    for f in sorted((FIX / "layers").glob("case?.safetensors")):
        sd = mx.load(str(f))
        io = mx.load(str(f).replace(".safetensors", "_io.safetensors"))
        tensors = _split_littlebit({f"l.{k}": v for k, v in sd.items()})[0]["l"]
        yield f.stem, tensors, io


def test_layers_match_pytorch():
    tol = {mx.float32: 1e-5, mx.bfloat16: 3e-2, mx.float16: 5e-3}
    for name, t, io in _layer_cases():
        for mode in MODES:
            for dt, tl in tol.items():
                layer = LittleBitLinear.from_checkpoint(t, residual="V_R_packed" in t, mode=mode, dtype=dt)
                for M in (1, 7, 40):  # 1, 7: decode kernel; 40: tiled prefill kernel
                    err = rel_err(layer(io[f"x{M}"].astype(dt)), io[f"y{M}"])
                    assert err < tl, (name, mode, dt, M, err)


# ------------------------------------- models vs Hugging Face (PyTorch)
def test_models_match_transformers():
    for name in ("llama", "qwen3", "phi3"):
        ref = mx.load(str(FIX / "models" / name / "torch_logits.safetensors"))
        tokens = ref["tokens"].astype(mx.int32)
        for mode in MODES:
            model, _ = load_model(str(FIX / "models" / name), mode=mode, dtype="float32", verbose=False)
            full = rel_err(model(tokens), ref["logits"])            # 12 tokens: prefill kernel
            first = rel_err(model(tokens[:, :1]), ref["logits"][:, :1])  # 1 token: decode kernel
            assert full < 2e-2 and first < 2e-2, (name, mode, full, first)


# ------------------------------------------------ QAT vs original PyTorch
def test_qat_forward_and_gradients_match_pytorch():
    for f in sorted((FIX / "qat").glob("case*.safetensors")):
        t = mx.load(str(f), return_metadata=True)
        t, meta = t
        params = {k[2:]: v for k, v in t.items() if k.startswith("p.")}
        out_f, s = params["U"].shape
        in_f = params["V"].shape[1]
        layer = TrainableLittleBitLinear(in_f, out_f, s, residual=meta["residual"] == "True",
                                         bias="bias" in params, quant_func=meta["quant"])
        assert s == int(meta["split_dim"])
        layer.update(params)

        def loss(p, x):
            layer.update(p)
            return (layer(x) * t["g"]).sum()

        _, (gp, gx) = mx.value_and_grad(loss, argnums=(0, 1))(layer.trainable_parameters(), t["x"])
        assert rel_err(layer(t["x"]), t["torch.y"]) < 1e-5, f.stem
        assert rel_err(gx, t["torch.grad_x"]) < 1e-4, f.stem
        for k, g in tree_flatten(gp):
            assert rel_err(g, t[f"torch.grad.{k}"]) < 1e-4, (f.stem, k)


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
