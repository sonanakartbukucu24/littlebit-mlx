"""Parity tests against the original PyTorch LittleBit implementation.

``tests/fixtures`` holds tensors computed with the reference PyTorch code and
Hugging Face transformers (regenerate with the scripts copied from the
reference port):

* ``layers/``  original ``LittleBitLinear`` checkpoint, inputs and outputs
* ``models/``  tiny Llama / Qwen3 / Phi-3 LittleBit checkpoints and the logits
               matching their dense equivalents in transformers
* ``qat/``     training parameters, forward output and gradients

Only MLX is needed to run these; Metal kernels are skipped without a GPU.
"""

import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlx_littlebit import load_model  # noqa: E402
from mlx_littlebit.binary import as_uint32, pack_binary, unpack_binary  # noqa: E402
from mlx_littlebit.layer import (  # noqa: E402
    LittleBitLinear,
    LittleBitPackedLinear,
    fold_littlebit,
)
from mlx_littlebit.kernels import (  # noqa: E402
    binary_matmul,
    binary_matmul_sum,
    binary_matmul_tiled,
)
from mlx_littlebit.training import LittleBitTrainableLinear  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
METAL = mx.metal.is_available()
MODES = ("folded", "packed") if METAL else ("folded",)


def rel_err(a, b):
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    return float(
        mx.abs(a - b).max() / mx.maximum(mx.abs(b).max(), 1e-12)
    )


def _unpack(sd, name):
    shape = tuple(int(x) for x in sd[f"{name}_shape"].tolist())
    return unpack_binary(sd[f"{name}_packed"].view(mx.int32), shape)


def _pack_rows(signs):
    """Pack a ``(G, N, K)`` sign array, one 2-D pack per branch."""
    return as_uint32(
        mx.stack([pack_binary(signs[g]) for g in range(signs.shape[0])])
    )


# ------------------------------------------------------------- primitives
def test_pack_roundtrip():
    x = mx.random.normal((5, 77))
    assert rel_err(
        unpack_binary(pack_binary(x), (5, 77)),
        mx.where(x < 0, -1.0, 1.0),
    ) == 0


def test_kernels_against_dense():
    if not METAL:
        return
    for G, M, N, K in [
        (1, 1, 64, 4096),
        (2, 8, 33, 200),
        (2, 3, 300, 13),
        (2, 100, 77, 200),
        (1, 70, 130, 33),
    ]:
        x = mx.random.normal((G, M, K))
        s = mx.random.normal((G, N, K))
        ref = x @ mx.where(s < 0, -1.0, 1.0).swapaxes(1, 2)
        packed = _pack_rows(s)
        out = (
            binary_matmul(x, packed, K)
            if M <= 8
            else binary_matmul_tiled(x, packed, K)
        )
        assert rel_err(out, ref) < 1e-5, (G, M, N, K)


def test_stage2_sum_kernel():
    """Branches + per-branch output scale + branch sum in one kernel."""
    if not METAL:
        return
    cases = [
        (1, 1, 64, 32, mx.float32),
        (2, 1, 1024, 208, mx.float32),
        (2, 8, 300, 13, mx.float32),
        (3, 5, 77, 200, mx.bfloat16),
        (2, 3, 12288, 824, mx.float32),
    ]
    for G, M, N, K, dt in cases:
        x = mx.random.normal((G, M, K)).astype(dt)
        s = mx.random.normal((G, N, K))
        sc = mx.random.uniform(0.5, 1.5, (G, N))
        ref = (
            (
                x.astype(mx.float32)
                @ mx.where(s < 0, -1.0, 1.0).swapaxes(1, 2)
            )
            * sc[:, None, :]
        ).sum(axis=0)
        assert rel_err(
            binary_matmul_sum(x, _pack_rows(s), K, sc), ref
        ) < 1e-5, (G, M, N, K, dt)


# ----------------------------------------------- layers vs original PyTorch
def _factor_dict(sd):
    factors = {
        name: (sd[name].reshape(-1).astype(mx.float32))
        for name in ("u1", "u2", "v1", "v2")
    }
    factors["U"] = _unpack(sd, "U")
    factors["V"] = _unpack(sd, "V")
    residual = "U_R_packed" in sd
    if residual:
        factors.update(
            {
                f"{name}_R": sd[f"{name}_R"].reshape(-1).astype(mx.float32)
                for name in ("u1", "u2", "v1", "v2")
            }
        )
        factors["U_R"] = _unpack(sd, "U_R")
        factors["V_R"] = _unpack(sd, "V_R")
    return factors, residual


def _folded_layer(sd, dtype):
    factors, residual = _factor_dict(sd)
    W_in, W_out = fold_littlebit(factors, residual=residual, dtype=dtype)
    layer = LittleBitLinear(
        W_in.shape[1], W_out.shape[0], W_in.shape[0], bias="bias" in sd
    )
    layer.W_in, layer.W_out = W_in, W_out
    if "bias" in sd:
        layer.bias = sd["bias"].astype(dtype)
    return layer


def _packed_layer(sd, dtype):
    factors, residual = _factor_dict(sd)
    U, V = factors["U"], factors["V"]
    layer = LittleBitPackedLinear(
        V.shape[1],
        U.shape[0],
        U.shape[1],
        residual=residual,
        dtype=dtype,
        bias="bias" in sd,
    )
    up = [sd["U_packed"]]
    vp = [sd["V_packed"]]
    u1 = [sd["u1"].reshape(-1)]
    v1u2 = [sd["v1"].reshape(-1) * sd["u2"].reshape(-1)]
    v2 = [sd["v2"].reshape(-1)]
    if residual:
        up.append(sd["U_R_packed"])
        vp.append(sd["V_R_packed"])
        u1.append(sd["u1_R"].reshape(-1))
        v1u2.append(sd["v1_R"].reshape(-1) * sd["u2_R"].reshape(-1))
        v2.append(sd["v2_R"].reshape(-1))
    layer.U_packed = as_uint32(mx.stack([x.view(mx.int32) for x in up]))
    layer.V_packed = as_uint32(mx.stack([x.view(mx.int32) for x in vp]))
    layer.u1 = mx.stack(u1).astype(mx.float32)
    layer.v1u2 = mx.stack(v1u2).astype(mx.float32)
    layer.v2 = mx.stack(v2).astype(dtype)
    if "bias" in sd:
        layer.bias = sd["bias"].astype(dtype)
    return layer


def test_layers_match_pytorch():
    tol = {mx.float32: 1e-5, mx.bfloat16: 3e-2, mx.float16: 5e-3}
    for f in sorted((FIX / "layers").glob("case?.safetensors")):
        sd = mx.load(str(f))
        io = mx.load(str(f).replace(".safetensors", "_io.safetensors"))
        builders = {"folded": _folded_layer, "packed": _packed_layer}
        for mode in MODES:
            for dtype, limit in tol.items():
                layer = builders[mode](sd, dtype)
                for M in (1, 7, 40):  # decode kernel, then tiled prefill
                    out = layer(io[f"x{M}"].astype(dtype))
                    err = rel_err(out, io[f"y{M}"])
                    assert err < limit, (f.stem, mode, dtype, M, err)


# ------------------------------------- models vs Hugging Face (PyTorch)
def test_models_match_transformers():
    for name in ("llama", "qwen3", "phi3"):
        ref = mx.load(str(FIX / "models" / name / "torch_logits.safetensors"))
        tokens = ref["tokens"].astype(mx.int32)
        for mode in MODES:
            # ``torch_logits.safetensors`` sits next to the checkpoint, so the
            # loader is told to ignore tensors that are not part of the model.
            model, _ = load_model(
                str(FIX / "models" / name),
                fold=(mode == "folded"),
                strict=False,
            )
            full = rel_err(model(tokens), ref["logits"])
            first = rel_err(model(tokens[:, :1]), ref["logits"][:, :1])
            assert full < 2e-2 and first < 2e-2, (name, mode, full, first)


# ------------------------------------------------ QAT vs original PyTorch
def test_qat_forward_and_gradients_match_pytorch():
    for f in sorted((FIX / "qat").glob("case*.safetensors")):
        tensors, meta = mx.load(str(f), return_metadata=True)
        params = {
            k[2:]: v for k, v in tensors.items() if k.startswith("p.")
        }
        out_dims, split_dim = params["U"].shape
        in_dims = params["V"].shape[1]
        layer = LittleBitTrainableLinear(
            in_dims,
            out_dims,
            split_dim,
            residual=meta["residual"] == "True",
            bias="bias" in params,
            quant_func=meta["quant"],
        )
        assert split_dim == int(meta["split_dim"])
        layer.update(params)

        def loss(p, x):
            layer.update(p)
            return (layer(x) * tensors["g"]).sum()

        _, (grad_params, grad_x) = mx.value_and_grad(
            loss, argnums=(0, 1)
        )(layer.trainable_parameters(), tensors["x"])
        assert rel_err(layer(tensors["x"]), tensors["torch.y"]) < 1e-5, f.stem
        assert rel_err(grad_x, tensors["torch.grad_x"]) < 1e-4, f.stem
        for name, grad in tree_flatten(grad_params):
            assert (
                rel_err(grad, tensors[f"torch.grad.{name}"]) < 1e-4
            ), (f.stem, name)
