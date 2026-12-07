"""QAT check, step 1 (MLX): initialise layers, run forward + backward, save everything.

argv: <out dir>. tests/torch_qat_check.py then recomputes with the original PyTorch code.
"""
import sys
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from littlebit_mlx.qat import TrainableLittleBitLinear, _NAMES

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
CASES = [
    dict(out_f=136, in_f=200, eff_bit=1.0, residual=True, use_itq=True, quant="SmoothSign", bias=False),
    dict(out_f=384, in_f=512, eff_bit=0.55, residual=False, use_itq=False, quant="STEBinary", bias=True),
    dict(out_f=768, in_f=1024, eff_bit=0.1, residual=True, use_itq=False, quant="SmoothSign", bias=True),
]
mx.random.seed(0)
for i, c in enumerate(CASES):
    # a weight with a decaying spectrum, like trained matrices
    A = mx.random.normal((c["out_f"], 64)); B = mx.random.normal((64, c["in_f"]))
    W = (A @ B) / 64 + 0.05 * mx.random.normal((c["out_f"], c["in_f"]))
    bias = mx.random.normal((c["out_f"],)) if c["bias"] else None
    layer = TrainableLittleBitLinear.from_weight(
        W, bias, eff_bit=c["eff_bit"], residual=c["residual"], use_itq=c["use_itq"], itq_n_iter=20,
        quant_func=c["quant"], key=mx.random.key(i))
    x = mx.random.normal((3, 5, c["in_f"]))
    g = mx.random.normal((3, 5, c["out_f"]))

    def loss(params, x):
        layer.update(params)
        return (layer(x) * g).sum()
    params = layer.trainable_parameters()
    (val, (gp, gx)) = mx.value_and_grad(loss, argnums=(0, 1))(params, x)
    y = layer(x)
    rec = (mx.linalg.norm(W - layer.dense_weight()) / mx.linalg.norm(W)).item()
    tensors = {"W": W, "x": x, "g": g, "y": y, "grad_x": gx}
    tensors.update({f"p.{k}": v for k, v in params.items()})
    tensors.update({f"grad.{k}": v for k, v in gp.items()})
    tensors.update({f"export.{k}": v for k, v in layer.export(mx.float32).items()})
    if bias is not None:
        tensors["bias_init"] = bias
    mx.save_safetensors(str(out / f"case{i}.safetensors"), tensors,
                        metadata={"split_dim": str(layer.split_dim), "eff_bit_actual": repr(layer.eff_bit_actual),
                                  "recon": repr(rec), **{k: str(v) for k, v in c.items()}})
    print(f"case{i}: split_dim={layer.split_dim} eff_bit={layer.eff_bit_actual:.4f} mlx recon err={rec:.4f}")
