"""QAT check, step 2 (PyTorch + original LittleBit code). argv: <LittleBit repo> <cases dir>

For every case written by qat_make_cases.py:
  * the same U, V, scales in the original LittleBitLinear give the same output and gradients,
  * split_dim / eff_bit match __quant_convert__,
  * the original init (svd_lowrank) is not better than the MLX init (exact SVD),
  * MLX-exported packed bits unpack with the original binary_unpacker to sign(U), sign(V).
"""
import importlib.util, sys, types
from pathlib import Path
import torch, torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file

repo, cases = Path(sys.argv[1]), Path(sys.argv[2])
fixture_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None  # write torch results here
def load_src(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod
for pkg in ["quantization", "quantization.utils", "quantization.functions"]:
    sys.modules[pkg] = types.ModuleType(pkg)
packer = load_src("quantization.utils.binary_packer", repo / "quantization/utils/binary_packer.py")
binary = load_src("quantization.functions.binary", repo / "quantization/functions/binary.py")
lb = load_src("quantization.modules.littlebit", repo / "quantization/modules/littlebit.py")

fails = 0
def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {label} {detail}")

def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp(min=1e-12)).item()

for f in sorted(cases.glob("case*.safetensors")):
    t = load_file(str(f))
    with safe_open(str(f), "pt") as fh:
        meta = fh.metadata()
    residual, has_bias = meta["residual"] == "True", meta["bias"] == "True"
    out_f, in_f = t["W"].shape
    qf = getattr(binary, meta["quant"])
    eff = float(meta["eff_bit"])

    # --- the original layer, fed the MLX parameters ---------------------------
    m = nn.Linear(in_f, out_f, bias=has_bias)
    m.__class__ = lb.LittleBitLinear
    m.__quant_convert__(do_train=False, quant_func=qf, eff_bit=eff, residual=residual)
    check(f"{f.stem} split_dim", m.split_dim == int(meta["split_dim"]), f"torch {m.split_dim} mlx {meta['split_dim']}")
    check(f"{f.stem} eff_bit", abs(m.eff_bit_actual - float(meta["eff_bit_actual"])) < 1e-6)
    names = ["U", "V", "u1", "u2", "v1", "v2"] + (["U_R", "V_R", "u1_R", "u2_R", "v1_R", "v2_R"] if residual else [])
    for n in names:
        setattr(m, n, nn.Parameter(t[f"p.{n}"].clone().float(), requires_grad=True))
    if has_bias:
        m.bias = nn.Parameter(t["p.bias"].clone().float(), requires_grad=True)
    x = t["x"].clone().requires_grad_(True)
    y = m(x)
    (y * t["g"]).sum().backward()
    check(f"{f.stem} forward", rel(y.detach(), t["y"]) < 1e-5, f"rel {rel(y.detach(), t['y']):.1e}")
    worst = max(rel(getattr(m, n).grad, t[f"grad.{n}"]) for n in names + (["bias"] if has_bias else []))
    check(f"{f.stem} param grads", worst < 1e-4, f"worst rel {worst:.1e}")
    check(f"{f.stem} input grad", rel(x.grad, t["grad_x"]) < 1e-4, f"rel {rel(x.grad, t['grad_x']):.1e}")

    if fixture_dir is not None:
        from safetensors.torch import save_file
        fixture_dir.mkdir(parents=True, exist_ok=True)
        fx = {"x": t["x"], "g": t["g"], "torch.y": y.detach().contiguous(), "torch.grad_x": x.grad.contiguous()}
        fx.update({f"p.{n}": t[f"p.{n}"] for n in names + (["bias"] if has_bias else [])})
        fx.update({f"torch.grad.{n}": getattr(m, n).grad.contiguous() for n in names + (["bias"] if has_bias else [])})
        save_file(fx, str(fixture_dir / f.name), metadata={k: meta[k] for k in ("split_dim", "residual", "bias", "quant")})

    # --- export: original unpacker gives sign(U), sign(V) ---------------------
    ok = True
    for n in [n for n in names if n[0] in "UV"]:
        shape = tuple(t[f"export.{n}_shape"].tolist())
        bits = packer.binary_unpacker(t[f"export.{n}_packed"], shape).float()
        ok &= torch.equal(bits, torch.where(t[f"p.{n}"] < 0, -1.0, 1.0))
    check(f"{f.stem} export bits", ok)

    # --- init quality vs the original svd_lowrank init ------------------------
    torch.manual_seed(0)
    ref = nn.Linear(in_f, out_f, bias=False); ref.weight.data = t["W"].clone()
    ref.__class__ = lb.LittleBitLinear
    ref.__quant_convert__(do_train=True, quant_func=qf, eff_bit=eff, residual=residual,
                          use_itq=meta["use_itq"] == "True", itq_n_iter=20)
    def dense(mod, s=""):
        g = lambda k: getattr(mod, k + s).data.float()
        return (torch.where(g("U") < 0, -1., 1.) * (g("u1").t() @ g("u2"))) @ (torch.where(g("V") < 0, -1., 1.) * (g("v1").t() @ g("v2")))
    Wt = dense(ref) + (dense(ref, "_R") if residual else 0)
    torch_rec = ((t["W"] - Wt).norm() / t["W"].norm()).item()
    mlx_rec = float(meta["recon"])
    check(f"{f.stem} init quality", mlx_rec <= torch_rec * 1.02, f"mlx {mlx_rec:.4f} vs torch {torch_rec:.4f}")

print("ALL PASS" if not fails else f"{fails} FAILURES")
sys.exit(bool(fails))
