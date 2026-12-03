"""Step 2 (PyTorch, original LittleBit code): quantise layers and tiny models.

Run with a Python that has torch. argv: <LittleBit repo> <work dir>
Writes, per test case, the packed checkpoint produced by the *original*
LittleBitLinear.state_dict() and the reference outputs.
"""
import importlib.util, json, sys, types
from pathlib import Path
import torch, torch.nn as nn
from safetensors.torch import load_file, save_file

repo, work = Path(sys.argv[1]), Path(sys.argv[2])

def load_src(modname, path):
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod

# Load only the three torch-only files (the package __init__s pull in transformers).
for pkg in ["quantization", "quantization.utils", "quantization.functions"]:
    sys.modules[pkg] = types.ModuleType(pkg)
load_src("quantization.utils.binary_packer", repo / "quantization/utils/binary_packer.py")
binary = load_src("quantization.functions.binary", repo / "quantization/functions/binary.py")
lb = load_src("quantization.modules.littlebit", repo / "quantization/modules/littlebit.py")
LittleBitLinear = lb.LittleBitLinear

torch.manual_seed(0)

def quantise(W, bias, eff_bit, residual, use_itq):
    out_f, in_f = W.shape
    m = nn.Linear(in_f, out_f, bias=bias is not None)
    m.weight.data = W.clone().float()
    if bias is not None:
        m.bias.data = bias.clone().float()
    m.__class__ = LittleBitLinear
    m.__quant_convert__(do_train=True, quant_func=binary.SmoothSign, eff_bit=eff_bit, residual=residual,
                        use_itq=use_itq, itq_n_iter=10)
    return m

def dense_equivalent(m):
    W = 0
    for sfx in ([""] + (["_R"] if m.residual else [])):
        g = lambda n: getattr(m, n + sfx).data.float()
        Uq, Vq = torch.where(g("U") < 0, -1.0, 1.0), torch.where(g("V") < 0, -1.0, 1.0)
        W = W + (g("u1").t() * Uq * g("u2")) @ (g("v1").t() * Vq * g("v2"))
    return W

# ---- layer-level cases ------------------------------------------------------
cases = [
    dict(in_f=200, out_f=136, eff_bit=1.0, residual=True, use_itq=True, bias=False),   # K not /32
    dict(in_f=512, out_f=384, eff_bit=0.55, residual=False, use_itq=False, bias=True),
    dict(in_f=1024, out_f=768, eff_bit=0.1, residual=True, use_itq=False, bias=True),  # sub-1-bit
]
ld = work / "layers"; ld.mkdir(parents=True, exist_ok=True)
for i, c in enumerate(cases):
    W = torch.randn(c["out_f"], c["in_f"]) / c["in_f"] ** 0.5
    b = torch.randn(c["out_f"]) if c["bias"] else None
    m = quantise(W, b, c["eff_bit"], c["residual"], c["use_itq"])
    sd = {k: v.contiguous() for k, v in m.state_dict().items()}
    xs = {f"x{M}": torch.randn(3, M, c["in_f"]) for M in (1, 7, 40)}
    with torch.no_grad():
        ys = {f"y{M}": m(xs[f"x{M}"]) for M in (1, 7, 40)}
    save_file(sd, str(ld / f"case{i}.safetensors"))
    save_file({**xs, **ys}, str(ld / f"case{i}_io.safetensors"))
    print(f"layer case{i}: split_dim={m.split_dim} eff_bit={m.eff_bit_actual:.3f} keys={sorted(sd)}")

# ---- tiny models -------------------------------------------------------------
SKIP = ("embed_tokens", "lm_head", "norm")
for name in ["llama", "qwen3", "phi3"]:
    base = work / name
    cfg = json.loads((base / "orig/config.json").read_text())
    orig = load_file(str(base / "orig/model.safetensors"))
    lb_sd, dense_sd = {}, {}
    for k, v in orig.items():
        mod = k.rsplit(".", 1)[0]
        if not (k.endswith(".weight") and v.ndim == 2 and not any(s in k for s in SKIP)):
            lb_sd[k] = dense_sd[k] = v.to(torch.bfloat16)
            continue
        if mod.endswith("qkv_proj"):  # LittleBit splits Phi's fused qkv (PhiQKVSplitAttention)
            hd = cfg["hidden_size"] // cfg["num_attention_heads"]
            q, kv = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"] * hd
            parts = {"q_proj": v[:q], "k_proj": v[q:q + kv], "v_proj": v[q + kv:]}
            parent = mod.rsplit(".", 1)[0]
        else:
            parts, parent = {mod.rsplit(".", 1)[1]: v}, mod.rsplit(".", 1)[0]
        dense_parts = []
        for pname, W in parts.items():
            kv_factor = 1.0
            m = quantise(W, None, eff_bit=0.7, residual=True, use_itq=True)
            for kk, vv in m.state_dict().items():
                if kk.startswith("_"):
                    vv = vv.contiguous()
                lb_sd[f"{parent}.{pname}.{kk}"] = vv.to(torch.bfloat16) if vv.is_floating_point() and not kk.startswith("_") else vv.contiguous()
            dense_parts.append(dense_equivalent(m))
        dense_sd[k] = torch.cat(dense_parts, 0).to(torch.bfloat16)
    for sub, sd in (("littlebit", lb_sd), ("dense", dense_sd)):
        d = base / sub; d.mkdir(exist_ok=True)
        save_file({k: v.contiguous() for k, v in sd.items()}, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps(cfg))
    (base / "littlebit/littlebit_config.json").write_text(json.dumps(
        {"quant_func": "SmoothSign", "eff_bit": 0.7, "residual": True, "use_itq": True}))
    print(f"model {name}: {sum(1 for k in lb_sd if k.endswith('V_packed'))} LittleBit layers")
