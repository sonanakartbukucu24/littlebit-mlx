"""Step 3 (MLX): compare littlebit_mlx against the original PyTorch outputs."""
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_model as load_dense

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from littlebit_mlx import LittleBitLinear, load_model, pack_signs, unpack_signs, binary_matmul
from littlebit_mlx.loader import _split_littlebit

work = Path(sys.argv[1])
fails = 0

def check(label, a, b, tol):
    global fails
    a, b = np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))
    err = np.abs(a - b).max() / (np.abs(b).max() + 1e-12)
    ok = err < tol
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {label}: rel max err {err:.2e} (tol {tol:.0e})")

# packing round trip
x = mx.random.normal((5, 77))
check("pack/unpack round trip", unpack_signs(pack_signs(x), 77), mx.where(x < 0, -1.0, 1.0), 1e-7)

# raw kernel vs dense
for (G, M, N, K) in [(1, 1, 64, 4096), (2, 8, 33, 200), (2, 3, 300, 13)]:
    xs = mx.random.normal((G, M, K))
    s = mx.random.normal((G, N, K))
    ref = xs @ mx.where(s < 0, -1.0, 1.0).swapaxes(1, 2)
    check(f"kernel G{G} M{M} N{N} K{K}", binary_matmul(xs, pack_signs(s), K), ref, 1e-5)

# layers vs original PyTorch LittleBitLinear
for f in sorted((work / "layers").glob("case?.safetensors")):
    sd = mx.load(str(f)); io = mx.load(str(f).replace(".safetensors", "_io.safetensors"))
    lb, _ = _split_littlebit({f"l.{k}": v for k, v in sd.items()})
    t = lb["l"]
    for mode in ("packed", "folded"):
        for dt, tol in ((mx.float32, 1e-5), (mx.bfloat16, 3e-2), (mx.float16, 5e-3)):
            layer = LittleBitLinear.from_checkpoint(t, residual="V_R_packed" in t, mode=mode, dtype=dt)
            for M in (1, 7, 40):  # 1 and 7 -> Metal kernel, 40 -> dense unpack path
                y = layer(io[f"x{M}"].astype(dt))
                check(f"{f.stem} {mode} {dt} M={M}", y, io[f"y{M}"], tol)

# full models: LittleBit checkpoint vs dense model with the reconstructed weights
tokens = mx.array([[1, 17, 300, 42, 5, 99, 250, 7, 8, 11, 400, 3]])
for name in ("llama", "qwen3", "phi3"):
    dense, _ = load_dense(work / name / "dense")
    ref_prefill = dense(tokens)
    ref_step = dense(tokens[:, :1])
    for mode in ("packed", "folded"):
        model, _ = load_model(str(work / name / "littlebit"), mode=mode, verbose=(mode == "packed"))
        check(f"{name} {mode} logits (12 tok, dense path)", model(tokens), ref_prefill, 2e-2)
        check(f"{name} {mode} logits (1 tok, kernel path)", model(tokens[:, :1]), ref_step, 2e-2)

print("ALL PASS" if not fails else f"{fails} FAILURES")
sys.exit(bool(fails))
