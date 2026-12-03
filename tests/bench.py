"""Decode-step latency of one 4096x4096 LittleBit layer vs a dense bf16 layer, and memory."""
import sys, time
from pathlib import Path
import mlx.core as mx
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from littlebit_mlx import LittleBitLinear, pack_signs

def bench(f, x, n=30, depth=32):
    """Average time per layer call, chaining `depth` calls per eval like a real model."""
    def run():
        y = x
        for _ in range(depth):
            y = f(y) * 0.01
        mx.eval(y)
    for _ in range(3): run()
    t = time.perf_counter()
    for _ in range(n): run()
    return (time.perf_counter() - t) / (n * depth) * 1e6

a = b = 4096
for eff, residual in ((1.0, True), (0.55, True), (0.1, True)):
    s = int((a * b * eff - 32 * (a + b)) / (2 * (a + b + 16))) // 8 * 8 if residual else 0
    G = 2
    t = {}
    for sfx in ("", "_R"):
        t[f"V{sfx}"] = mx.random.normal((s, a)); t[f"U{sfx}"] = mx.random.normal((b, s))
        for n, d in (("v2", a), ("v1", s), ("u2", s), ("u1", b)):
            t[f"{n}{sfx}"] = mx.random.uniform(0.01, 0.1, (1, d))
    packed = LittleBitLinear.from_checkpoint(t, residual=True, mode="packed")
    folded = LittleBitLinear.from_checkpoint(t, residual=True, mode="folded")
    W = mx.random.normal((b, a)).astype(mx.bfloat16)
    mx.eval(packed.parameters(), folded.parameters(), W)
    nbytes = lambda m: sum(v.nbytes for _, v in __import__("mlx.utils").utils.tree_flatten(m.parameters()))
    print(f"eff_bit={eff} split_dim={s} ({packed.bits_per_weight:.3f} b/w)")
    for M in (1, 4, 512):
        x = mx.random.normal((M, a)).astype(mx.bfloat16)
        print(f"  M={M:4d}  packed {bench(packed, x):8.1f} us   folded {bench(folded, x):8.1f} us   dense bf16 {bench(lambda x: x @ W.T, x):8.1f} us")
    print(f"  weights: packed {nbytes(packed)/2**20:.2f} MiB, folded {nbytes(folded)/2**20:.2f} MiB, dense bf16 {W.nbytes/2**20:.2f} MiB")
