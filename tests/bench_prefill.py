"""Prefill time of a real LittleBit checkpoint: tiled kernel vs the old unpack + MLX matmul path."""
import sys, time
from pathlib import Path
import mlx.core as mx
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from littlebit_mlx import LittleBitLinear, load_model
from littlebit_mlx.packing import unpack_signs

def old_unpack_path(self, x2):  # previous implementation, kept here for comparison
    cdt = mx.float32 if self.dtype == mx.float16 else self.dtype
    Vq = unpack_signs(self.V_packed, self.in_features, cdt)
    Uq = unpack_signs(self.U_packed, self.split_dim, cdt)
    h = ((x2.astype(cdt)[None] * self.v2.astype(cdt)) @ Vq.swapaxes(1, 2)) * self.v1u2.astype(cdt)
    return ((h @ Uq.swapaxes(1, 2)) * self.u1[:, None, :].astype(cdt)).sum(axis=0)

path, seqlen = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2048
modes = sys.argv[3].split(",") if len(sys.argv) > 3 else ["tiled", "old", "folded"]
tokens = mx.random.randint(0, 1000, (1, seqlen))
tiled = LittleBitLinear._forward_tiled
for name in modes:
    LittleBitLinear._forward_tiled = old_unpack_path if name == "old" else tiled
    model, _ = load_model(path, mode="folded" if name == "folded" else "packed", verbose=False)
    mx.eval(model(tokens)); mx.reset_peak_memory()
    t = time.perf_counter()
    for _ in range(3): mx.eval(model(tokens))
    dt = (time.perf_counter() - t) / 3
    print(f"{name:7s} {seqlen} tokens: {dt*1e3:8.1f} ms  ({seqlen/dt:7.0f} tok/s), peak {mx.get_peak_memory()/1e9:.2f} GB")
    del model; mx.clear_cache()
