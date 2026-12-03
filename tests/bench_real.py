"""Decode speed and memory of a real LittleBit checkpoint, with and without 4-bit embeddings/lm_head."""
import sys, time
from pathlib import Path
import mlx.core as mx
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlx_lm.generate import generate_step
from littlebit_mlx import load

path = sys.argv[1]
for head_bits in (None, 4):
    model, tok, _ = load(path, head_bits=head_bits, verbose=False)
    weights_gb = mx.get_active_memory() / 1e9
    prompt = mx.array(tok.encode("The history of the Roman Empire"))
    def run(n):
        t = time.perf_counter(); first = None
        for i, (y, _) in zip(range(n), generate_step(prompt, model)):
            if i == 0: first = time.perf_counter()
        return (n - 1) / (time.perf_counter() - first)
    run(16)  # warm-up (kernel compile)
    mx.reset_peak_memory()
    tps = sorted(run(129) for _ in range(3))[1]
    print(f"head_bits={head_bits}: weights {weights_gb:.2f} GB, peak {mx.get_peak_memory()/1e9:.2f} GB, decode {tps:.1f} tok/s (median of 3)")
    del model; mx.clear_cache()
