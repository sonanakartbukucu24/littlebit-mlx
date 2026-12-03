"""Benchmark CLI for mlx-littlebit (folded vs packed Metal kernel).

Measures load time, active/peak Metal memory, prefill latency/throughput,
and decode throughput for one or both inference modes.

Usage::

    python -m mlx_littlebit.benchmark models/qwen3-8b-littlebit
    python -m mlx_littlebit.benchmark models/qwen3-8b-littlebit --mode both --max-tokens 64
"""

import argparse
import gc
import os
import time
from typing import Dict, List, Optional

import mlx.core as mx

from .patch import patch


def _active_mem_gb() -> float:
    for fn in (
        getattr(mx, "get_active_memory", None),
        getattr(getattr(mx, "metal", None), "get_active_memory", None),
    ):
        if fn is not None:
            return fn() / 1e9
    return float("nan")


def _peak_mem_gb() -> float:
    for fn in (
        getattr(mx, "get_peak_memory", None),
        getattr(getattr(mx, "metal", None), "get_peak_memory", None),
    ):
        if fn is not None:
            return fn() / 1e9
    return float("nan")


def _reset_peak_mem() -> None:
    for fn in (
        getattr(mx, "reset_peak_memory", None),
        getattr(getattr(mx, "metal", None), "reset_peak_memory", None),
    ):
        if fn is not None:
            fn()
            return


def _clear_cache() -> None:
    for fn in (
        getattr(mx, "clear_cache", None),
        getattr(getattr(mx, "metal", None), "clear_cache", None),
    ):
        if fn is not None:
            fn()
            return


def run_single_benchmark(
    model_dir: str,
    packed: bool,
    prompt: str,
    prompt_repeat: int = 1,
    max_tokens: int = 64,
    unpack_cache: bool = False,
) -> Dict[str, float]:
    """Run a single benchmark pass in either ``folded`` or ``packed`` mode."""
    patch()
    from mlx_lm import load, stream_generate

    prev_packed = os.environ.get("MLX_LITTLEBIT_PACKED")
    prev_cache = os.environ.get("MLX_LITTLEBIT_UNPACK_CACHE")
    os.environ["MLX_LITTLEBIT_PACKED"] = "1" if packed else "0"
    if unpack_cache:
        os.environ["MLX_LITTLEBIT_UNPACK_CACHE"] = "1"
    else:
        os.environ.pop("MLX_LITTLEBIT_UNPACK_CACHE", None)

    try:
        _clear_cache()
        _reset_peak_mem()
        t0 = time.perf_counter()
        model, tokenizer = load(model_dir)
        load_s = time.perf_counter() - t0
        active_gb = _active_mem_gb()

        full_prompt = " ".join([prompt] * max(1, prompt_repeat))
        prompt_tokens = len(tokenizer.encode(full_prompt))

        # Warmup 1 token to compile Metal kernels before timing.
        for _ in stream_generate(model, tokenizer, prompt="Hello", max_tokens=2):
            pass
        mx.eval()

        _reset_peak_mem()
        t_start = time.perf_counter()
        t_first_tok: Optional[float] = None
        gen_tokens = 0
        for resp in stream_generate(
            model, tokenizer, prompt=full_prompt, max_tokens=max_tokens
        ):
            now = time.perf_counter()
            if t_first_tok is None:
                t_first_tok = now
            gen_tokens += 1
        t_end = time.perf_counter()

        prefill_s = (t_first_tok - t_start) if t_first_tok is not None else 0.0
        decode_s = (t_end - t_first_tok) if (t_first_tok is not None and gen_tokens > 1) else 0.0
        prefill_tps = (prompt_tokens / prefill_s) if prefill_s > 0 else 0.0
        decode_tps = ((gen_tokens - 1) / decode_s) if decode_s > 0 else 0.0
        peak_gb = _peak_mem_gb()

        result = {
            "mode": "packed" if packed else "folded",
            "load_s": load_s,
            "active_gb": active_gb,
            "peak_gb": peak_gb,
            "prompt_tokens": float(prompt_tokens),
            "gen_tokens": float(gen_tokens),
            "prefill_ms": prefill_s * 1000.0,
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "decode_ms_per_tok": (1000.0 / decode_tps) if decode_tps > 0 else 0.0,
        }

        del model, tokenizer
        gc.collect()
        _clear_cache()
        return result
    finally:
        if prev_packed is None:
            os.environ.pop("MLX_LITTLEBIT_PACKED", None)
        else:
            os.environ["MLX_LITTLEBIT_PACKED"] = prev_packed
        if prev_cache is None:
            os.environ.pop("MLX_LITTLEBIT_UNPACK_CACHE", None)
        else:
            os.environ["MLX_LITTLEBIT_UNPACK_CACHE"] = prev_cache


def _print_report(results: List[Dict[str, float]]) -> None:
    headers = [
        "Mode",
        "Load (s)",
        "Active (GB)",
        "Peak (GB)",
        "Prefill (tok/s)",
        "Decode (tok/s)",
        "ms/tok",
    ]
    rows = []
    for r in results:
        rows.append([
            str(r["mode"]),
            f"{r['load_s']:.2f}",
            f"{r['active_gb']:.2f}",
            f"{r['peak_gb']:.2f}",
            f"{r['prefill_tps']:.1f}",
            f"{r['decode_tps']:.1f}",
            f"{r['decode_ms_per_tok']:.1f}",
        ])
    widths = [
        max(len(h), *(len(row[i]) for row in rows))
        for i, h in enumerate(headers)
    ]
    fmt = "  ".join(f"{{:<{w}}}" if i == 0 else f"{{:>{w}}}" for i, w in enumerate(widths))
    print()
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))
    print()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark a LittleBit checkpoint in folded and/or packed mode"
    )
    parser.add_argument("model_dir", help="Path to LittleBit checkpoint directory")
    parser.add_argument(
        "--mode",
        choices=["auto", "folded", "packed", "both"],
        default="auto",
        help="Which mode(s) to benchmark (auto reads MLX_LITTLEBIT_PACKED)",
    )
    parser.add_argument(
        "--prompt",
        default="Explain how sub-1-bit quantization works in neural networks.",
        help="Prompt text to benchmark",
    )
    parser.add_argument(
        "--prompt-repeat",
        type=int,
        default=1,
        help="Repeat prompt N times to stress prefill length",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=64, help="Tokens to generate"
    )
    parser.add_argument(
        "--unpack-cache",
        action="store_true",
        help="Enable MLX_LITTLEBIT_UNPACK_CACHE=1 in packed mode",
    )
    args = parser.parse_args(argv)

    if args.mode == "auto":
        env_packed = os.environ.get("MLX_LITTLEBIT_PACKED", "").lower() in (
            "1", "true", "yes"
        )
        modes = [env_packed]
    elif args.mode == "folded":
        modes = [False]
    elif args.mode == "packed":
        modes = [True]
    else:
        modes = [False, True]

    results = []
    for packed in modes:
        name = "packed" if packed else "folded"
        print(f"[bench] running mode={name} ...", flush=True)
        res = run_single_benchmark(
            args.model_dir,
            packed=packed,
            prompt=args.prompt,
            prompt_repeat=args.prompt_repeat,
            max_tokens=args.max_tokens,
            unpack_cache=args.unpack_cache if packed else False,
        )
        results.append(res)

    _print_report(results)


if __name__ == "__main__":
    main()
