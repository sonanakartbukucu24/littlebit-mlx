# mlx-littlebit-lm

`mlx-lm` distribution with first-class LittleBit checkpoint support.

It provides the `mlx_lm` import package and all standard console scripts
(`mlx_lm.generate`, `mlx_lm.chat`, `mlx_lm.server`, `mlx_lm.convert`, ...).
LittleBit checkpoints are detected by `mlx_lm.utils.load_model` and loaded
natively (packed by default; folded via `MLX_LITTLEBIT_PACKED=0` or
`"fold": true` in `littlebit_config.json`).

## Install

It replaces upstream `mlx-lm`, so uninstall that first. The upstream `mlx`
frontend stays in place:

```bash
pip uninstall -y mlx-lm
pip install mlx-littlebit-lm
```

This installs the patched `mlx_lm` and LittleBit kernel code on top of your
normal `mlx` / `mlx-metal`. It is pinned to the mlx-lm 0.32.0 tree and tested
with `mlx` 0.32.4.

```python
import mlx_lm

model, tokenizer = mlx_lm.load("LittleBitLLM/littlebit-qwen3-8b-0.55bpw")
print(mlx_lm.generate(model, tokenizer, prompt="Hello", max_tokens=64))
```

```bash
mlx_lm.generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Hello"
MLX_LITTLEBIT_HEAD_BITS=8 mlx_lm.generate --model ...   # faster, near-lossless
```

If you also want `mlx.nn.LittleBitLinear` exported from the `mlx` package
itself, use the optional ABI-specific drop-in frontend
(`packages/mlx-littlebit/`, distribution `mlx-littlebit-mlx`); it is not
required for checkpoint loading.

License: upstream mlx-lm is MIT (Apple Inc.); the LittleBit additions are
distributed under CC BY-NC 4.0; see `NOTICE-littlebit.md`.
