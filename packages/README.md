# Drop-in LittleBit packages

Three distributions; only the first two are needed for normal use:

| Distribution | Provides import | Replaces | PyPI |
|---|---|---|---|
| `mlx-littlebit` | `mlx_littlebit` | — (standalone runtime) | ✅ published |
| `mlx-littlebit-lm` | `mlx_lm` | the `mlx-lm` package + CLIs | ✅ published |
| `mlx-littlebit-mlx` | `mlx` | the `mlx` Python frontend + binding | build locally (ABI-specific) |

`mlx-littlebit-lm` runs on the **stock** `mlx` / `mlx-metal` from PyPI. The
optional `mlx-littlebit-mlx` distribution is only for code that wants
`nn.LittleBit*` exported from `mlx.nn`; it bundles the `mlx.core` extension of
the machine it was built on, so it cannot be a universal PyPI wheel.

## Install

```bash
pip uninstall -y mlx-lm              # keep upstream mlx / mlx-metal
pip install mlx-littlebit-lm
```

Then the usual imports work, plus LittleBit:

```python
import mlx_lm

model, tokenizer = mlx_lm.load("LittleBitLLM/littlebit-qwen3-8b-0.55bpw")
mlx_lm.generate(model, tokenizer, prompt="Hello", max_tokens=64)
```

CLI:

```bash
mlx_lm.generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Hello" --max-tokens 64
MLX_LITTLEBIT_HEAD_BITS=8 mlx_lm.generate --model ...   # near-lossless speed-up
```

## Build

```bash
./packages/build_wheels.sh
# optional: MLX_SRC=/path/to/mlx-src MLX_LM_SRC=/path/to/mlx-lm-src OUT=/path/out ...
```

The script copies the LittleBit-integrated source trees (see `../integration/`)
and, for the optional `mlx-littlebit-mlx` frontend, reuses the `mlx.core`
extension of the currently installed `mlx`, so that wheel is machine/ABI
specific (here CPython 3.14, macOS arm64). `mlx-littlebit-lm` itself is pure
Python and installable anywhere the pinned mlx/mlx-lm versions run.

## Caveats

- **Distribution names ≠ import names.** `mlx-littlebit-lm` provides `mlx_lm`,
  but pip metadata does not advertise that it satisfies a requirement named
  `mlx-lm`; packages depending on upstream `mlx-lm` may try to pull it back.
  Install with `--no-deps` in that case, or install this distribution last.
- Upstream MLX/mlx-lm are MIT; the LittleBit layer/kernel code is distributed
  under CC BY-NC 4.0. `NOTICE-littlebit.md` is included in the distributions.
