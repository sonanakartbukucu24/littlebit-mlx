# Drop-in LittleBit packages

Two distributions that replace the upstream frontends while keeping the same
imports:

| Distribution | Provides import | Replaces |
|---|---|---|
| `mlx-littlebit` | `mlx` | the `mlx` Python frontend + binding |
| `mlx-littlebit-lm` | `mlx_lm` | the `mlx-lm` Python package + CLIs |

The compiled runtime (`libmlx.dylib`, `mlx.metallib`) is **not** duplicated; it
stays in the `mlx-metal` distribution, which `mlx-littlebit` depends on.

## Build

```bash
./packages/build_wheels.sh
# optional: MLX_SRC=/path/to/mlx-src MLX_LM_SRC=/path/to/mlx-lm-src OUT=/path/out ...
```

The build script copies the LittleBit-integrated source trees (see
`../integration/`) and reuses the `mlx.core` extension of the currently
installed `mlx`, so it is machine/ABI specific (here CPython 3.14, macOS
arm64). The resulting `mlx-littlebit` wheel is tagged for that interpreter and
platform (e.g. `cp314-cp314-macosx_..._arm64`), not `py3-none-any`. For
another environment, run the script there.

## Install

```bash
pip uninstall -y mlx mlx-lm          # keep mlx-metal
pip install packages/dist/mlx_littlebit-*.whl packages/dist/mlx_littlebit_lm-*.whl
```

Then the usual imports work, plus LittleBit:

```python
import mlx.core as mx
import mlx.nn as nn
import mlx_lm

nn.LittleBitPackedLinear

model, tokenizer = mlx_lm.load("models/qwen3-8b-littlebit")
```

CLI:

```bash
mlx_lm.generate --model models/qwen3-8b-littlebit --prompt "Hello" --max-tokens 64
MLX_LITTLEBIT_HEAD_BITS=8 mlx_lm.generate --model ... # near-lossless speed-up
```

## Caveats

- **Distribution names ≠ import names.** `mlx-littlebit` provides `mlx` and
  `mlx-littlebit-lm` provides `mlx_lm`, but pip metadata does not advertise
  that they satisfy a requirement named `mlx` / `mlx-lm`. Other packages that
  declare `mlx>=...` dependencies may try to pull upstream `mlx`; install with
  `--no-deps` in that case. If you prefer dependency transparency, change the
  `name` fields in the two `pyproject.toml` files to `mlx` / `mlx-lm` and
  rebuild.
- `mlx-metal` is declared as a dependency of both distributions (Darwin only):
  it provides `mlx/lib/libmlx.dylib` and `mlx/lib/mlx.metallib`, which
  `mlx.core` loads from `mlx/lib/`. In a normal `pip install` it is pulled into
  the same environment automatically. If it is *also* visible from another
  layer (for example a venv created with `--system-site-packages`), pip may
  consider the requirement already satisfied and skip it — the dylibs then
  live outside the venv's `mlx/` and `import mlx.core` fails with
  `Library not loaded: @rpath/libmlx.dylib`. Fix by installing it into the venv
  explicitly: `pip install --force-reinstall --no-deps mlx-metal==0.32.4`.
- The bundled `core.so` matches the Python ABI used at build time.
- Upstream MLX/mlx-lm are MIT; LittleBit layer/kernel code is derived from
  `littlebit_mlx` (CC BY-NC 4.0). `NOTICE-littlebit.md` is included in both
  distributions.
