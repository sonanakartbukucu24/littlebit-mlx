# Embedding LittleBit into MLX and mlx-lm

This directory contains patches that turn the `mlx_littlebit` package into a
first-class part of the MLX and mlx-lm Python source trees.

Pinned upstream bases:

| Tree | Tag | Commit |
|---|---|---|
| [ml-explore/mlx](https://github.com/ml-explore/mlx) | `v0.32.4` | `36969c094354086e15d2a327a9c50feb20b9cf11` |
| [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) | `v0.32.0` | `a9bd8af5c02118882af735cef60705d2efce9fd0` |

## What the patches add

### MLX (`mlx-v0.32.4-littlebit.patch`)

- `python/mlx/nn/layers/littlebit.py` — public module.
- `python/mlx/nn/layers/littlebit_impl/` — LittleBit layers, binary packing,
  the decode GEMV / tiled prefill Metal kernels, and `training.py`
  (STE-QAT layer, SVD initialization, LoRA adapter, checkpoint export).
- `python/mlx/nn/layers/__init__.py` — exports, so `mlx.nn.LittleBitLinear`,
  `mlx.nn.LittleBitPackedLinear`, `mlx.nn.FusedLittleBitPackedLinear` and the
  training helpers (`mlx.nn.LittleBitTrainableLinear`, `quantize_model`,
  `prepare_qat`, `apply_lora`, ...) exist.
- `NOTICE-littlebit.md` — license/attribution.

This is **Python-level**: it uses `mx.fast.metal_kernel`, so no C++ rebuild is
needed. It does not add a new `mx.quantize` mode or a `QuantizedMatmul`
primitive; a native C++ mode would touch the mode enum, a new primitive, ops,
bindings and the Metal/CPU backends.

### mlx-lm (`mlx-lm-v0.32.0-littlebit.patch`)

- `mlx_lm/littlebit/` — detection, loader, layers, packing, kernels, the
  dense-conversion helper, and `training.py` (quantization to LittleBit, QAT
  freeze/unfreeze helpers, LoRA adapters, LittleBit checkpoint export).
- `mlx_lm/utils.py` — `load_model` (already), and now `save_model` /
  `dequantize_model` inspect the checkpoint/model and route to LittleBit when
  applicable; every other model keeps the stock code path.
- `mlx_lm/utils.py` — `load_model` delegates to the LittleBit loader when the
  checkpoint is detected (`littlebit_config.json`, `quant_mod`, or a
  `quant_method` of `littlebit`). Detection is config/file based on this hot
  path; the safetensors-header fallback is skipped.
- `tests/test_littlebit.py` — detection, packed/folded parity, config-driven
  mode, head quantization, fused-qkv mapping and conversion tests.
- `NOTICE-littlebit.md` — license/attribution.

Because every CLI (`mlx_lm.generate`, `chat`, `server`, `convert`, ...) goes
through `load_model`, they all work without monkeypatching, `.pth` hooks or
environment variables:

```bash
mlx_lm.generate --model models/qwen3-8b-littlebit --prompt "Hello" --max-tokens 64
```

## Apply

```bash
./integration/apply.sh /path/to/work
# or manually:
git clone --depth 1 --branch v0.32.4 https://github.com/ml-explore/mlx.git work/mlx-src
git -C work/mlx-src apply integration/patches/mlx-v0.32.4-littlebit.patch
git clone --depth 1 --branch v0.32.0 https://github.com/ml-explore/mlx-lm.git work/mlx-lm-src
git -C work/mlx-lm-src apply integration/patches/mlx-lm-v0.32.0-littlebit.patch
printf '__version__ = "0.32.0"\n' > work/mlx-lm-src/mlx_lm/_version.py  # setuptools_scm normally generates this
```

`mlx_lm/_version.py` is gitignored upstream; a plain `PYTHONPATH` checkout
needs it, or use `pip install -e work/mlx-lm-src` (setuptools_scm creates it).

## Use without rebuilding MLX

The `mlx` package is a namespace package: `mlx.core` (the compiled extension)
can come from the installed wheel while the Python layers come from the patched
source tree.

```bash
PYTHONPATH=/path/to/work/mlx-src/python:/path/to/work/mlx-lm-src \
  python -c "import mlx.nn as nn; print(nn.LittleBitPackedLinear)"
```

```bash
PYTHONPATH=/path/to/work/mlx-src/python:/path/to/work/mlx-lm-src \
  MLX_LITTLEBIT_HEAD_BITS=8 \
  mlx_lm.generate --model models/qwen3-8b-littlebit \
                  --prompt "The capital of France is" --max-tokens 32
```

## Options

Precedence for each option: explicit argument > environment variable >
`littlebit_config.json` / `config.json` key > default.

| Option | Env | Config key | Default |
|---|---|---|---|
| packed/folded | `MLX_LITTLEBIT_PACKED=0/1` | `"fold": false/true` | packed |
| head quantization | `MLX_LITTLEBIT_HEAD_BITS=8` | `"head_bits": 8` | off |
| head group size | — | `"head_group_size": 64` | 64 |

## Tests

```bash
# mlx-lm source tree
cd work/mlx-lm-src && PYTHONPATH=$PWD python -m pytest -q tests/test_littlebit.py

# MLX layers
cd work/mlx-src && PYTHONPATH=$PWD/python python -m pytest -q python/tests  # if using the full build
```

The vendored end-to-end tests build a synthetic LittleBit Llama checkpoint and
compare logits against the mathematically equivalent dense model. The real 8B
checkpoint test is skipped unless `MLXLM_LITTLEBIT_MODEL` or
`models/qwen3-8b-littlebit` is present.

## License

Upstream MLX and mlx-lm are MIT (Apple Inc.). The LittleBit layer/kernel code
is derived from `littlebit_mlx` (CC BY-NC 4.0), which derives from Samsung
Labs' LittleBit. The adapted files remain subject to CC BY-NC 4.0; the
`NOTICE-littlebit.md` files in both patched trees must be kept. Review the
upstream terms before redistributing binaries, weights or derived work.
