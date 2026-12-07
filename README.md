# mlx-littlebit

[![CI](https://github.com/Om1f/mlx-littlebit/actions/workflows/ci.yml/badge.svg)](https://github.com/Om1f/mlx-littlebit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/mlx-littlebit.svg)](https://pypi.org/project/mlx-littlebit/)
[![License: MIT + CC BY-NC 4.0](https://img.shields.io/badge/license-MIT%20%2B%20CC--BY--NC%204.0-blue)](NOTICE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![MLX 0.32.4](https://img.shields.io/badge/MLX-0.32.4-orange)](https://github.com/ml-explore/mlx)

**An 8B LLM in 1.19 GB of RAM at ~55 tok/s on a 16 GB Mac.** LittleBit keeps
the binary factors bit-packed and evaluates them directly in Metal; this
package brings the layer, the loader and the training path (QAT + LoRA) to
the MLX / mlx-lm stack.

Run **Samsung Labs [LittleBit](https://github.com/SamsungLabs/LittleBit)**
sub‑1‑bit quantized models with **MLX** on Apple Silicon.

LittleBit factorizes every dense weight into two binarized low‑rank factors and
per‑channel scale vectors:

```
W ≈ diag(u1) · U · diag(u2·v1) · V · diag(v2),     U, V ∈ {-1, +1}
```

This package adds that layer type to the MLX Python stack and teaches
**mlx‑lm** to load LittleBit checkpoints (`config.json` +
`littlebit_config.json` + bit‑packed safetensors) directly, so the usual
`mlx_lm.load(...)` / `mlx_lm.generate(...)` workflow just works.

> Scope: this is a **Python‑level MLX extension** (`mlx.core` ops, a custom
> `mx.fast.metal_kernel`, and an mlx‑lm loader hook). It does not add a new
> built‑in C++ quantization mode to `libmlx`, but packed mode does execute the
> matmul directly on the packed bits in Metal. Packed mode is the default;
> folding is available with `fold=True` (or `MLX_LITTLEBIT_PACKED=0`) and
> matches the reference `fold_for_inference` path.

## Install

```bash
pip install mlx-littlebit
```

For development from a source checkout:

```bash
git clone https://github.com/Om1f/mlx-littlebit
cd mlx-littlebit
pip install -e ".[test]"
```

Requires `mlx` and `mlx-lm` (tested with mlx 0.32.4 / mlx-lm 0.32.0; both are
declared dependencies), and `safetensors` (already pulled in by mlx-lm).

## Quick start

LittleBit support is built into the MLX / mlx-lm frontends: install the
[`mlx-littlebit-lm`](https://pypi.org/project/mlx-littlebit-lm/) drop-in (or
build the distributions under [`packages/`](packages/README.md), or use a
source tree from [`integration/`](integration/README.md)). With those, the
ordinary mlx-lm API just works — no monkeypatching, `.pth` hook or environment
variable:

```bash
pip uninstall -y mlx-lm && pip install mlx-littlebit-lm
```

```python
from mlx_lm import load, generate

model, tokenizer = load("path/to/littlebit-checkpoint")
print(generate(model, tokenizer, prompt="Merhaba", max_tokens=64))
```

If you use the standalone `mlx_littlebit` package on top of stock `mlx_lm`,
the same entry points are available through the package itself:

```python
import mlx_littlebit

model, config = mlx_littlebit.load_model("path/to/littlebit-checkpoint")
model, tokenizer = mlx_littlebit.load("path/to/littlebit-checkpoint")
```

`mlx_littlebit.patch()` still exists for applications that must keep the stock
`mlx_lm` modules, but it is no longer the recommended or primary path.

## Interactive chat

[`examples/chat.py`](examples/chat.py) is a small streaming REPL. It works from
any directory and with either install path (standalone package or drop-in
distributions):

```bash
python examples/chat.py models/qwen3-8b-littlebit                 # packed, 2.98 GB
python examples/chat.py models/qwen3-8b-littlebit --head-bits 8   # 1.81 GB, ~47.5 tok/s
python examples/chat.py LittleBitLLM/littlebit-qwen3-8b-0.55bpw   # HF repo id
```

It prints each token as it arrives and a `tokens / tok/s / peak GB` line after
every reply. `--max-tokens`, `--temp` and `--fold` are available as flags.

## Direct loading

```python
from mlx_littlebit import load_model

model, config = load_model("path/to/littlebit-checkpoint")   # or "org/repo"
print(config["littlebit"])      # eff_bit, split_dim, residual, converted_layers, ...
```

## Use `nn.LittleBitLinear` directly

With the drop-in `mlx-littlebit` distribution (or the embedded MLX source
tree), both layers are already exported from `mlx.nn`. With the standalone
package they live at `mlx_littlebit.LittleBitLinear` / `LittleBitPackedLinear`
(or become available on `mlx.nn` after the legacy `patch_mlx()`):

```python
import mlx.core as mx
import mlx.nn as nn   # drop-in mlx-littlebit provides the exports

layer = nn.LittleBitLinear(input_dims=4096, output_dims=4096, hidden_dims=160)
layer.W_in = ...   # (hidden_dims, input_dims)  = diag(v1) V diag(v2)
layer.W_out = ...  # (output_dims, hidden_dims) = diag(u1) U diag(u2)
y = layer(mx.zeros((1, 4096)))
```

Binary packing utilities are available too:

```python
packed = mlx_littlebit.pack_binary(mx.array([[-1, 1, 1, -1]]))   # int32 words, LSB first
binary = mlx_littlebit.unpack_binary(packed, [1, 4])             # float32 {-1, +1}
```

## Packed mode: Metal kernels on the bits

**Packed is the default** (v0.5): the binary factors stay bit-packed and are
evaluated directly by two Metal kernels (`mlx_littlebit/kernels.py`). This uses
~3× less memory than folding and is faster at decode. Folding into dense
`W_in`/`W_out` remains available with `fold=True` / `MLX_LITTLEBIT_PACKED=0`.

* **Decode** (`M ≤ 8` rows): one SIMD group per output row, fully parallel over
  the output dimension, with 4-word unrolled bit extraction and fp32
  accumulation.
* **Prefill** (many rows): a tiled 64×64 `simdgroup_matrix` GEMM. Each packed
  word is unpacked once into threadgroup memory and reused by all 64 tokens of
  the tile; the `v2`, `v1·u2` and `u1` scales and the main+residual branch sum
  are fused into the two launches. No dense copy of the weights is ever made.

```bash
# packed (default)
python scripts/run_real_model.py models/qwen3-8b-littlebit 16

# folded dense bf16 (~10 GB)
MLX_LITTLEBIT_PACKED=0 python scripts/run_real_model.py models/qwen3-8b-littlebit 16
```

```python
from mlx_littlebit import load_model
model, config = load_model("path/to/littlebit-checkpoint")          # packed
model, config = load_model("path/to/littlebit-checkpoint", fold=True)  # folded
```

| 8B checkpoint, 16 GB Mac | Folded (dense bf16) | Packed (Metal, default) | Packed + 8-bit head | Packed + 4-bit head |
|---|---:|---:|---:|---:|
| Resident memory | 9.91 GB | 2.98 GB | **1.81 GB** | **1.19 GB** |
| Load time | 5.1 s | 1.9 s | **0.6 s** | **0.6 s** |
| Decode speed | ~9–10 tok/s | ~36.5 tok/s | **~47.5 tok/s** | **~55 tok/s** |
| Prefill speed (~1.1k tokens) | 416 tok/s | 380 tok/s | ~383 tok/s | ~383 tok/s |
| Perplexity (README, 2847 tokens) | 156.32 | 156.41 | 156.39 | 159.96 |

Packed decode is ~3.5× faster than folded because each step reads ~3 GB of
weights instead of ~10 GB. LittleBit leaves the token embeddings and `lm_head`
dense, and on Qwen3-8B's 152k vocabulary they are **~2.5 GB of the 2.98 GB**.
Quantizing them with mlx-lm's group quantization (opt-in) removes most of the
remaining decode bandwidth:

```bash
# 8-bit head: near-lossless (+0.05% PPL here), ~+30% decode over packed
MLX_LITTLEBIT_HEAD_BITS=8 python -m mlx_littlebit.benchmark models/qwen3-8b-littlebit --mode packed

# 4-bit head: fastest, ~+2.3% PPL
python -m mlx_littlebit.benchmark models/qwen3-8b-littlebit --mode packed --head-bits 4
```

Same via the loader: `load_model(path, head_bits=8)` (packed default).
Prefill stays within ~10% of the folded bf16 path while using a third of the
memory.

## Benchmark & perplexity CLIs

```bash
# Compare folded vs packed (load time, active/peak RAM, prefill & decode tok/s)
python -m mlx_littlebit.benchmark models/qwen3-8b-littlebit --mode both

# Evaluate sliding-window perplexity
python -m mlx_littlebit.perplexity models/qwen3-8b-littlebit --packed
```

## Convert to a plain dense MLX model

If you want plain upstream mlx-lm (without LittleBit support) to load the
model, merge each folded layer
into a dense weight `W = W_out @ W_in`:

```bash
python -m mlx_littlebit.convert --src ./littlebit-model --dst ./dense-model --tie-embeddings
```

This keeps the model runnable but gives up the low‑rank / low‑bit memory
savings. The runtime loader keeps them. `--dtype float32|float16|bfloat16`
controls the output dtype (default `bfloat16`), and `--tie-embeddings` drops
redundant `lm_head.weight` when `model.embed_tokens.weight` is present.

The conversion is **streaming**: each source tensor is read directly from its
safetensors shard, folded, and appended to an output shard that is flushed to
disk, so peak memory is roughly one folded layer plus `--max-shard-bytes`
(default 2 GiB) instead of the whole dense model. The artifact itself is still
the full dense size — ~16 GB for an 8B model — so on a 16 GB machine prefer
packed (~3 GB) or `fold=True` (~10 GB); dense conversion is for compatibility
with stock mlx-lm on larger machines.

## Verified on a real checkpoint

Tested end-to-end on [`LittleBitLLM/littlebit-qwen3-8b-0.55bpw`](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw)
(Qwen3-8B, LittleBit-2, 0.55 bpw, residual, 252 quantized linears) on a 16 GB
Apple Silicon machine:

```bash
python scripts/run_real_model.py models/qwen3-8b-littlebit 16
```

| Metric (packed default) | Result |
|---|---|
| Load time | ~1.9 s |
| Converted layers | 252 LittleBit layers |
| Resident model memory | 2.98 GB |
| Decode speed | ~36.5 tok/s |
| Perplexity on a 138-token passage | **13.55** (random ≈ vocab size, 151936) |
| Raw completion | fluent English |

Folded mode (`fold=True` / `MLX_LITTLEBIT_PACKED=0`) uses 9.91 GB and runs at
~10 tok/s with the same 13.51 perplexity. With head quantization, packed mode
reaches ~47.5 tok/s at 1.81 GB (8-bit) or ~55 tok/s at 1.19 GB (4-bit;
README-corpus PPL 156.32 → 159.96, +2.3%).

The checkpoint is an early 0.5-epoch distillation (model card: WikiText-2 PPL
24.48, ARC-Easy 44.4 vs 83.5 for the FP base), so its factual accuracy is
visibly degraded while fluency is intact — e.g. `"Q: What is the capital of
France?\nA:"` → *"France is the capital of France. The capital of France is
Paris..."*. That is the checkpoint's quality, not a loading artifact: the low
perplexity confirms the weights are reconstructed correctly.

## How loading works

For every `nn.Linear` in the instantiated mlx‑lm architecture, the loader looks
for `<path>.U_packed` / `<path>.V_packed` (plus `*_shape` metadata) and the
scale vectors `u1, u2, v1, v2`. When found it

1. unpacks the `{-1,+1}` latent factors (`int32`/`uint32`, 32 values/word, LSB first),
2. by default keeps the packed factors and builds a `LittleBitPackedLinear`
   evaluated by the Metal kernels; with `fold=True` it instead folds the
   scales into `W_in`/`W_out` (stacking the optional residual pair along the
   hidden dimension, which makes `main + residual` one pair of matmuls),
3. replaces the module and loads the remaining tensors (embeddings, norms,
   `lm_head`, biases) as usual.

Because detection is per layer, no architecture list is hard‑coded. It works
for any mlx‑lm model whose module paths match the Hugging Face checkpoint —
e.g. **Llama 2/3, Qwen2.5/Qwen3, Gemma 2/3**. The legacy unpacked format
(`<path>.U` / `<path>.V` stored as float tensors) is also supported.

## First-class MLX / mlx-lm integration

`integration/` contains patches that embed the runtime directly into the MLX
and mlx-lm source trees (pinned to `mlx v0.32.4` and `mlx-lm v0.32.0`):

- `mlx.nn.LittleBitLinear` / `mlx.nn.LittleBitPackedLinear` exported from the
  MLX source tree (Python-level, uses `mx.fast.metal_kernel`; no C++ rebuild),
- `mlx_lm.utils.load_model` dispatches LittleBit checkpoints natively, so
  stock `mlx_lm.generate --model <checkpoint>` works without monkeypatching,
  `.pth` hooks or environment variables.

See [`integration/README.md`](integration/README.md) for apply/test commands
and the option precedence (`fold`, `head_bits` via config or env).

### Drop-in packages

[`mlx-littlebit-lm`](https://pypi.org/project/mlx-littlebit-lm/) replaces the
`mlx_lm` package on top of the **stock** `mlx` / `mlx-metal`, so
`mlx_lm.load` / `mlx_lm.generate` and every CLI understand LittleBit
checkpoints natively:

```bash
pip uninstall -y mlx-lm       # keep upstream mlx / mlx-metal
pip install mlx-littlebit-lm
```

The optional `mlx-littlebit-mlx` distribution additionally replaces the `mlx`
frontend and exports `mlx.nn.LittleBitLinear` / `LittleBitPackedLinear`. It
bundles the `mlx.core` extension of the machine it was built on, so build it
locally with `./packages/build_wheels.sh` rather than installing from PyPI:

| Distribution | Import | Replaces | Install |
|---|---|---|---|
| `mlx-littlebit` | `mlx_littlebit` | — | `pip install mlx-littlebit` |
| `mlx-littlebit-lm` | `mlx_lm` | `mlx-lm` and all its CLIs | `pip install mlx-littlebit-lm` |
| `mlx-littlebit-mlx` | `mlx` | the `mlx` frontend + `core.so` | build from `packages/` |

See [`packages/README.md`](packages/README.md) for build steps and caveats
(distribution names vs import names, ABI-specific `core.so`).

## Quantization, QAT and LoRA

The binary factors are not only an inference format: the same parameterization
can be trained. `mlx_littlebit.training` provides the building blocks and
leaves the training loop to you (there is deliberately no monolithic
`qat()` function).

There are no `*_littlebit_*` variants of the standard mlx-lm entry points.
`load`, `load_model`, `save`, `save_model`, `quantize_model` and
`dequantize_model` inspect the checkpoint/models they are given and route to
the LittleBit implementation only when it applies; otherwise the original
mlx-lm code runs unchanged. With the drop-in packages or the embedded
mlx-lm build the same holds for `mlx_lm.utils.*` and `mlx_lm.load/save`; the
legacy `mlx_littlebit.patch()` provides the same dispatch for a stock mlx-lm.

Quantization is a choice, so it takes mlx-lm's existing `mode` argument
rather than inferring: `mode="littlebit"` selects this format, while
`mode="affine"` / `"mxfp4"` / ... keep the stock path. A bare
`quantize_model(model)` is rejected so the mode is never silently ignored. LittleBit options can
come from the config dict, mirroring mlx-lm's signature:
`quantize_model(model, {"eff_bit": 0.55, "residual": True}, None, None,
mode="littlebit")`.

### Quantize a dense model

```bash
python -m mlx_littlebit.quantize --model ./dense-model --dst ./littlebit-model \
    --eff-bit 0.55 --residual
```

```python
import mlx_littlebit as lb

model, tokenizer = mlx_lm.load("dense-model")
model, littlebit_config = lb.quantize_model(
    model, mode="littlebit", eff_bit=0.55, residual=True
)
lb.save_model("littlebit-model", model)   # same name/signature as mlx_lm
```

Every `nn.Linear` (including an already `nn.QuantizedLinear` layer, which is
dequantized first) becomes a `LittleBitTrainableLinear` initialized from a
truncated (randomized) SVD of its weight; embeddings, norms and `lm_head` stay
dense, exactly like the reference checkpoints. `split_dim` can be given
explicitly instead of a bit budget.

Models loaded with `head_bits` (group-quantized embeddings/`lm_head`) can be
saved again: `save_model`/`save` record the quantization settings in
`config.json` and the loader recreates the quantized modules before loading
their weights. If a checkpoint already carries `config["quantization"]`, that
layout wins over a new `head_bits` argument.

`littlebit_config.json` reports `eff_bit` per factor pair and
`eff_bit_total` including the residual pair.

### QAT

```python
import mlx.optimizers as optim
import mlx.nn as nn
import mlx_littlebit as lb

lb.prepare_qat(model)          # freeze all, unfreeze U/V + scales, enable QAT

def loss_fn(model, batch):
    logits = model(batch[:, :-1])
    return mx.mean(nn.losses.cross_entropy(logits, batch[:, 1:]))

value_and_grad = nn.value_and_grad(model, loss_fn)
optimizer = optim.AdamW(learning_rate=1e-4)

for batch in loader:
    loss, grads = value_and_grad(model, batch)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)
```

`prepare_qat` makes `model.trainable_parameters()` contain exactly the
quantization-aware parameters, so any MLX optimizer and loss work unchanged.
The forward pass binarizes the latent factors with the reference SmoothSign
surrogate gradient (`alpha=100`); pass `quant_func="STEBinary"` to
`quantize_model` for a straight-through identity instead. `set_qat(model,
False)` switches to the plain low-rank pair for a warm-up phase.
`save`/`save_model` then write the standard `U_packed`/`V_packed` layout
automatically, because the model contains LittleBit layers.

Initialization can use LittleBit-2's joint ITQ rotation
(`quantize_model(..., use_itq=True)`). On Qwen3-0.6B it lowered the perplexity
after 200 QAT steps from 1521 to 1179 (three seeds, geometric mean) for about
16 s of extra initialization; the same flags are available on the CLI
(`--use-itq`, `--itq-n-iter`, `--quant-func`).

### LoRA (and QAT + LoRA)

The base layers expose `to_lora`, which is exactly the hook mlx-lm's tuner
looks for, so stock LoRA works on LittleBit models:

```python
from mlx_lm.tuner.utils import linear_to_lora_layers

linear_to_lora_layers(
    model, num_layers=8, config={"rank": 8, "scale": 20.0, "dropout": 0.0}
)
# or: lb.apply_lora(model, r=8, scale=20.0, num_layers=8)
```

Adapters keep the standard `lora_a`/`lora_b` names/shapes, so mlx-lm's adapter
save/load and `fuse()` work. For QAT+LoRA, call `prepare_qat` first and then
`apply_lora`; the base factors and the adapters are both trainable.

### Fine-tune an existing LittleBit checkpoint

```python
model, config = lb.load_model("littlebit-model")
lb.dequantize_model(model)     # packed bits -> trainable latents
lb.prepare_qat(model)
```

### End-to-end example: 0.6B model + WikiText-2

[`scripts/qat_wikitext.py`](scripts/qat_wikitext.py) runs the whole lifecycle:
download a model from the Hub, quantize it to LittleBit, run QAT on
WikiText-2 and save a loadable LittleBit checkpoint.

```bash
pip install -e ".[train]"   # adds `datasets` for WikiText-2

# defaults: Qwen3-0.6B-bf16, eff_bit 0.55 + residual, 200 steps x 512 tokens
python scripts/qat_wikitext.py

# quick smoke test
python scripts/qat_wikitext.py --steps 5 --seq-len 128 --grad-accum 1 \
    --eval-batches 1 --log-every 1 --max-train-tokens 20000

# quantize only (no training)
python scripts/qat_wikitext.py --quantize-only
```

Useful flags: `--model`, `--eff-bit`, `--split-dim`, `--no-residual`,
`--dtype float32` (cleaner gradients, more memory), `--steps`, `--lr`,
`--batch-size`, `--grad-accum`, `--seq-len`, `--baseline` (dense PPL before
quantization), `--out`.

On a 16 GB M-series machine the 0.6B model is quantized in ~14 s. The SVD+sign
initialization at 0.55 bpw is deliberately coarse, so the pre-QAT loss is high;
QAT recovers quickly (measured on the demo corpus: loss 18.75 → 2.53 in 30
steps at sequence length 128, ~1.1 s/step). Load the result with
`mlx_littlebit.load_model(path)`, or plain `mlx_lm.load(path)` with the
drop-in packages (only a stock mlx-lm still needs the legacy `patch()`).

Notes: with `residual=True` the bit rate is roughly twice the `eff_bit` budget
(two factor pairs), and a `split_dim` derived from `eff_bit` is rounded to a
multiple of 32 for packing efficiency.

QAT memory scales with the *bits*, not the packed bytes: every binary bit
becomes one float parameter, so the trainable latents cost ~32× (fp32) or
~16× (bf16) the packed factor size. The 8B 0.55 bpw checkpoint has ~0.65 GB of
packed factors, i.e. ~10 GB of bf16 latents before activations and optimizer
state — QAT is comfortable for ≤1–2B models on a 16 GB machine. For larger
models, prefer LoRA on top of the packed checkpoint (the base stays packed and
the adapters are tiny).

## Notes & limitations

* **Memory**: folded `W_in`/`W_out` are dense `(hidden, in)` / `(out, hidden)`
  matrices. At very low bit budgets (0.1–0.5 bpw) `hidden = split_dim` is small,
  so this is far smaller than the dense model; at ~1 bpw it approaches the
  dense parameter count, same as the reference `fold_for_inference` path.
  Packed mode is the default (`fold=False`); on the 8B checkpoint it is 2.98 GB
  instead of 9.91 GB and also faster at decode, since decode is
  memory-bandwidth-bound. Pass `fold=True` when you explicitly want dense
  folded weights.
* **Kernel scope**: decode uses a per-output-row SIMD-group GEMV (fully
  parallel over the output dimension); prefill uses a 64×64 tiled
  `simdgroup_matrix` GEMM that reuses each unpacked weight word across 64
  tokens. On the 8B checkpoint the packed path is close to folded bf16 at
  prefill and ~3.5× faster at decode (up to ~5.5× with a 4-bit head).
* **dtype**: checkpoints written by the LittleBit trainer are `bfloat16`
  (`main.py` converts non‑packed float32 tensors to bf16), and bf16 folding is
  numerically safe. The loader picks the layer dtype from the checkpoint's
  dense weights (embeddings/head/norm), not from the scale tensors, so a
  checkpoint with float32 scales no longer makes every layer run in float32.
  `float16` checkpoints are executed as `bfloat16` for LittleBit layers: the
  packed path has no power-of-two scale balancing, and fp16 scale products can
  overflow to inf/nan.
* **Strictness**: the loader uses `strict=True` by default, so any key the
  architecture mapping cannot consume raises an error instead of silently
  loading a partially initialized model.

## Tests

```bash
pytest -q
# or: python tests/run_tests.py
```

The suite includes an independent NumPy reimplementation of the reference
packer/fold math, an end‑to‑end test that writes a synthetic LittleBit Llama
checkpoint, loads it through the LittleBit-aware
`mlx_lm.utils.load_model`, and compares logits against the mathematically
equivalent dense model. `tests/test_reference.py` additionally checks packed
and folded layers, tiny Llama/Qwen3/Phi-3 models and QAT forward/gradients
against tensors produced by the original PyTorch LittleBit code
(`tests/fixtures/`, ~5 MB).

## License

Package metadata declares `MIT AND CC-BY-NC-4.0`: the MLX/mlx-lm integration
code is MIT, while the LittleBit layer/kernel code and derivative work are
CC BY‑NC 4.0 (non-commercial). The LittleBit reference project is CC BY‑NC 4.0. The tiled-GEMM/GEMV Metal
kernels in `mlx_littlebit/kernels.py` are adapted from the `littlebit_mlx`
port (see `NOTICE`), which is also CC BY‑NC 4.0. Check the upstream license
before redistributing this package, weights, or other derived work.
