# littlebit-mlx

**[English](#english)** · **[Türkçe](#türkçe)**

---

## English

An **MLX** port of [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) (NeurIPS 2025 / ICML 2026) for Apple Silicon. It loads checkpoints trained by the original PyTorch/CUDA code directly, without conversion, runs them on the GPU through Metal kernels that read the 1-bit packed weights, and can also train LittleBit models on a Mac.

- **Small:** Qwen3-8B at 0.55 bits per weight takes 3.0 GB of weights, or 1.2 GB with 4-bit embeddings.
- **Fast:** about 33 tokens/s decode on an M4 (45 with 4-bit embeddings); the weights are never unpacked to a dense copy.
- **Same results as the original:** WikiText-2 perplexity 24.489 vs 24.475, ARC-Easy identical to six digits.

### Quick start

The easiest way is the [`mlx-lm-littlebit`](integrations/pypi/mlx-lm-littlebit/README.md) package from PyPI. It plugs into the official, unmodified mlx-lm, so its usual commands work with LittleBit models:

```bash
pip install mlx-lm-littlebit
mlx_lm.generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Hello"
```

It also trains LittleBit models (`mlx_lm.littlebit`), fine-tunes them with LoRA (`mlx_lm.lora`) and exports them to a dense MLX checkpoint. See [`integrations/`](integrations/README.md).

The rest of this README covers the standalone `littlebit_mlx` library in this folder: the port itself, its validation against the PyTorch code and its benchmarks.

### What was ported

The original repository has no custom `.cu` kernels. The CUDA-dependent parts are PyTorch's cuBLAS matmuls, the `cuda:{LOCAL_RANK}` device placement and the loading pipeline. Their MLX counterparts:

| PyTorch (original) | MLX (this port) |
|---|---|
| `quantization/modules/littlebit.py` → `LittleBitLinear.forward` | `littlebit_mlx/layers.py` → `LittleBitLinear` |
| `quantization/utils/binary_packer.py` (int32, lsb_first, −1→1) | `littlebit_mlx/packing.py` (same bit format) |
| Dense ±1 matmuls in cuBLAS | `littlebit_mlx/kernels.py`: Metal kernels on the packed bits: SIMD-group GEMVs for decode, a tiled `simdgroup_matrix` GEMM for prefill |
| `_compute_forward_fp16` (fp16 overflow guard) | fp32 accumulation in the kernels; power-of-two balancing in folded fp16 |
| `fold_for_inference()` | `mode="folded"` |
| `quant_util.load_quantized_model` + HF `AutoModel` | `littlebit_mlx/loader.py` + mlx-lm architectures |
| `PhiQKVSplitAttention` (q/k/v split) | `ConcatLinear` in place of mlx-lm's `qkv_proj` |
| `eval.py` (perplexity) | `littlebit_mlx/ppl.py` (same WikiText-2 and C4 windows) |
| `eval.py` (zero-shot, lm-eval) | `littlebit-lm evaluate` |
| `main.py`, `utils/kd_utils.py`, `utils/datautils.py` (QAT) | `littlebit_mlx/train.py` |
| Training path of `LittleBitLinear`, `binary.py` (SmoothSign / STE) | `littlebit_mlx/qat.py` |

`split_dim` and the residual pair are read from the tensor shapes. Packed (`*_packed` / `*_shape`) and legacy unpacked (float `U` / `V`) safetensors checkpoints are supported.

### Install

```bash
pip install .            # from this folder; also installs mlx, mlx-lm and tqdm
pip install ".[eval]"    # optional: read WikiText-2 without `datasets` (pandas, pyarrow)
```

This installs four commands: `littlebit-generate`, `littlebit-ppl`, `littlebit-lm` and `littlebit-train`. Each also runs as `python -m littlebit_mlx.<name>`.

### Usage

```bash
littlebit-generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "The capital of France is" --max-tokens 64
littlebit-ppl --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --dataset wikitext2   # or --dataset c4
```

If a checkpoint has no tokenizer files, add `--tokenizer <base model>` (or it is taken from `base_model.json`).

From Python:

```python
from mlx_lm import generate
from littlebit_mlx import load

model, tokenizer, config = load("LittleBitLLM/littlebit-qwen3-8b-0.55bpw", mode="packed", head_bits=None)
print(generate(model, tokenizer, prompt="Hello", max_tokens=50))
```

#### With mlx-lm tools

After `patch_mlx_lm()`, `mlx_lm.load(...)` recognises LittleBit checkpoints, so `mlx_lm.generate`, `stream_generate` and mlx-lm's chat, server and evaluation tools work unchanged. Other models load as before. The patch lives in the current process only.

```python
import littlebit_mlx
littlebit_mlx.patch_mlx_lm(mode="packed", head_bits=None)

from mlx_lm import load, generate
model, tokenizer = load("LittleBitLLM/littlebit-qwen3-8b-0.55bpw")
```

`littlebit-lm` applies the patch and runs an mlx-lm command; everything after the command name goes to mlx-lm:

```bash
littlebit-lm generate --model <checkpoint> --prompt "Hello"
littlebit-lm chat     --model <checkpoint>
littlebit-lm server   --model <checkpoint> --port 8080        # OpenAI-compatible API
littlebit-lm evaluate --model <checkpoint> --tasks arc_easy piqa # needs `pip install lm-eval`
```

- `evaluate` scores zero-shot tasks without a chat template, like the original `eval.py` (pass `--apply-chat-template` to change).
- Options come from the environment: `LITTLEBIT_MLX_MODE=packed|folded`, `LITTLEBIT_MLX_HEAD_BITS=4|6|8`, `LITTLEBIT_MLX_DTYPE=bfloat16|float16|float32`.
- With conda's `mpich` installed, plain `mlx_lm.server` / `mlx_lm.evaluate` abort in `mx.distributed.init()` (MLX expects Open MPI). `littlebit-lm` gives a single process MLX's one-process `ring` group, so it is not affected.

#### Modes

- **`packed`** (default): weights stay at 1 bit. Decode (≤ 8 tokens) runs two SIMD-group GEMVs per layer; the second one handles all branches of a row, the scale `u1` and the branch sum in one pass. Prefill runs a tiled GEMM that unpacks the bits tile by tile in threadgroup memory and multiplies on the 8×8 matrix units, with the `v2`, `v1·u2` and `u1` scales and the branch sum fused in. No dense copy of the weights is ever made.
- **`folded`**: the scales are folded into dense `W_in` / `W_out` at load time, like PyTorch's `fold_for_inference()`. Slightly faster prefill, 16× the weight memory. In fp16, each branch's `W_in` / `W_out` are rebalanced by a power of two (exact); a layer that still does not fit falls back to `packed` with a warning, as the original does not fold in fp16.
- **`head_bits`** (optional, not part of LittleBit): quantizes the embeddings and `lm_head`, which stay 16-bit in LittleBit and dominate decode bandwidth on large vocabularies.

### Training (QAT)

The MLX counterpart of the original `main.py` + `KDTrainer`; turns a dense model into a LittleBit model:

```bash
littlebit-train --model Qwen/Qwen3-0.6B --output ./qwen3-0.6b-littlebit \
    --dataset wikitext2 --eff-bit 0.55 --residual --use-itq --epochs 1 --lr 4e-5 --seq-len 1024
```

- **Student:** every `Linear` except `lm_head` becomes a `TrainableLittleBitLinear`, initialised by SVD; `--use-itq` is LittleBit-2's joint ITQ initialisation. Embeddings and `lm_head` are frozen and shared with the teacher. Norms and all LittleBit parameters train in fp32.
- **Binary factors:** `sign` in the forward pass, SmoothSign (α = 100) or STE gradient in the backward pass.
- **Loss:** KL between teacher and student logits (`batchmean`) + `--l2l-scale` × the sum of the hidden-state MSEs.
- **Optimiser:** AdamW (weight decay 0), linear warmup then cosine; gradient checkpointing per transformer block.
- **Data:** `wikitext2`, `c4` or `c4_wiki` (grouped in 1000-document batches as in the original), or `--text-file`.
- **Output:** a Hugging Face folder in the PyTorch LittleBit format. It loads in `littlebit_mlx` and in the original `load_quantized_model` / `eval.py` with the same logits.

Differences from the original: the SVD is exact (`mx.linalg.svd`) instead of the randomized `torch.svd_lowrank`, so the initial approximation is equal or slightly better; the sign of the scale vectors is fixed to positive (the product is unchanged).

Training on a Mac is for small models and for studying the method: Qwen3-0.6B runs at ~198 tokens/s and needs 10.2 GB at sequence length 1024. Training at a useful scale (hundreds of millions of tokens) is better done with the original code on NVIDIA GPUs.

### Inside mlx-lm

LittleBit can also run inside mlx-lm as a quantization method of its own, with an `mlx_lm.littlebit` training command. That code is in [`integrations/`](integrations/README.md), with its own README: a patch for an mlx-lm clone and the `mlx-lm-littlebit` pip package for the unmodified mlx-lm. The package (0.3.1) also adds LoRA, randomized SVD, faster mixed-precision training and export to a dense MLX checkpoint.

### Benchmarks

Apple M4, 16 GB, bf16, mlx 0.32.4, mlx-lm 0.32.2.

**One 4096×4096 layer** (`tests/bench.py`, 32 layers chained per evaluation):

| eff_bit | mode | decode, 1 token | prefill, 512 tokens | weight memory |
|---|---|---|---|---|
| 1.0 | packed | **112 µs** | 7.5 ms | **2.0 MiB** |
| 1.0 | folded | 370 µs | 6.4 ms | 31.3 MiB |
| 0.55 | packed | **70 µs** | 4.3 ms | **1.1 MiB** |
| 0.55 | folded | 206 µs | 3.5 ms | 17.1 MiB |
| 0.1 | packed | **37 µs** | 1.1 ms | **0.2 MiB** |
| 0.1 | folded | 40 µs | **0.6 ms** | 2.6 MiB |
| — | dense bf16 | 353 µs | 6.3 ms | 32 MiB |

**Decode, Qwen3-8B shapes** (36 layers, 0.55 bpw, residual; a random model with the checkpoint's exact shapes, since decode speed depends only on shapes; median of 3 runs of 128 tokens):

| | 16-bit head | 4-bit head | weight memory |
|---|---|---|---|
| this version | **32.5 tok/s** | **45.6 tok/s** | 2.99 / 1.20 GB |
| previous version | 30.2 tok/s | 40.2 tok/s | |

The second decode stage multiplies by `U`, whose inner dimension is the LittleBit rank (208–824 here), so each row reads only 7–26 packed words. The previous version gave each branch its own SIMD group and applied `u1` and the branch sum as separate GPU ops, which left each group almost no work. Now one SIMD group handles every branch of its row (`binary_matmul_sum`), with fully unrolled loops; without unrolling the accumulators spill out of registers and most of the gain is lost.

**Prefill, 2048 tokens, real checkpoints** (`tests/bench_prefill.py`):

| model | `packed` | `folded` |
|---|---|---|
| Qwen3-0.6B, 0.62 bpw | 902 ms (2270 tok/s) | 846 ms |
| Qwen3-8B, 0.55 bpw | 8.06 s (254 tok/s) | does not fit in 16 GB |

**Embeddings / `lm_head` quantization** (real checkpoints; decode measured with the previous version, see above for the current one):

| model | perplexity, 16-bit → 4-bit head | decode | weight memory |
|---|---|---|---|
| Qwen3-8B (WikiText-2, 40 windows) | 22.90 → 23.36 (+2.0 %) | 29.5 → 37.7 tok/s | 2.98 → 1.19 GB |
| Qwen3-0.6B (WikiText-2) | 36.13 → 36.74 (+1.7 %) | 106 → 104 tok/s | 0.35 → 0.12 GB |

**Against ordinary MLX quantization at similar memory** (`tests/bench_compare.py`, 2026-12-08, mlx 0.32.4, mlx-lm 0.32.2; whole WikiText-2 test set, 146 × 2048 tokens; decode is 128 tokens, median of 3 runs, measured with mlx-lm's own counter, so it is a little lower than the shape-only measurement above; the other models are the `mlx-community` quantizations):

| model | weights | WikiText-2 perplexity ↓ | decode | peak memory |
|---|---|---|---|---|
| Qwen3-0.6B 4-bit | 0.34 GB | 24.26 | 239 tok/s | 2.9 GB |
| Qwen3-1.7B 4-bit | 0.97 GB | 19.59 | 91 tok/s | 3.5 GB |
| **LittleBit Qwen3-8B 0.55 bpw, 4-bit head** | **1.19 GB** | 24.95 | 37 tok/s | 3.6 GB |
| Qwen3-4B 3-bit | 1.76 GB | 20.86 | 43 tok/s | 4.1 GB |
| Qwen3-4B 4-bit | 2.26 GB | 14.45 | 42 tok/s | 4.6 GB |
| **LittleBit Qwen3-8B 0.55 bpw, 16-bit head** | **2.97 GB** | 24.49 | 29 tok/s | 5.3 GB |
| Qwen3-8B 3-bit | 3.58 GB | 13.39 | 24 tok/s | 5.9 GB |
| Qwen3-8B 4-bit | 4.61 GB | 10.11 | 23 tok/s | 6.9 GB |

For the same 8B model, the LittleBit version (4-bit head) is 3.9× smaller and 1.6× faster than 4-bit. At the same memory, smaller 4-bit models have better perplexity with this checkpoint: that is a property of the method and the checkpoint, not of the port, which matches the original code (see Validation). Perplexity is one metric and this is one checkpoint.

### Validation

**Against the original PyTorch evaluation, real checkpoints:**

| checkpoint | metric | this port | original `eval.py` |
|---|---|---|---|
| [LittleBitLLM/littlebit-qwen3-8b-0.55bpw](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw) | WikiText-2 perplexity | 24.489 | 24.475 |
| same | C4 perplexity (same 256 windows as `get_c4`) | 32.091 | 32.098 |
| same | ARC-Easy acc / acc_norm (2376 questions) | 0.444024 / 0.406987 | 0.444024 / 0.406987 |
| [DaddyDevam/littlebit-qwen3-0.6b](https://huggingface.co/DaddyDevam/littlebit-qwen3-0.6b) | WikiText-2 perplexity | 36.13 | 36.18 (model card) |
| Qwen3-0.6B trained here (300 steps) | logits in the original `load_quantized_model` | — | same, relative difference 6e-7 |

**Test suite** (`python -m pytest tests/`, MLX only). `tests/fixtures/` (4.9 MB) holds references computed with the original PyTorch code and Hugging Face transformers; regenerate them with `sh tests/make_fixtures.sh /path/to/LittleBit /path/to/torch-python`.

Last run: 2026-12-08, Apple M4, mlx 0.32.4, mlx-lm 0.32.2, Python 3.13.9 — **11 passed in 2.2 s**.

| test | checks | result |
|---|---|---|
| `test_pack_roundtrip` | bit packing and unpacking | passed |
| `test_kernels_against_dense` | decode and prefill kernels vs a dense matmul (odd shapes, K not a multiple of 32) | passed |
| `test_stage2_sum_kernel` | fused stage-2 kernel: 1–3 branches, 1–8 tokens, fp32 and bf16 inputs | passed |
| `test_layers_match_pytorch` | original `LittleBitLinear` outputs: residual / no residual, bias, 0.1 bpw, ITQ; both modes; fp32 / bf16 / fp16; 1, 7, 40 tokens | passed (fp32 error ≤ 1e-5) |
| `test_models_match_transformers` | tiny Llama, Qwen3 and Phi-3 LittleBit checkpoints vs Hugging Face transformers logits of their dense equivalents | passed |
| `test_qat_forward_and_gradients_match_pytorch` | training: forward output and all gradients vs the original layer (SmoothSign and STE) | passed (error ≤ 1e-6) |
| `test_fp16_folded_balancing` | fp16 folding with scales far outside the fp16 range | passed |
| `test_fp16_folded_fallback_to_packed` | fallback to `packed` when folding is unsafe | passed |
| `test_mlx_lm_patch` | `mlx_lm.load` with LittleBit and with plain checkpoints | passed |
| `test_speed_decode` | packed decode / dense bf16 time, must be < 0.6 | passed (**0.19**) |
| `test_speed_prefill` | packed prefill / folded time, must be < 1.6 | passed (**1.21**) |

The speed tests are ratios to MLX's own matmul on the same machine, so they hold on any Apple GPU; a kernel that re-reads weights per token or runs on one threadgroup comes out more than 8× slower. Without a Metal GPU (e.g. CI virtual machines) the packed path and the speed tests are skipped. `.github/workflows/test.yml` runs the suite on GitHub Actions.

### Limitations

- Training memory: on a 16 GB Mac, Qwen3-0.6B is at the limit at sequence length 2048 (~15.7 GB) and fits at 1024. No DeepSpeed / multi-GPU counterpart.
- OPT is not supported (not in mlx-lm). Gemma 2/3 should work through mlx-lm but are untested.
- Runs on the Apple GPU (Metal); the Neural Engine is not used. No iOS / iPadOS build yet.
- `pytorch_model.bin` is not read; save the checkpoint as safetensors first.
- Prefill in `packed` mode is 5–20 % slower than `folded` (more at small ranks); the tiled kernel is not as tuned as MLX's own matmul.
- `littlebit-lm` replaces `mx.distributed` functions at run time in single-process runs; a future MLX release may need an update.

---

## Türkçe

[SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) (NeurIPS 2025 / ICML 2026) için Apple Silicon'da çalışan bir **MLX** portu. Orijinal PyTorch/CUDA koduyla eğitilmiş checkpoint'leri dönüştürmeden doğrudan yükler. Bunları 1-bit paketli ağırlıkları doğrudan okuyan Metal çekirdekleriyle GPU'da çalıştırır, ayrıca Mac'te LittleBit modeli eğitebilir.

- **Küçük:** 0.55 bit/ağırlıkta Qwen3-8B'nin ağırlıkları 3.0 GB, 4-bit embedding'lerle 1.2 GB.
- **Hızlı:** M4'te decode yaklaşık 33 token/s (4-bit embedding'lerle 45); ağırlıklar hiçbir zaman yoğun bir kopyaya açılmaz.
- **Orijinalle aynı sonuç:** WikiText-2 perplexity 24.489'a karşı 24.475, ARC-Easy altı haneye kadar aynı.

### Hızlı başlangıç

En kolay yol, PyPI'daki [`mlx-lm-littlebit`](integrations/pypi/mlx-lm-littlebit/README.md) paketi. Resmi ve değiştirilmemiş mlx-lm'e eklenir, böylece mlx-lm'in bilinen komutları LittleBit modelleriyle çalışır:

```bash
pip install mlx-lm-littlebit
mlx_lm.generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Merhaba"
```

Paket ayrıca LittleBit modeli eğitir (`mlx_lm.littlebit`), LoRA ile ince ayar yapar (`mlx_lm.lora`) ve modeli yoğun bir MLX checkpoint'ine dışa aktarır. Ayrıntılar [`integrations/`](integrations/README.md) klasöründe.

README'nin geri kalanı bu klasördeki bağımsız `littlebit_mlx` kütüphanesini anlatıyor: portun kendisi, PyTorch koduna karşı doğrulaması ve ölçümleri.

### Ne taşındı

Orijinal depoda özel bir `.cu` çekirdeği yok. CUDA'ya bağlı kısımlar şunlar: PyTorch'un cuBLAS matmul'ları, `cuda:{LOCAL_RANK}` cihaz yerleşimi ve yükleme hattı. MLX karşılıkları:

| PyTorch (orijinal) | MLX (bu port) |
|---|---|
| `quantization/modules/littlebit.py` → `LittleBitLinear.forward` | `littlebit_mlx/layers.py` → `LittleBitLinear` |
| `quantization/utils/binary_packer.py` (int32, lsb_first, −1→1) | `littlebit_mlx/packing.py` (aynı bit formatı) |
| cuBLAS'ta yoğun ±1 matmul | `littlebit_mlx/kernels.py`: paketli bitler üzerinde Metal çekirdekleri; decode için SIMD-group GEMV'ler, prefill için döşemeli `simdgroup_matrix` GEMM |
| `_compute_forward_fp16` (fp16 taşma önlemi) | Çekirdeklerde float32 toplama; fp16 `folded` modda 2'nin kuvvetiyle dengeleme |
| `fold_for_inference()` | `mode="folded"` |
| `quant_util.load_quantized_model` + HF `AutoModel` | `littlebit_mlx/loader.py` + mlx-lm mimarileri |
| `PhiQKVSplitAttention` (q/k/v ayrımı) | mlx-lm'in `qkv_proj` katmanı yerine `ConcatLinear` |
| `eval.py` (perplexity) | `littlebit_mlx/ppl.py` (aynı WikiText-2 ve C4 pencereleri) |
| `eval.py` (sıfır-atış, lm-eval) | `littlebit-lm evaluate` |
| `main.py`, `utils/kd_utils.py`, `utils/datautils.py` (QAT) | `littlebit_mlx/train.py` |
| `LittleBitLinear` eğitim yolu, `binary.py` (SmoothSign / STE) | `littlebit_mlx/qat.py` |

`split_dim` ve residual dal bilgisi tensör şekillerinden okunur. Paketli (`*_packed` / `*_shape`) ve eski, paketsiz (float `U` / `V`) safetensors checkpoint'leri desteklenir.

### Kurulum

```bash
pip install .            # bu klasörden; mlx, mlx-lm ve tqdm'i de kurar
pip install ".[eval]"    # isteğe bağlı: `datasets` olmadan WikiText-2 okumak için (pandas, pyarrow)
```

Kurulumla dört komut gelir: `littlebit-generate`, `littlebit-ppl`, `littlebit-lm` ve `littlebit-train`. Her biri `python -m littlebit_mlx.<ad>` ile de çalışır.

### Kullanım

```bash
littlebit-generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "The capital of France is" --max-tokens 64
littlebit-ppl --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --dataset wikitext2   # ya da --dataset c4
```

Checkpoint'te tokenizer dosyaları yoksa `--tokenizer <temel model>` ekleyin; `base_model.json` varsa tokenizer oradan alınır.

Python'dan:

```python
from mlx_lm import generate
from littlebit_mlx import load

model, tokenizer, config = load("LittleBitLLM/littlebit-qwen3-8b-0.55bpw", mode="packed", head_bits=None)
print(generate(model, tokenizer, prompt="Merhaba", max_tokens=50))
```

#### mlx-lm araçlarıyla

`patch_mlx_lm()` çağrıldıktan sonra `mlx_lm.load(...)` LittleBit checkpoint'lerini tanır. Böylece `mlx_lm.generate`, `stream_generate` ve mlx-lm'in sohbet, sunucu ve değerlendirme araçları değişiklik olmadan çalışır. Diğer modeller eskisi gibi yüklenir. Yama yalnızca o Python sürecinde geçerlidir.

```python
import littlebit_mlx
littlebit_mlx.patch_mlx_lm(mode="packed", head_bits=None)

from mlx_lm import load, generate
model, tokenizer = load("LittleBitLLM/littlebit-qwen3-8b-0.55bpw")
```

`littlebit-lm` yamayı uygulayıp bir mlx-lm komutunu çalıştırır; komut adından sonraki her şey mlx-lm'e aynen gider:

```bash
littlebit-lm generate --model <checkpoint> --prompt "Merhaba"
littlebit-lm chat     --model <checkpoint>
littlebit-lm server   --model <checkpoint> --port 8080        # OpenAI uyumlu API
littlebit-lm evaluate --model <checkpoint> --tasks arc_easy piqa # `pip install lm-eval` gerekir
```

- `evaluate`, orijinal `eval.py` gibi sıfır-atış görevlerini sohbet şablonu olmadan puanlar. Değiştirmek için `--apply-chat-template` verin.
- Ayarlar ortam değişkenleriyle verilir: `LITTLEBIT_MLX_MODE=packed|folded`, `LITTLEBIT_MLX_HEAD_BITS=4|6|8`, `LITTLEBIT_MLX_DTYPE=bfloat16|float16|float32`.
- Anaconda'da `mpich` kuruluysa düz `mlx_lm.server` ve `mlx_lm.evaluate`, `mx.distributed.init()` içinde çöker, çünkü MLX Open MPI bekler. `littlebit-lm` tek süreçte MLX'in tek kişilik `ring` grubunu kullandığı için bu sorunu yaşamaz.

#### Modlar

- **`packed`** (varsayılan): Ağırlıklar 1 bit olarak kalır.
  - Decode (≤ 8 token) katman başına iki SIMD-group GEMV ile yapılır. İkincisi bir satırın bütün dallarını, `u1` ölçeğini ve dal toplamını tek geçişte hesaplar.
  - Prefill'de döşemeli GEMM, bitleri threadgroup belleğinde döşeme döşeme açar ve 8×8 matris birimiyle çarpar. `v2`, `v1·u2`, `u1` ölçekleri ve dal toplamı çekirdeğin içindedir.
  - Ağırlıkların yoğun kopyası hiçbir zaman oluşmaz.
- **`folded`**: Ölçekler yükleme anında yoğun `W_in` / `W_out` matrislerine katlanır, PyTorch'taki `fold_for_inference()` gibi. Prefill biraz daha hızlıdır ama ağırlıklar 16 kat fazla bellek tutar. fp16'da her dalın `W_in` / `W_out` matrisleri 2'nin kuvvetiyle dengelenir; sonuç birebir aynı kalır. Dengelemeden sonra hâlâ sığmayan bir katman uyarıyla `packed` yola geçer, çünkü orijinal kod da fp16'da katlamaz.
- **`head_bits`** (isteğe bağlı, LittleBit'in parçası değil): Embedding ve `lm_head`'i kuantize eder. LittleBit bunları 16-bit bırakır; büyük sözlüklü modellerde decode'da okunan belleğin çoğu bunlardan gelir.

### Eğitim (QAT)

Orijinal `main.py` + `KDTrainer`'ın MLX karşılığı. Yoğun bir modelden LittleBit modeli üretir:

```bash
littlebit-train --model Qwen/Qwen3-0.6B --output ./qwen3-0.6b-littlebit \
    --dataset wikitext2 --eff-bit 0.55 --residual --use-itq --epochs 1 --lr 4e-5 --seq-len 1024
```

- **Öğrenci:** `lm_head` dışındaki tüm `Linear` katmanlar `TrainableLittleBitLinear` olur ve SVD ile başlatılır. `--use-itq`, LittleBit-2'nin ortak ITQ başlatmasıdır. Embedding ve `lm_head` dondurulur ve öğretmenle paylaşılır. Normlar ve bütün LittleBit parametreleri float32'de eğitilir.
- **İkili ağırlıklar:** İleri geçişte `sign`, geri geçişte SmoothSign (α = 100) ya da STE gradyanı kullanılır.
- **Kayıp:** Öğretmen ile öğrenci logit'leri arasında KL (`batchmean`) + `--l2l-scale` × katman çıktılarının MSE toplamı.
- **Optimizasyon:** AdamW (weight decay 0), doğrusal warmup ardından cosine; her transformer bloğunda gradient checkpointing.
- **Veri:** `wikitext2`, `c4` ya da `c4_wiki` (orijinaldeki gibi 1000 belgelik gruplar) ya da `--text-file`.
- **Çıktı:** PyTorch LittleBit formatında bir Hugging Face klasörü. Hem `littlebit_mlx` ile hem orijinal `load_quantized_model` / `eval.py` ile açılır ve aynı logit'leri verir.

Orijinalden farklar: SVD, rastgeleleştirilmiş `torch.svd_lowrank` yerine kesin (`mx.linalg.svd`); bu yüzden başlangıç yaklaşımı aynı ya da biraz daha iyi. Ölçek vektörlerinin işareti pozitife sabitlenir; çarpım değişmez.

Mac'te eğitim küçük modeller ve yöntemi incelemek içindir: Qwen3-0.6B ~198 token/s hızla eğitilir ve dizi uzunluğu 1024'te 10.2 GB bellek ister. Kullanılabilir ölçekte eğitim (yüz milyonlarca token) için orijinal kod ve NVIDIA GPU'lar daha uygundur.

### mlx-lm içinde

LittleBit, mlx-lm içinde de ayrı bir kuantizasyon yöntemi olarak, `mlx_lm.littlebit` eğitim komutuyla birlikte çalışabilir. O kod, kendi README'siyle [`integrations/`](integrations/README.md) klasöründe: bir mlx-lm klonu için patch ve değiştirilmemiş mlx-lm için `mlx-lm-littlebit` pip paketi. Paket (0.3.1) ayrıca LoRA, randomized SVD, daha hızlı karışık hassasiyetli eğitim ve yoğun bir MLX checkpoint'ine dışa aktarma ekler.

### Ölçümler

Apple M4, 16 GB, bf16, mlx 0.32.4, mlx-lm 0.32.2.

**Tek bir 4096×4096 katman** (`tests/bench.py`, her değerlendirmede 32 katman zincirli):

| eff_bit | mod | decode, 1 token | prefill, 512 token | ağırlık belleği |
|---|---|---|---|---|
| 1.0 | packed | **112 µs** | 7.5 ms | **2.0 MiB** |
| 1.0 | folded | 370 µs | 6.4 ms | 31.3 MiB |
| 0.55 | packed | **70 µs** | 4.3 ms | **1.1 MiB** |
| 0.55 | folded | 206 µs | 3.5 ms | 17.1 MiB |
| 0.1 | packed | **37 µs** | 1.1 ms | **0.2 MiB** |
| 0.1 | folded | 40 µs | **0.6 ms** | 2.6 MiB |
| — | yoğun bf16 | 353 µs | 6.3 ms | 32 MiB |

**Decode, Qwen3-8B boyutlarında** (36 katman, 0.55 bit, residual). Ölçüm, checkpoint'le birebir aynı boyutlarda rastgele ağırlıklı bir modelde yapıldı; decode hızı yalnızca boyutlara bağlıdır. 128 token'lık 3 çalıştırmanın ortancası:

| | 16-bit head | 4-bit head | ağırlık belleği |
|---|---|---|---|
| bu sürüm | **32.5 tok/s** | **45.6 tok/s** | 2.99 / 1.20 GB |
| önceki sürüm | 30.2 tok/s | 40.2 tok/s | |

Decode'un ikinci aşaması `U` ile çarpar. `U`'nun iç boyutu LittleBit rank'i olduğu için (burada 208–824) her satır yalnızca 7–26 paketli kelime okur. Önceki sürüm her dala ayrı bir SIMD grubu veriyor, `u1` çarpımını ve dal toplamını ayrı GPU işlemleriyle yapıyordu; bu yüzden gruplara neredeyse hiç iş kalmıyordu. Şimdi bir SIMD grubu satırının bütün dallarını hesaplıyor (`binary_matmul_sum`) ve döngüler tamamen açılıyor. Döngüler açılmadığında akümülatörler register'lardan belleğe taşıyor ve kazancın çoğu kayboluyor.

**Prefill, 2048 token, gerçek checkpoint'ler** (`tests/bench_prefill.py`):

| model | `packed` | `folded` |
|---|---|---|
| Qwen3-0.6B, 0.62 bit | 902 ms (2270 tok/s) | 846 ms |
| Qwen3-8B, 0.55 bit | 8.06 s (254 tok/s) | 16 GB'a sığmıyor |

**Embedding / `lm_head` kuantizasyonu** (gerçek checkpoint'ler; decode önceki sürümle ölçüldü, güncel değerler yukarıda):

| model | perplexity, 16-bit → 4-bit head | decode | ağırlık belleği |
|---|---|---|---|
| Qwen3-8B (WikiText-2, 40 pencere) | 22.90 → 23.36 (+%2.0) | 29.5 → 37.7 tok/s | 2.98 → 1.19 GB |
| Qwen3-0.6B (WikiText-2) | 36.13 → 36.74 (+%1.7) | 106 → 104 tok/s | 0.35 → 0.12 GB |

**Benzer bellekteki normal MLX kuantizasyonuna karşı** (`tests/bench_compare.py`, 2026-12-08, mlx 0.32.4, mlx-lm 0.32.2). Koşullar:

- WikiText-2 test setinin tamamı, 146 × 2048 token.
- Decode 128 token, 3 çalıştırmanın ortancası. mlx-lm'in kendi sayacıyla ölçüldüğü için yukarıdaki yalnızca boyutlara dayalı ölçümden biraz düşük.
- Diğer modeller `mlx-community` kuantizasyonları.

| model | ağırlık | WikiText-2 perplexity ↓ | decode | en yüksek bellek |
|---|---|---|---|---|
| Qwen3-0.6B 4-bit | 0.34 GB | 24.26 | 239 tok/s | 2.9 GB |
| Qwen3-1.7B 4-bit | 0.97 GB | 19.59 | 91 tok/s | 3.5 GB |
| **LittleBit Qwen3-8B 0.55 bit, 4-bit head** | **1.19 GB** | 24.95 | 37 tok/s | 3.6 GB |
| Qwen3-4B 3-bit | 1.76 GB | 20.86 | 43 tok/s | 4.1 GB |
| Qwen3-4B 4-bit | 2.26 GB | 14.45 | 42 tok/s | 4.6 GB |
| **LittleBit Qwen3-8B 0.55 bit, 16-bit head** | **2.97 GB** | 24.49 | 29 tok/s | 5.3 GB |
| Qwen3-8B 3-bit | 3.58 GB | 13.39 | 24 tok/s | 5.9 GB |
| Qwen3-8B 4-bit | 4.61 GB | 10.11 | 23 tok/s | 6.9 GB |

Aynı 8B modelde LittleBit sürümü (4-bit head), 4-bit sürümden 3.9 kat küçük ve 1.6 kat hızlı. Aynı bellekte ise bu checkpoint'le küçük 4-bit modellerin perplexity'si daha iyi. Bu, yöntemin ve checkpoint'in özelliği; port orijinal kodla aynı sonucu veriyor (bkz. Doğrulama). Perplexity tek bir ölçüt ve bu tek bir checkpoint.

### Doğrulama

**Orijinal PyTorch değerlendirmesine karşı, gerçek checkpoint'ler:**

| checkpoint | ölçüt | bu port | orijinal `eval.py` |
|---|---|---|---|
| [LittleBitLLM/littlebit-qwen3-8b-0.55bpw](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw) | WikiText-2 perplexity | 24.489 | 24.475 |
| aynı | C4 perplexity (`get_c4` ile aynı 256 pencere) | 32.091 | 32.098 |
| aynı | ARC-Easy acc / acc_norm (2376 soru) | 0.444024 / 0.406987 | 0.444024 / 0.406987 |
| [DaddyDevam/littlebit-qwen3-0.6b](https://huggingface.co/DaddyDevam/littlebit-qwen3-0.6b) | WikiText-2 perplexity | 36.13 | 36.18 (model kartı) |
| burada eğitilen Qwen3-0.6B (300 adım) | orijinal `load_quantized_model` ile logit'ler | — | aynı, bağıl fark 6e-7 |

**Test paketi** (`python -m pytest tests/`, yalnızca MLX gerekir). `tests/fixtures/` (4.9 MB), orijinal PyTorch kodu ve Hugging Face transformers ile hesaplanmış referansları içerir. Yeniden üretmek için: `sh tests/make_fixtures.sh /path/to/LittleBit /path/to/torch-python`.

Son çalıştırma: 2026-12-08, Apple M4, mlx 0.32.4, mlx-lm 0.32.2, Python 3.13.9 — **11 test geçti, 2.2 s**.

| test | neyi kontrol eder | sonuç |
|---|---|---|
| `test_pack_roundtrip` | bit paketleme ve açma | geçti |
| `test_kernels_against_dense` | decode ve prefill çekirdekleri, yoğun matmul'a karşı (tek sayılı boyutlar, 32'nin katı olmayan K) | geçti |
| `test_stage2_sum_kernel` | birleşik 2. aşama çekirdeği: 1–3 dal, 1–8 token, fp32 ve bf16 girdi | geçti |
| `test_layers_match_pytorch` | orijinal `LittleBitLinear` çıktıları: residual'lı / residual'sız, bias, 0.1 bit, ITQ; iki mod; fp32 / bf16 / fp16; 1, 7, 40 token | geçti (fp32 hata ≤ 1e-5) |
| `test_models_match_transformers` | küçük Llama, Qwen3 ve Phi-3 LittleBit checkpoint'leri, yoğun karşılıklarının Hugging Face transformers logit'lerine karşı | geçti |
| `test_qat_forward_and_gradients_match_pytorch` | eğitim: ileri geçiş çıktısı ve bütün gradyanlar, orijinal katmana karşı (SmoothSign ve STE) | geçti (hata ≤ 1e-6) |
| `test_fp16_folded_balancing` | ölçekleri fp16 aralığının çok dışında olan katmanın fp16'da katlanması | geçti |
| `test_fp16_folded_fallback_to_packed` | katlama güvenli değilken `packed` yola geçiş | geçti |
| `test_mlx_lm_patch` | `mlx_lm.load` ile LittleBit ve normal checkpoint'lerin yüklenmesi | geçti |
| `test_speed_decode` | `packed` decode / yoğun bf16 süresi, < 0.6 olmalı | geçti (**0.19**) |
| `test_speed_prefill` | `packed` prefill / `folded` süresi, < 1.6 olmalı | geçti (**1.21**) |

Hız testleri aynı makinedeki MLX matmul'una oran olarak ölçülür, bu yüzden her Apple GPU'da geçerlidir. Ağırlıkları her token için yeniden okuyan ya da tek threadgroup'ta çalışan bir çekirdek bu testlerde 8 kattan fazla yavaş çıkar. Metal GPU olmayan ortamlarda (ör. sanal CI makineleri) `packed` yol ve hız testleri atlanır. `.github/workflows/test.yml` test paketini GitHub Actions'ta çalıştırır.

### Sınırlar

- **Eğitim belleği:** 16 GB'lık bir Mac'te Qwen3-0.6B, dizi uzunluğu 2048'de sınırda (~15.7 GB), 1024'te sığar. DeepSpeed / çoklu GPU karşılığı yok.
- **Mimariler:** OPT desteklenmiyor, çünkü mlx-lm'de yok. Gemma 2/3 mlx-lm üzerinden çalışmalı ama test edilmedi.
- **Donanım:** Apple GPU'da (Metal) çalışır; Neural Engine kullanılmaz. iOS / iPadOS sürümü henüz yok.
- **Dosya formatı:** `pytorch_model.bin` okunmaz; checkpoint'i önce safetensors olarak kaydedin.
- **Prefill hızı:** `packed` modda prefill, `folded`'dan %5–20 yavaş; küçük rank'lerde fark daha büyük. Döşemeli çekirdek MLX'in kendi matmul'u kadar optimize değil.
- **MLX'e müdahale:** `littlebit-lm`, tek süreçli çalıştırmada `mx.distributed` fonksiyonlarını çalışma anında değiştirir. Gelecekteki bir MLX sürümünde güncelleme gerekebilir.

---

## License and citation / Lisans ve atıf

This port is derived from [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) and is distributed under the same **CC BY-NC 4.0** license (non-commercial; see `LICENSE` and `NOTICE`). It is not affiliated with Samsung.

Bu port [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) kodundan türetildi ve aynı **CC BY-NC 4.0** lisansıyla, ticari olmayan kullanım için dağıtılıyor (`LICENSE`, `NOTICE`). Samsung ile bir bağlantısı yok.

If you use it, please cite the original papers / Kullanırsanız orijinal makaleleri kaynak gösterin:

```bibtex
@article{lee2025littlebit,
  title={{LittleBit}: Ultra Low-Bit Quantization via Latent Factorization},
  author={Lee, Banseok and Kim, Dongkyu and You, Youngcheon and Kim, Youngmin},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  year={2025}
}
@inproceedings{lee2026littlebit2,
  title={{LittleBit-2}: Maximizing the Spectral Energy Gain in Sub-1-Bit {LLMs} via Latent Geometry Alignment},
  author={Lee, Banseok and Kim, Youngmin},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning},
  year={2026}
}
```
