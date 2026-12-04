# littlebit-mlx

**[English](#english)** · **[Türkçe](#türkçe)**

This is the `main` branch: the first version of the port. Newer work is on other branches:
- [`dev`](https://github.com/sonanakartbukucu24/littlebit-mlx/tree/dev): faster decode, training (QAT), `lm-eval` evaluation, fp16-safe folding, a pip package, tests without PyTorch.
- [`integration/mlx-lm`](https://github.com/sonanakartbukucu24/littlebit-mlx/tree/integration/mlx-lm): LittleBit as a quantization method inside mlx-lm.

Bu, `main` dalı: portun ilk sürümü. Yeni çalışmalar diğer dallarda:
- [`dev`](https://github.com/sonanakartbukucu24/littlebit-mlx/tree/dev): daha hızlı decode, eğitim (QAT), `lm-eval` değerlendirmesi, fp16 güvenli katlama, pip paketi, PyTorch gerektirmeyen testler.
- [`integration/mlx-lm`](https://github.com/sonanakartbukucu24/littlebit-mlx/tree/integration/mlx-lm): LittleBit, mlx-lm içinde ayrı bir kuantizasyon yöntemi olarak.

---

## English

A port of [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) (NeurIPS 2025 / ICML 2026) to **MLX** for Apple Silicon. It loads checkpoints trained by the original PyTorch/CUDA code directly, with no conversion.

### What was ported

The original repository has no custom `.cu` kernels. The CUDA-dependent parts are PyTorch's cuBLAS matmuls, the `cuda:{LOCAL_RANK}` device placement and the loading pipeline. Their MLX counterparts:

| PyTorch (original) | MLX (this port) |
|---|---|
| `quantization/modules/littlebit.py` → `LittleBitLinear.forward` | `littlebit_mlx/layers.py` → `LittleBitLinear` |
| `quantization/utils/binary_packer.py` (int32, lsb_first, −1→1) | `littlebit_mlx/packing.py` (same bit format) |
| Dense ±1 matmuls in cuBLAS | `littlebit_mlx/kernels.py`: two Metal kernels that read the packed bits (a SIMD-group GEMV for decode, a tiled GEMM with the scales fused in for prefill) |
| `_compute_forward_fp16` (fp16 overflow guard) | fp32 accumulation in the kernels; fp32 for fp16 on the dense path |
| `fold_for_inference()` | `mode="folded"` |
| `quant_util.load_quantized_model` + HF `AutoModel` | `littlebit_mlx/loader.py` + mlx-lm architectures |
| `PhiQKVSplitAttention` (q/k/v split) | `ConcatLinear` in place of mlx-lm's `qkv_proj` |
| `eval.py` (perplexity) | `littlebit_mlx/ppl.py` |

`split_dim` and the residual pair are read from the tensor shapes. Packed (`*_packed` / `*_shape`) and legacy unpacked (float `U` / `V`) safetensors checkpoints are supported.

### Install

```bash
pip install mlx mlx-lm
```

Copy the `littlebit_mlx/` folder into your project, or run from this folder.

### Usage

```bash
python -m littlebit_mlx.generate --model ./outputs/Llama-2-7b-LittleBit --prompt "The capital of France is" --max-tokens 64
```

If the checkpoint has no tokenizer, add `--tokenizer meta-llama/Llama-2-7b-hf` (or it is taken from `base_model.json`).

```bash
python -m littlebit_mlx.ppl --model ./outputs/Llama-2-7b-LittleBit --dataset wikitext2 --seqlen 2048
python -m littlebit_mlx.ppl --model ./outputs/Llama-2-7b-LittleBit --dataset c4   # the same 256 windows as the original get_c4
```

From Python:

```python
from mlx_lm import generate
from littlebit_mlx import load

model, tokenizer, config = load("./outputs/Llama-2-7b-LittleBit", mode="packed")
print(generate(model, tokenizer, prompt="Hello", max_tokens=50))
```

#### Modes

- `packed` (default): weights stay at 1 bit. Decode (≤ 8 rows) runs on the SIMD-group kernel. In prefill, the tiled kernel unpacks the bits tile by tile in threadgroup memory and multiplies on the Apple GPU's 8×8 matrix units. The `v2`, `v1·u2` and `u1` scales and the main/residual branch sum happen inside the kernel. No dense copy of the weights is ever made.
- `folded`: the scales are folded into dense `W_in` / `W_out` matrices at load time, like PyTorch's `fold_for_inference()`. Prefill is a little faster, but the weights take 16 times more memory.

### Benchmarks (Apple M4, one 4096×4096 layer, bf16, 32 layers chained)

| eff_bit | mode | M=1 (decode) | M=512 (prefill) | weight memory |
|---|---|---|---|---|
| 1.0 | packed | **124 µs** | 8.5 ms | **2.0 MiB** |
| 1.0 | folded | 354 µs | 7.4 ms | 31.3 MiB |
| 0.55 | packed | **86 µs** | 4.4 ms | **1.1 MiB** |
| 0.55 | folded | 205 µs | 3.9 ms | 17.1 MiB |
| 0.1 | packed | 50 µs | 1.1 ms | **0.2 MiB** |
| 0.1 | folded | **40 µs** | **0.6 ms** | 2.6 MiB |
| — | dense bf16 | 353 µs | 6.3 ms | 32 MiB |

### Validation

The tests in `tests/` run the original LittleBit code (with torch) to make packed checkpoints and reference outputs, then compare the MLX side with them.

- Layers (residual / no residual, bias, K not a multiple of 32, 0.1 bit, ITQ): relative error ≤ 4e-7 in float32. bf16 and fp16 are tested too.
- Models (tiny Llama, Qwen3, Phi-3): the full LittleBit checkpoint against the rebuilt dense weights. The error is within bf16 precision (~1e-2).

```bash
python tests/make_tiny_models.py WORK
/path/to/torch-python tests/torch_reference.py /path/to/LittleBit WORK
python tests/test_mlx.py WORK
python tests/bench.py
```

### Results on real checkpoints (Apple M4, 16 GB, GPU/Metal)

| Model | Data | MLX (this port) | Original PyTorch `eval.py` | Decode | Memory |
|---|---|---|---|---|---|
| [LittleBitLLM/littlebit-qwen3-8b-0.55bpw](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw) | WikiText-2 | 24.489 | 24.475 | 29.5 tok/s | 3.0 GB |
| same | C4 | 32.091 | 32.098 | | |
| [DaddyDevam/littlebit-qwen3-0.6b](https://huggingface.co/DaddyDevam/littlebit-qwen3-0.6b) | WikiText-2 | 36.13 | 36.18 (model card) | 106 tok/s | 0.38 GB |

The C4 windows are the same tokens as the original `get_c4` (`tests/check_c4_windows.py`).

Prefill, 2048 tokens, one forward pass (`tests/bench_prefill.py`):

| Model | `packed` (tiled kernel) | previous `packed` (unpack + MLX matmul) | `folded` |
|---|---|---|---|
| Qwen3-0.6B | 902 ms (2270 tok/s) | 1078 ms | 846 ms |
| Qwen3-8B | 8.06 s (254 tok/s) | 8.78 s | does not fit in 16 GB |

#### Optional: 4-bit embeddings / lm_head (`--head-bits 4`)

Not part of the original LittleBit. The embeddings and `lm_head` stay 16-bit, and on large models they take most of the decode time.

| Model | Perplexity (16-bit → 4-bit head) | Decode | Weight memory |
|---|---|---|---|
| Qwen3-8B (40 windows) | 22.90 → 23.36 (+2.0 %) | 29.5 → 37.7 tok/s | 2.98 → 1.19 GB |
| Qwen3-0.6B | 36.13 → 36.74 (+1.7 %) | 106 → 104 tok/s | 0.35 → 0.12 GB |

### Limitations

- **Inference only.** QAT training (DeepSpeed, SVD/ITQ initialization, SmoothSign gradient, KD) is not ported. Train the model in PyTorch and run the checkpoint here.
- **OPT** is not supported, because mlx-lm does not have it. Gemma 2/3 should work through mlx-lm but are untested.
- There is no MLX adapter for zero-shot tasks (`lm-eval`: ARC, PIQA, HellaSwag…); only perplexity is ported.
- Runs on the Apple GPU (Metal); the Neural Engine is not used.
- `pytorch_model.bin` is not read. Save the checkpoint as safetensors first.
- In prefill, `packed` is 5–20 % slower than `folded` (more at small ranks). The tiled kernel is not as tuned as MLX's own matmul.
- The original code has the **CC BY-NC 4.0** license. This port derives from it, so the same non-commercial terms apply.

---

## Türkçe

[SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) (NeurIPS 2025 / ICML 2026) modellerini Apple Silicon'da **MLX** ile çalıştırmak için bir port. Orijinal PyTorch/CUDA kodunun eğittiği checkpoint'leri dönüştürmeden doğrudan yükler.

### Ne taşındı

Orijinal depoda özel bir `.cu` çekirdeği yok. CUDA'ya bağlı kısım, PyTorch'un cuBLAS matmul'ları, `cuda:{LOCAL_RANK}` cihaz yerleşimi ve yükleme hattı. Bunların MLX karşılıkları:

| PyTorch (orijinal) | MLX (bu port) |
|---|---|
| `quantization/modules/littlebit.py` → `LittleBitLinear.forward` | `littlebit_mlx/layers.py` → `LittleBitLinear` |
| `quantization/utils/binary_packer.py` (int32, lsb_first, −1→1) | `littlebit_mlx/packing.py` (aynı bit formatı) |
| cuBLAS'ta yoğun ±1 matmul | `littlebit_mlx/kernels.py`: paketli bitleri doğrudan okuyan iki Metal çekirdeği (decode için SIMD-group GEMV, prefill için döşemeli ve ölçekleri içine katan GEMM) |
| `_compute_forward_fp16` (fp16 taşma önlemi) | Çekirdekte float32 akümülasyon, yoğun yolda fp16 için float32 |
| `fold_for_inference()` | `mode="folded"` |
| `quant_util.load_quantized_model` + HF `AutoModel` | `littlebit_mlx/loader.py` + mlx-lm mimarileri |
| `PhiQKVSplitAttention` (q/k/v ayrımı) | `ConcatLinear`, mlx-lm'in `qkv_proj` yerine |
| `eval.py` (PPL kısmı) | `littlebit_mlx/ppl.py` |

`split_dim` ve residual bilgisi tensör şekillerinden okunur. Paketli (`*_packed`/`*_shape`) ve eski paketsiz (float `U`/`V`) safetensors checkpoint'leri desteklenir.

### Kurulum

```bash
pip install mlx mlx-lm
```

`littlebit_mlx/` klasörünü projene kopyala ya da bu klasörden çalıştır.

### Kullanım

```bash
python -m littlebit_mlx.generate --model ./outputs/Llama-2-7b-LittleBit --prompt "The capital of France is" --max-tokens 64
```

Checkpoint'te tokenizer yoksa `--tokenizer meta-llama/Llama-2-7b-hf` ekle (ya da `base_model.json` varsa oradan alınır).

```bash
python -m littlebit_mlx.ppl --model ./outputs/Llama-2-7b-LittleBit --dataset wikitext2 --seqlen 2048
python -m littlebit_mlx.ppl --model ./outputs/Llama-2-7b-LittleBit --dataset c4   # orijinal get_c4 ile aynı 256 pencere
```

Python'dan:

```python
from mlx_lm import generate
from littlebit_mlx import load

model, tokenizer, config = load("./outputs/Llama-2-7b-LittleBit", mode="packed")
print(generate(model, tokenizer, prompt="Hello", max_tokens=50))
```

#### Modlar

- `packed` (varsayılan): Ağırlıklar 1 bit olarak kalır. Token üretimi (≤8 satır) SIMD-group çekirdeğiyle yapılır. Prefill'de döşemeli çekirdek bitleri threadgroup belleğinde döşeme döşeme açar ve Apple GPU'nun 8×8 matris birimiyle çarpar. `v2`, `v1·u2` ve `u1` ölçekleri ile ana/residual dal toplamı çekirdeğin içinde yapılır. Ağırlıkların yoğun kopyası hiçbir zaman oluşmaz.
- `folded`: Ölçekler yükleme anında yoğun `W_in`/`W_out` matrislerine katlanır, tıpkı PyTorch'taki `fold_for_inference()` gibi. Prefill biraz daha hızlıdır ama bellek 16 kat daha fazladır.

### Ölçümler (Apple M4, 4096×4096 katman, bf16, 32 katman zincirli)

| eff_bit | mod | M=1 (decode) | M=512 (prefill) | ağırlık belleği |
|---|---|---|---|---|
| 1.0 | packed | **124 µs** | 8.5 ms | **2.0 MiB** |
| 1.0 | folded | 354 µs | 7.4 ms | 31.3 MiB |
| 0.55 | packed | **86 µs** | 4.4 ms | **1.1 MiB** |
| 0.55 | folded | 205 µs | 3.9 ms | 17.1 MiB |
| 0.1 | packed | 50 µs | 1.1 ms | **0.2 MiB** |
| 0.1 | folded | **40 µs** | **0.6 ms** | 2.6 MiB |
| — | yoğun bf16 | 353 µs | 6.3 ms | 32 MiB |

### Doğrulama

`tests/` altındaki testler orijinal LittleBit kodunu (torch ile) çalıştırıp paketli checkpoint ve referans çıktılar üretir, ardından MLX tarafıyla karşılaştırır.

- Katman düzeyi (residual/residual'sız, bias, K%32≠0, 0.1 bit, ITQ): float32'de göreli hata ≤4e-7. bf16 ve fp16 da test edildi.
- Model düzeyi (küçük Llama, Qwen3, Phi-3): tam LittleBit checkpoint'i, yeniden kurulmuş yoğun ağırlıklarla karşılaştırıldı. Hata bf16 hassasiyeti içinde (~1e-2).

```bash
python tests/make_tiny_models.py WORK
/path/to/torch-python tests/torch_reference.py /path/to/LittleBit WORK
python tests/test_mlx.py WORK
python tests/bench.py
```

### Gerçek checkpoint'lerle sonuçlar (Apple M4, 16 GB, GPU/Metal)

| Model | Veri | MLX (bu port) | Orijinal PyTorch `eval.py` | Decode | Bellek |
|---|---|---|---|---|---|
| [LittleBitLLM/littlebit-qwen3-8b-0.55bpw](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw) | WikiText-2 | 24.489 | 24.475 | 29.5 tok/s | 3.0 GB |
| aynı | C4 | 32.091 | 32.098 | | |
| [DaddyDevam/littlebit-qwen3-0.6b](https://huggingface.co/DaddyDevam/littlebit-qwen3-0.6b) | WikiText-2 | 36.13 | 36.18 (model kartı) | 106 tok/s | 0.38 GB |

C4 pencereleri orijinal `get_c4` ile birebir aynı token'lardan oluşuyor (`tests/check_c4_windows.py`).

Prefill, 2048 token, tek ileri geçiş (`tests/bench_prefill.py`):

| Model | `packed` (döşemeli çekirdek) | önceki `packed` (bitleri aç + MLX matmul) | `folded` |
|---|---|---|---|
| Qwen3-0.6B | 902 ms (2270 tok/s) | 1078 ms | 846 ms |
| Qwen3-8B | 8.06 s (254 tok/s) | 8.78 s | 16 GB'a sığmıyor |

#### İsteğe bağlı: 4-bit embedding/lm_head (`--head-bits 4`)

Orijinal LittleBit'te yok. Embedding ve `lm_head` 16-bit kalıyor ve büyük modellerde decode süresinin büyük kısmını bunlar alıyor.

| Model | PPL (16-bit → 4-bit head) | Decode | Ağırlık belleği |
|---|---|---|---|
| Qwen3-8B (40 pencere) | 22.90 → 23.36 (+%2.0) | 29.5 → 37.7 tok/s | 2.98 → 1.19 GB |
| Qwen3-0.6B | 36.13 → 36.74 (+%1.7) | 106 → 104 tok/s | 0.35 → 0.12 GB |

### Sınırlar

- **Yalnızca çıkarım.** QAT eğitimi (DeepSpeed, SVD/ITQ başlatma, SmoothSign gradyanı, KD) taşınmadı. Modeli PyTorch'ta eğitip checkpoint'i burada çalıştır.
- **OPT** mlx-lm'de bulunmadığı için desteklenmiyor. Gemma 2/3 mlx-lm üzerinden çalışmalı ama test edilmedi.
- Sıfır-atış görevleri (`lm-eval`: ARC, PIQA, HellaSwag…) için MLX adaptörü yok; yalnızca PPL taşındı.
- Çalıştığı yer Apple GPU (Metal); Neural Engine kullanılmaz.
- `pytorch_model.bin` okunmaz. Önce safetensors'a kaydet.
- Prefill'de `packed`, `folded`'dan %5-20 yavaş (küçük rank'lerde daha fazla). Döşemeli çekirdek MLX'in kendi matmul'u kadar optimize değil.
- Orijinal kod **CC BY-NC 4.0** lisanslı. Bu port ondan türetildiği için aynı ticari olmayan kullanım koşulu geçerli.

---

## License and citation / Lisans ve atıf

This port derives from [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) and is distributed under the same **CC BY-NC 4.0** license (non-commercial; see `LICENSE` and `NOTICE`). It is not affiliated with Samsung.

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
