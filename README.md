# littlebit-mlx

[SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) (NeurIPS 2025 / ICML 2026) modellerini Apple Silicon'da **MLX** ile çalıştırmak için bir port. Orijinal PyTorch/CUDA kodunun eğittiği checkpoint'leri dönüştürmeden doğrudan yükler.

## Ne taşındı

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

## Kurulum

```bash
pip install .            # bu klasörden; mlx, mlx-lm ve tqdm'i de kurar
pip install ".[eval]"    # perplexity için datasets olmadan WikiText-2 okumak isterseniz (pandas, pyarrow)
```

Kurulumla üç komut gelir: `littlebit-generate`, `littlebit-ppl` ve `littlebit-lm`. Her biri `python -m littlebit_mlx.<ad>` ile de çalışır.

## Kullanım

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

### mlx-lm araçlarıyla kullanım

`patch_mlx_lm()` çağrıldıktan sonra `mlx_lm.load(...)` LittleBit checkpoint'lerini tanır. Böylece `mlx_lm.generate`, `stream_generate` ve mlx-lm'in sohbet/sunucu araçları değişiklik olmadan çalışır. Normal (LittleBit olmayan) modeller eskisi gibi yüklenir. Yama yalnızca o Python sürecinde geçerlidir, diske bir şey yazmaz.

```python
import littlebit_mlx
littlebit_mlx.patch_mlx_lm(mode="packed", head_bits=None)

from mlx_lm import load, generate
model, tokenizer = load("LittleBitLLM/littlebit-qwen3-8b-0.55bpw")
```

Komut satırında `littlebit-lm` yamayı uygulayıp mlx-lm komutunu çalıştırır. Komut adından sonraki her şey mlx-lm'e aynen gider:

```bash
littlebit-lm generate --model ./outputs/Llama-2-7b-LittleBit --prompt "Hello"
littlebit-lm chat     --model ./outputs/Llama-2-7b-LittleBit
littlebit-lm server   --model ./outputs/Llama-2-7b-LittleBit --port 8080   # OpenAI uyumlu API
```

LittleBit ayarları ortam değişkenleriyle verilir: `LITTLEBIT_MLX_MODE=packed|folded`, `LITTLEBIT_MLX_HEAD_BITS=4|6|8`, `LITTLEBIT_MLX_DTYPE=bfloat16|float16|float32`.

> Anaconda'da `mpich` paketi kuruluysa `mlx_lm.server` (bu yama olmadan da) açılışta `mx.distributed.init()` içinde çöker, çünkü MLX Open MPI bekler. Çözüm: `conda remove mpich` ya da MPICH'siz bir sanal ortam.

### Modlar

- `packed` (varsayılan): Ağırlıklar 1 bit olarak kalır. Token üretimi (≤8 satır) SIMD-group çekirdeğiyle yapılır. Prefill'de döşemeli çekirdek bitleri threadgroup belleğinde döşeme döşeme açar ve Apple GPU'nun 8×8 matris birimiyle çarpar. `v2`, `v1·u2` ve `u1` ölçekleri ile ana/residual dal toplamı çekirdeğin içinde yapılır. Ağırlıkların yoğun kopyası hiçbir zaman oluşmaz.
- `folded`: Ölçekler yükleme anında yoğun `W_in`/`W_out` matrislerine katlanır, tıpkı PyTorch'taki `fold_for_inference()` gibi. Prefill biraz daha hızlıdır ama bellek 16 kat daha fazladır.
  - **fp16'da** her dal için `W_in` ve `W_out` 2'nin kuvvetiyle dengelenir (sonuç birebir aynı kalır), böylece ikisi de fp16 aralığının ortasına gelir. Dengelemeden sonra hâlâ sığmayan katman, uyarıyla `packed` yola geçer: orijinal kod da fp16'da katlamaz. `packed` yol toplamaları float32'de yaptığı için taşmaz.

## Ölçümler (Apple M4, 4096×4096 katman, bf16, 32 katman zincirli)

| eff_bit | mod | M=1 (decode) | M=512 (prefill) | ağırlık belleği |
|---|---|---|---|---|
| 1.0 | packed | **124 µs** | 8.5 ms | **2.0 MiB** |
| 1.0 | folded | 354 µs | 7.4 ms | 31.3 MiB |
| 0.55 | packed | **86 µs** | 4.4 ms | **1.1 MiB** |
| 0.55 | folded | 205 µs | 3.9 ms | 17.1 MiB |
| 0.1 | packed | 50 µs | 1.1 ms | **0.2 MiB** |
| 0.1 | folded | **40 µs** | **0.6 ms** | 2.6 MiB |
| — | yoğun bf16 | 353 µs | 6.3 ms | 32 MiB |

## Doğrulama

`tests/` altındaki testler orijinal LittleBit kodunu (torch ile) çalıştırıp paketli checkpoint ve referans çıktılar üretir, ardından MLX tarafıyla karşılaştırır.

- Katman düzeyi (residual/residual'sız, bias, K%32≠0, 0.1 bit, ITQ): float32'de göreli hata ≤4e-7. bf16 ve fp16 da test edildi.
- Model düzeyi (küçük Llama, Qwen3, Phi-3): tam LittleBit checkpoint'i, yeniden kurulmuş yoğun ağırlıklarla karşılaştırıldı. Hata bf16 hassasiyeti içinde (~1e-2).

```bash
python tests/make_tiny_models.py WORK
/path/to/torch-python tests/torch_reference.py /path/to/LittleBit WORK
python tests/test_mlx.py WORK
python tests/bench.py
```

`tests/test_features.py` yalnızca MLX ister (`python -m pytest tests/test_features.py`):

- fp16 `folded` dengelemesi ve `packed`'e geri dönüş,
- `mlx_lm.load` yaması: LittleBit ve normal checkpoint'lerin yüklenmesi,
- **hız gerilemesi:** aynı makinedeki MLX matmul'una oranla ölçülür, sabit süre kullanılmaz. Decode `packed` / yoğun bf16 < 0.6 olmalı (M4'te 0.28); prefill `packed` / `folded` < 1.6 olmalı (M4'te 1.21). Ağırlıkları token başına yeniden okuyan ya da tek threadgroup'ta çalışan bir çekirdek bu testlerde 8 kattan fazla yavaş çıkar.

## Gerçek checkpoint'lerle sonuçlar (Apple M4, 16 GB, GPU/Metal)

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

### İsteğe bağlı: 4-bit embedding/lm_head (`--head-bits 4`)

Orijinal LittleBit'te yok. Embedding ve `lm_head` 16-bit kalıyor ve büyük modellerde decode süresinin büyük kısmını bunlar alıyor.

| Model | PPL (16-bit → 4-bit head) | Decode | Ağırlık belleği |
|---|---|---|---|
| Qwen3-8B (40 pencere) | 22.90 → 23.36 (+%2.0) | 29.5 → 37.7 tok/s | 2.98 → 1.19 GB |
| Qwen3-0.6B | 36.13 → 36.74 (+%1.7) | 106 → 104 tok/s | 0.35 → 0.12 GB |

## Sınırlar

- **Yalnızca çıkarım.** QAT eğitimi (DeepSpeed, SVD/ITQ başlatma, SmoothSign gradyanı, KD) taşınmadı. Modeli PyTorch'ta eğitip checkpoint'i burada çalıştır.
- **OPT** mlx-lm'de bulunmadığı için desteklenmiyor. Gemma 2/3 mlx-lm üzerinden çalışmalı ama test edilmedi.
- Sıfır-atış görevleri (`lm-eval`: ARC, PIQA, HellaSwag…) için MLX adaptörü yok; yalnızca PPL taşındı.
- Çalıştığı yer Apple GPU (Metal); Neural Engine kullanılmaz.
- `pytorch_model.bin` okunmaz. Önce safetensors'a kaydet.
- Prefill'de `packed`, `folded`'dan %5-20 yavaş (küçük rank'lerde daha fazla). Döşemeli çekirdek MLX'in kendi matmul'u kadar optimize değil.
- Orijinal kod **CC BY-NC 4.0** lisanslı. Bu port ondan türetildiği için aynı ticari olmayan kullanım koşulu geçerli.

## Lisans ve atıf

Bu port, [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) kodundan türetildi ve aynı **CC BY-NC 4.0** lisansıyla dağıtılıyor (`LICENSE`, `NOTICE`). Samsung ile bir bağlantısı yok. Kullanırsanız orijinal makaleleri kaynak gösterin:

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
