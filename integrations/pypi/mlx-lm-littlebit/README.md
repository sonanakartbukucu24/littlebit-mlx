# mlx-lm-littlebit

**[English](#english)** · **[Türkçe](#türkçe)**

LittleBit sub-1-bit quantization for [mlx-lm](https://github.com/ml-explore/mlx-lm) on Apple silicon.

---

## English

[LittleBit](https://github.com/SamsungLabs/LittleBit) (NeurIPS 2025) and LittleBit-2 (ICML 2026) compress the linear layers of a language model to less than one bit per weight. Each weight becomes two sign matrices of low rank and four scale vectors, with an optional residual pair:

```
W ~= diag(u1) sign(U) diag(u2 * v1) sign(V) diag(v2)
```

This package adds LittleBit to mlx-lm. It does not change mlx-lm: it depends on it.

- mlx-lm loads LittleBit checkpoints in the format of the PyTorch code: `mlx_lm.load`, `mlx_lm.generate`, `mlx_lm.chat`, `mlx_lm.server` and `mlx_lm.evaluate` work with no other change.
- Metal kernels multiply directly on the 1-bit packed weights. A Qwen3-8B model at 0.55 bits per weight uses 3.0 GB of weights (1.2 GB with 4-bit embeddings) and decodes at about 33 tokens/s (45 with 4-bit embeddings) on an M4.
- The `mlx_lm.littlebit` command trains a LittleBit model from a dense model by distillation.

### Install

```bash
pip install mlx-lm-littlebit
```

Requirements: Apple silicon with Metal, Python 3.10+, `mlx>=0.32`, `mlx-lm>=0.32`.

### Run a LittleBit model

```bash
mlx_lm.generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Hello"
```

```python
from mlx_lm import load, generate

model, tokenizer = load(
    "LittleBitLLM/littlebit-qwen3-8b-0.55bpw",
    model_config={"littlebit_mode": "packed", "littlebit_head_bits": 4},
)
print(generate(model, tokenizer, prompt="Hello", max_tokens=50))
```

Options in `model_config`:

- `littlebit_mode`: `"packed"` (default) keeps the factors at 1 bit and uses the Metal kernels. `"folded"` stores dense factors: prefill is faster, but the weights use 16 times more memory.
- `littlebit_head_bits`: quantize the embeddings and `lm_head` (for example to 4 or 8 bits). LittleBit keeps them in 16 bits, and with a large vocabulary they use most of the memory bandwidth in decoding.

### How it connects to mlx-lm

mlx-lm has no plugin interface for quantization methods. The package installs a small `mlx_lm_littlebit.pth` file. When Python starts, it adds an import hook that imports nothing heavy; when `mlx_lm.utils` is imported, the hook wraps `mlx_lm.utils.load_model`. Checkpoints with LittleBit weights (`<path>.U_packed`, `<path>.V_packed` and the scales) load with LittleBit layers; all other checkpoints go to the original function unchanged.

- Turn the hook off: `MLX_LM_LITTLEBIT_DISABLE=1`.
- Turn it on by hand, for example where `.pth` files are not processed: `import mlx_lm_littlebit; mlx_lm_littlebit.install()`.

### Train a LittleBit model

```bash
mlx_lm.littlebit --model Qwen/Qwen3-0.6B --mlx-path qwen3-0.6b-littlebit \
    --eff-bit 0.55 --residual --use-itq --seq-len 1024
```

The command initializes the factors from an SVD of each weight (`--use-itq`: joint ITQ initialization of LittleBit-2), then trains them by distillation from the original model: KL divergence of the logits plus `--l2l-scale` times the mean squared error of the hidden states, as in the PyTorch code. The output has the format of the PyTorch code, so this package and the original LittleBit evaluation both load it.

Main options: `--eff-bit` (target bits per weight), `--residual`, `--use-itq`, `--dataset wikitext2|c4|c4_wiki` or `--data-path <text file>`, `--seq-len`, `--batch-size`, `--grad-accum`, `--learning-rate`, `--epochs`, `--iters`, `--quant-func SmoothSign|STEBinary`. Run `mlx_lm.littlebit --help` for all of them.

On a 16 GB Mac, Qwen3-0.6B trains at a sequence length of 1024 with a peak of about 10 GB. Training to good quality needs hundreds of millions of tokens; for large models, the PyTorch code on GPUs is faster.

### Validation

This code comes from the [littlebit-mlx](https://github.com/sonanakartbukucu24/littlebit-mlx) port, where it is checked against the original PyTorch code: Qwen3-8B 0.55 bpw gives WikiText-2 perplexity 24.489 (original 24.475), C4 32.091 (32.098) and ARC-Easy 0.444024 (0.444024); training gives the same forward outputs and gradients (error ≤ 1e-6).

### License

**CC BY-NC 4.0** (non-commercial), because LittleBit is CC BY-NC 4.0. See `LICENSE` and `NOTICE`. mlx-lm (MIT) is a dependency and is not part of this package. Not affiliated with Samsung or Apple.

---

## Türkçe

[LittleBit](https://github.com/SamsungLabs/LittleBit) (NeurIPS 2025) ve LittleBit-2 (ICML 2026), bir dil modelinin doğrusal katmanlarını ağırlık başına bir bitin altına sıkıştırır. Her ağırlık, düşük ranklı iki işaret matrisine ve dört ölçek vektörüne dönüşür; isteğe bağlı olarak aynı biçimde bir residual çift de eklenir.

Bu paket LittleBit'i mlx-lm'e ekler. mlx-lm'i değiştirmez, ona bağımlıdır.

- mlx-lm, PyTorch kodunun formatındaki LittleBit checkpoint'lerini yükler: `mlx_lm.load`, `mlx_lm.generate`, `mlx_lm.chat`, `mlx_lm.server` ve `mlx_lm.evaluate` başka bir değişiklik olmadan çalışır.
- Metal çekirdekleri doğrudan 1-bit paketli ağırlıklar üzerinde çarpım yapar. 0.55 bitlik bir Qwen3-8B modelinin ağırlıkları 3.0 GB tutar (4-bit embedding ile 1.2 GB) ve M4'te saniyede ~33 token üretir (4-bit embedding ile 45).
- `mlx_lm.littlebit` komutu, yoğun bir modelden distillation ile LittleBit modeli eğitir.

### Kurulum

```bash
pip install mlx-lm-littlebit
```

Gereksinimler: Metal destekli Apple Silicon, Python 3.10+, `mlx>=0.32`, `mlx-lm>=0.32`.

### LittleBit modeli çalıştırma

```bash
mlx_lm.generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Merhaba"
```

```python
from mlx_lm import load, generate

model, tokenizer = load(
    "LittleBitLLM/littlebit-qwen3-8b-0.55bpw",
    model_config={"littlebit_mode": "packed", "littlebit_head_bits": 4},
)
print(generate(model, tokenizer, prompt="Merhaba", max_tokens=50))
```

`model_config` seçenekleri:

- `littlebit_mode`: `"packed"` (varsayılan) çarpanları 1 bit tutar ve Metal çekirdeklerini kullanır. `"folded"` yoğun çarpanlar saklar: prefill daha hızlıdır, ama ağırlıklar 16 kat bellek tutar.
- `littlebit_head_bits`: embedding ve `lm_head`'i kuantize eder (örneğin 4 ya da 8 bit). LittleBit bunları 16-bit bırakır; büyük sözlüklü modellerde decode'da okunan belleğin çoğu bunlardan gelir.

### mlx-lm'e nasıl bağlanır

mlx-lm'de kuantizasyon yöntemleri için bir eklenti arayüzü yok. Paket küçük bir `mlx_lm_littlebit.pth` dosyası kurar. Python açılırken bu dosya, ağır hiçbir şey yüklemeyen bir içe aktarma kancası ekler. `mlx_lm.utils` içe aktarıldığında kanca `mlx_lm.utils.load_model`'ı sarmalar. LittleBit ağırlıkları (`<path>.U_packed`, `<path>.V_packed` ve ölçekler) olan checkpoint'ler LittleBit katmanlarıyla yüklenir; diğer bütün checkpoint'ler hiç değişmeden orijinal fonksiyona gider.

- Kancayı kapatmak için: `MLX_LM_LITTLEBIT_DISABLE=1`.
- Elle açmak için (örneğin `.pth` dosyalarının işlenmediği bir ortamda): `import mlx_lm_littlebit; mlx_lm_littlebit.install()`.

### LittleBit modeli eğitme

```bash
mlx_lm.littlebit --model Qwen/Qwen3-0.6B --mlx-path qwen3-0.6b-littlebit \
    --eff-bit 0.55 --residual --use-itq --seq-len 1024
```

Komut, çarpanları her ağırlığın SVD'sinden başlatır (`--use-itq`: LittleBit-2'nin ortak ITQ başlatması), sonra orijinal modelden distillation ile eğitir. Kayıp, PyTorch kodundaki gibi logit'ler arasındaki KL ıraksaması + `--l2l-scale` × katman çıktılarının ortalama kare hatasıdır. Çıktı PyTorch kodunun formatındadır; hem bu paket hem orijinal LittleBit değerlendirmesi onu açabilir.

Temel seçenekler: `--eff-bit` (hedef bit/ağırlık), `--residual`, `--use-itq`, `--dataset wikitext2|c4|c4_wiki` ya da `--data-path <metin dosyası>`, `--seq-len`, `--batch-size`, `--grad-accum`, `--learning-rate`, `--epochs`, `--iters`, `--quant-func SmoothSign|STEBinary`. Hepsi için: `mlx_lm.littlebit --help`.

16 GB'lık bir Mac'te Qwen3-0.6B, dizi uzunluğu 1024'te ~10 GB tepe bellekle eğitilir. İyi kaliteye ulaşmak yüz milyonlarca token gerektirir; büyük modeller için GPU'larda orijinal PyTorch kodu daha hızlıdır.

### Doğrulama

Bu kod [littlebit-mlx](https://github.com/sonanakartbukucu24/littlebit-mlx) portundan geliyor ve orada orijinal PyTorch koduna karşı kontrol edildi: 0.55 bitlik Qwen3-8B'de WikiText-2 perplexity 24.489 (orijinal 24.475), C4 32.091 (32.098), ARC-Easy 0.444024 (0.444024). Eğitimde ileri geçiş çıktıları ve gradyanlar aynı (hata ≤ 1e-6).

### Lisans

**CC BY-NC 4.0** (ticari olmayan kullanım), çünkü LittleBit CC BY-NC 4.0 lisanslı. Bkz. `LICENSE` ve `NOTICE`. mlx-lm (MIT) bir bağımlılıktır, bu paketin parçası değildir. Samsung ya da Apple ile bir bağlantısı yoktur.

---

## Citation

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
