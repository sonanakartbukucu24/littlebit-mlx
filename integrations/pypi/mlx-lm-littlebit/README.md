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
- `mlx_lm.lora` and `mlx_lm.fuse` fine-tune LittleBit models with LoRA; the fused model stays at 1 bit.
- `quantize_model`, `prepare_qat`, `unpack_model` and `save_model` are the training steps as building blocks for your own loop.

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

mlx-lm has no plugin interface for quantization methods. The package installs a small `mlx_lm_littlebit.pth` file. When Python starts, it adds an import hook that imports nothing heavy; when `mlx_lm.utils` is imported, the hook wraps `mlx_lm.utils.load_model` and `mlx_lm.utils.save_model`. Checkpoints with LittleBit weights (`<path>.U_packed`, `<path>.V_packed` and the scales) load with LittleBit layers, and models with LittleBit layers are saved in the layout of the PyTorch checkpoints; everything else goes to the original functions unchanged.

- Turn the hook off: `MLX_LM_LITTLEBIT_DISABLE=1`.
- Turn it on by hand, for example where `.pth` files are not processed: `import mlx_lm_littlebit; mlx_lm_littlebit.install()`.

### Train a LittleBit model

```bash
mlx_lm.littlebit --model Qwen/Qwen3-0.6B --mlx-path qwen3-0.6b-littlebit \
    --eff-bit 0.55 --residual --use-itq --seq-len 1024
```

The command initializes the factors from an SVD of each weight (`--use-itq`: joint ITQ initialization of LittleBit-2), then trains them by distillation from the original model: KL divergence of the logits plus `--l2l-scale` times the mean squared error of the hidden states, as in the PyTorch code. The output has the format of the PyTorch code, so this package and the original LittleBit evaluation both load it.

Main options: `--eff-bit` (target bits per weight; with `--residual` the budget covers both pairs and the scales, as in the PyTorch code), `--residual`, `--use-itq`, `--dataset wikitext2|c4|c4_wiki` or `--data-path <text file>`, `--seq-len`, `--batch-size`, `--grad-accum`, `--learning-rate`, `--epochs`, `--iters`, `--quant-func SmoothSign|STEBinary`, `--only-littlebit` (train only the LittleBit layers, not the norms), `--init-only` (initialize and save, no training), `--svd full|randomized` (randomized: top singular vectors only, a faster initialization), `--grad-clip` (global gradient norm, 1.0 as in the PyTorch code; 0 turns it off), `--compute-dtype`, `--train-dtype`, `--no-compile`. Run `mlx_lm.littlebit --help` for all of them.

Training is mixed precision: the trained parameters and the optimizer state are float32, the products run in the model's dtype (bfloat16), with the scales folded into the factors so that each layer is two matmuls. The step is compiled with `mx.compile`.

On a 16 GB Mac, Qwen3-0.6B trains at a sequence length of 1024 with a peak of about 10 GB. Training to good quality needs hundreds of millions of tokens; for large models, the PyTorch code on GPUs is faster.

### Training in your own loop

The same steps, as functions. The loss and the optimizer are yours:

```python
import mlx.nn as nn, mlx.optimizers as optim
from mlx_lm import load
from mlx_lm_littlebit import prepare_qat, quantize_model, save_model

model, tokenizer = load("Qwen/Qwen3-0.6B")
params = quantize_model(model, eff_bit=0.55, residual=True, use_itq=True)  # SVD + ITQ init
prepare_qat(model)  # only_littlebit=True: train the LittleBit layers only
loss_and_grad = nn.value_and_grad(model, my_loss)  # wrap your step in mx.compile for speed
opt = optim.AdamW(learning_rate=4e-5)
...
save_model("out", model)  # PyTorch checkpoint layout; add config.json with `params`
```

`quantize_model(..., svd="randomized")` gives the faster initialization. `prepare_qat` keeps the trained parameters in float32 (`dtype=`) and runs the LittleBit products in the model's dtype (`compute_dtype=`).

To continue training a saved LittleBit model, load it and call `unpack_model(model)`: the packed layers become trainable again (the signs are kept; the latent values start small, so that they can still flip).

### LoRA fine-tuning

mlx-lm's own LoRA commands work on LittleBit models:

```bash
mlx_lm.lora --model <littlebit model> --train --data <data> --adapter-path adapters
mlx_lm.fuse --model <littlebit model> --adapter-path adapters --save-path fused
```

The adapters train on top of the frozen 1-bit layers (the Metal kernels get a backward pass in training mode). `mlx_lm.fuse` keeps the model at 1 bit: each adapter is saved as a small 16-bit side branch (`<layer>.lora_a`, `<layer>.lora_b`) next to the packed factors, and this package loads it back. The original PyTorch code does not know these two tensors. `mlx_lm.fuse --dequantize` merges the adapters into dense 16-bit layers instead.

### Dense export

`mlx_lm.littlebit_dequantize` (from version 0.3.1) writes a LittleBit checkpoint as a dense one, for an mlx-lm without this package and for tools that read only dense weights:

```bash
mlx_lm.littlebit_dequantize --model <littlebit model> --mlx-path dense
```

Each LittleBit layer becomes one dense weight: the product of its factors, with the residual pair and a fused LoRA adapter. Phi-3 q/k/v layers are joined back into `qkv_proj`. The output has the size of the original model, so keep the LittleBit checkpoint for running on a Mac. The conversion reads one layer at a time and writes shards as they fill (`--max-shard-gb`, 2 by default); `--dtype` sets the output type (default: that of the checkpoint). On the Qwen3-8B shapes it takes 35 s and 6.5 GB of memory on an M4 16 GB, and gives 15 GB of bfloat16 weights that a plain mlx-lm loads. In Python: `dequantize_checkpoint(model_path, mlx_path)`.

### Validation

This code comes from the [littlebit-mlx](https://github.com/sonanakartbukucu24/littlebit-mlx) port, where it is checked against the original PyTorch code: Qwen3-8B 0.55 bpw gives WikiText-2 perplexity 24.489 (original 24.475), C4 32.091 (32.098) and ARC-Easy 0.444024 (0.444024); training gives the same forward outputs and gradients (error ≤ 1e-6). The tests check that a PyTorch checkpoint loaded and saved again keeps the same tensor names, shapes, signs and scales.

Training speed and stability, Qwen3-0.6B at 0.55 bits per weight with a residual pair and ITQ, on an M4 with 16 GB. The same plain loop for every row: next-token cross-entropy on WikiText-2, batches of 2 × 512 tokens, 200 steps, AdamW with warmup and cosine decay, only the LittleBit layers trained, 3 seeds; perplexity on 16k WikiText-2 test tokens (the base model gives 26.2; 200 steps is far from a trained model, this compares how fast each setup learns):

| setup | step | peak memory | initialization | perplexity, 3 seeds |
|---|---|---|---|---|
| 0.2.0 | 5.5 s | 15.0 GB | 183 s | — |
| 0.3.0, float32 products | 2.0 s | 11.1 GB | 70 s | 1380, 1398, 1215 |
| 0.3.0 (default) | 1.5 s | 7.9 GB | 70 s | 1035, 1380, 1148 |
| 0.3.0, `--svd randomized` | 1.5 s | 7.9 GB | 32 s | same as the full SVD on average (3 seeds, constant learning rate) |

The changes that make it faster give the same values in float32: the folded forward and its gradients match the per-branch form within 1e-6, and the thin SVD and the GPU (Newton–Schulz) ITQ solve the same problems as before (the ITQ quantization error is the same). Only the bfloat16 products change numbers (about 0.5% in the gradients), and the table shows no loss from them.

### License

**CC BY-NC 4.0** (non-commercial), because LittleBit is CC BY-NC 4.0. See `LICENSE` and `NOTICE`. mlx-lm (MIT) is a dependency and is not part of this package. Not affiliated with Samsung or Apple.

---

## Türkçe

[LittleBit](https://github.com/SamsungLabs/LittleBit) (NeurIPS 2025) ve LittleBit-2 (ICML 2026), bir dil modelinin doğrusal katmanlarını ağırlık başına bir bitin altına sıkıştırır. Her ağırlık, düşük ranklı iki işaret matrisine ve dört ölçek vektörüne dönüşür; isteğe bağlı olarak aynı biçimde bir residual çift de eklenir.

Bu paket LittleBit'i mlx-lm'e ekler. mlx-lm'i değiştirmez, ona bağımlıdır.

- mlx-lm, PyTorch kodunun formatındaki LittleBit checkpoint'lerini yükler: `mlx_lm.load`, `mlx_lm.generate`, `mlx_lm.chat`, `mlx_lm.server` ve `mlx_lm.evaluate` başka bir değişiklik olmadan çalışır.
- Metal çekirdekleri doğrudan 1-bit paketli ağırlıklar üzerinde çarpım yapar. 0.55 bitlik bir Qwen3-8B modelinin ağırlıkları 3.0 GB tutar (4-bit embedding ile 1.2 GB) ve M4'te saniyede ~33 token üretir (4-bit embedding ile 45).
- `mlx_lm.littlebit` komutu, yoğun bir modelden distillation ile LittleBit modeli eğitir.
- `mlx_lm.lora` ve `mlx_lm.fuse` ile LittleBit modelleri LoRA ile ince ayarlanır; birleştirilen model 1 bitte kalır.
- `quantize_model`, `prepare_qat`, `unpack_model` ve `save_model`, eğitim adımlarını kendi döngünüz için yapı taşları olarak verir.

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

mlx-lm'de kuantizasyon yöntemleri için bir eklenti arayüzü yok. Paket küçük bir `mlx_lm_littlebit.pth` dosyası kurar. Python açılırken bu dosya, ağır hiçbir şey yüklemeyen bir içe aktarma kancası ekler. `mlx_lm.utils` içe aktarıldığında kanca `mlx_lm.utils.load_model` ve `mlx_lm.utils.save_model`'ı sarmalar. LittleBit ağırlıkları (`<path>.U_packed`, `<path>.V_packed` ve ölçekler) olan checkpoint'ler LittleBit katmanlarıyla yüklenir, LittleBit katmanı olan modeller PyTorch checkpoint düzeninde kaydedilir; geri kalan her şey hiç değişmeden orijinal fonksiyonlara gider.

- Kancayı kapatmak için: `MLX_LM_LITTLEBIT_DISABLE=1`.
- Elle açmak için (örneğin `.pth` dosyalarının işlenmediği bir ortamda): `import mlx_lm_littlebit; mlx_lm_littlebit.install()`.

### LittleBit modeli eğitme

```bash
mlx_lm.littlebit --model Qwen/Qwen3-0.6B --mlx-path qwen3-0.6b-littlebit \
    --eff-bit 0.55 --residual --use-itq --seq-len 1024
```

Komut, çarpanları her ağırlığın SVD'sinden başlatır (`--use-itq`: LittleBit-2'nin ortak ITQ başlatması), sonra orijinal modelden distillation ile eğitir. Kayıp, PyTorch kodundaki gibi logit'ler arasındaki KL ıraksaması + `--l2l-scale` × katman çıktılarının ortalama kare hatasıdır. Çıktı PyTorch kodunun formatındadır; hem bu paket hem orijinal LittleBit değerlendirmesi onu açabilir.

Temel seçenekler: `--eff-bit` (hedef bit/ağırlık; `--residual` ile bütçe, PyTorch kodundaki gibi iki çifti ve ölçekleri birlikte kapsar), `--residual`, `--use-itq`, `--dataset wikitext2|c4|c4_wiki` ya da `--data-path <metin dosyası>`, `--seq-len`, `--batch-size`, `--grad-accum`, `--learning-rate`, `--epochs`, `--iters`, `--quant-func SmoothSign|STEBinary`, `--only-littlebit` (yalnızca LittleBit katmanlarını eğitir, norm katmanlarını değil), `--init-only` (yalnızca başlatır ve kaydeder, eğitmez), `--svd full|randomized` (randomized: yalnızca en büyük tekil vektörler, daha hızlı başlatma), `--grad-clip` (global gradyan normu; PyTorch kodundaki gibi 1.0, 0 kapatır), `--compute-dtype`, `--train-dtype`, `--no-compile`. Hepsi için: `mlx_lm.littlebit --help`.

Eğitim karma hassasiyetlidir: eğitilen parametreler ve optimizer durumu float32'dir, çarpımlar modelin tipinde (bfloat16) yapılır. Ölçekler çarpanlara gömülür, böylece her katman iki matmul olur. Eğitim adımı `mx.compile` ile derlenir.

16 GB'lık bir Mac'te Qwen3-0.6B, dizi uzunluğu 1024'te ~10 GB tepe bellekle eğitilir. İyi kaliteye ulaşmak yüz milyonlarca token gerektirir; büyük modeller için GPU'larda orijinal PyTorch kodu daha hızlıdır.

### Kendi döngünüzle eğitim

Aynı adımlar fonksiyon olarak da var. Kayıp fonksiyonu ve optimizer sizin:

```python
import mlx.nn as nn, mlx.optimizers as optim
from mlx_lm import load
from mlx_lm_littlebit import prepare_qat, quantize_model, save_model

model, tokenizer = load("Qwen/Qwen3-0.6B")
params = quantize_model(model, eff_bit=0.55, residual=True, use_itq=True)  # SVD + ITQ başlatma
prepare_qat(model)  # only_littlebit=True: yalnızca LittleBit katmanları eğitilir
loss_and_grad = nn.value_and_grad(model, my_loss)  # hız için adımı mx.compile ile sarın
opt = optim.AdamW(learning_rate=4e-5)
...
save_model("out", model)  # PyTorch checkpoint düzeni; `params` ile bir config.json ekleyin
```

`quantize_model(..., svd="randomized")` daha hızlı başlatır. `prepare_qat` eğitilen parametreleri float32'de tutar (`dtype=`) ve LittleBit çarpımlarını modelin tipinde yapar (`compute_dtype=`).

Kaydedilmiş bir LittleBit modelinin eğitimine devam etmek için modeli yükleyip `unpack_model(model)` çağırın: paketli katmanlar yeniden eğitilebilir hale gelir (işaretler korunur; gizli değerler küçük başlar ki işaretler hâlâ değişebilsin).

### LoRA ile ince ayar

mlx-lm'in kendi LoRA komutları LittleBit modellerinde çalışır:

```bash
mlx_lm.lora --model <littlebit modeli> --train --data <veri> --adapter-path adapters
mlx_lm.fuse --model <littlebit modeli> --adapter-path adapters --save-path fused
```

Adaptörler donmuş 1-bit katmanların üzerinde eğitilir (eğitim modunda Metal çekirdeklerine geri yayılım eklenir). `mlx_lm.fuse` modeli 1 bitte tutar: her adaptör, paketli çarpanların yanında küçük bir 16-bit yan dal (`<katman>.lora_a`, `<katman>.lora_b`) olarak kaydedilir ve bu paket onu geri yükler. Orijinal PyTorch kodu bu iki tensörü tanımaz. `mlx_lm.fuse --dequantize` ise adaptörleri yoğun 16-bit katmanlara gömer.

### Yoğun dışa aktarma

`mlx_lm.littlebit_dequantize` (0.3.1 sürümünden itibaren) bir LittleBit checkpoint'ini yoğun bir checkpoint olarak yazar; bu paketin kurulu olmadığı bir mlx-lm ve yalnızca yoğun ağırlık okuyan araçlar için:

```bash
mlx_lm.littlebit_dequantize --model <littlebit modeli> --mlx-path dense
```

Her LittleBit katmanı tek bir yoğun ağırlık olur: çarpanlarının çarpımı, residual çift ve birleştirilmiş LoRA adaptörü dahil. Phi-3'ün q/k/v katmanları yeniden `qkv_proj` olarak birleştirilir. Çıktı orijinal model boyutundadır; Mac'te çalıştırmak için LittleBit checkpoint'ini saklayın. Dönüştürme her seferinde bir katman okur ve dolan parçaları diske yazar (`--max-shard-gb`, varsayılan 2); `--dtype` çıktı türünü seçer (varsayılan: checkpoint'inki). Qwen3-8B boyutlarında M4 16 GB'ta 35 s ve 6,5 GB bellek sürer ve standart bir mlx-lm'in yüklediği 15 GB bfloat16 ağırlık üretir. Python'da: `dequantize_checkpoint(model_path, mlx_path)`.

### Doğrulama

Bu kod [littlebit-mlx](https://github.com/sonanakartbukucu24/littlebit-mlx) portundan geliyor ve orada orijinal PyTorch koduna karşı kontrol edildi: 0.55 bitlik Qwen3-8B'de WikiText-2 perplexity 24.489 (orijinal 24.475), C4 32.091 (32.098), ARC-Easy 0.444024 (0.444024). Eğitimde ileri geçiş çıktıları ve gradyanlar aynı (hata ≤ 1e-6). Testler, yüklenip yeniden kaydedilen bir PyTorch checkpoint'inin tensör adlarını, şekillerini, işaretlerini ve ölçeklerini koruduğunu da kontrol ediyor.

Eğitim hızı ve kararlılığı; Qwen3-0.6B, 0.55 bit/ağırlık, residual çift ve ITQ, M4 16 GB. Her satırda aynı sade döngü: WikiText-2 üzerinde bir sonraki token cross-entropy'si, 2 × 512 token'lık batch'ler, 200 adım, warmup ve cosine düşüşlü AdamW, yalnızca LittleBit katmanları eğitiliyor, 3 tohum. Perplexity 16 bin WikiText-2 test token'ında ölçüldü (temel model 26.2 verir; 200 adım eğitilmiş bir modelden çok uzaktır, burada her ayarın ne kadar hızlı öğrendiği karşılaştırılıyor):

| ayar | adım | tepe bellek | başlatma | perplexity, 3 tohum |
|---|---|---|---|---|
| 0.2.0 | 5.5 s | 15.0 GB | 183 s | — |
| 0.3.0, float32 çarpımlar | 2.0 s | 11.1 GB | 70 s | 1380, 1398, 1215 |
| 0.3.0 (varsayılan) | 1.5 s | 7.9 GB | 70 s | 1035, 1380, 1148 |
| 0.3.0, `--svd randomized` | 1.5 s | 7.9 GB | 32 s | ortalamada tam SVD ile aynı (3 tohum, sabit öğrenme oranı) |

Hızlandıran değişiklikler float32'de aynı değerleri verir: birleştirilmiş ileri geçiş ve gradyanları, kol kol hesaplanan biçimle 1e-6 içinde aynıdır; thin SVD ve GPU'daki (Newton–Schulz) ITQ öncekiyle aynı problemleri çözer (ITQ kuantizasyon hatası aynıdır). Yalnızca bfloat16 çarpımlar sayıları değiştirir (gradyanlarda yaklaşık %0.5), ve tablo bundan bir kayıp göstermiyor.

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
