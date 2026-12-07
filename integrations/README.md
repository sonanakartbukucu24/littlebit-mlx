# littlebit-mlx — mlx-lm integration

**[English](#english)** · **[Türkçe](#türkçe)**

This part of the repository adds [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) to [mlx-lm](https://github.com/ml-explore/mlx-lm) as a quantization method of its own, in two forms: a patch for an mlx-lm clone (`integrations/mlx-lm`) and a pip package for the unmodified mlx-lm (`integrations/pypi/mlx-lm-littlebit`). For the standalone `littlebit_mlx` package, see the [main README](../README.md). Commands below are run from the root of the repository.

Deponun bu bölümü, [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit)'i [mlx-lm](https://github.com/ml-explore/mlx-lm)'e ayrı bir kuantizasyon yöntemi olarak iki biçimde ekler: bir mlx-lm klonu için patch (`integrations/mlx-lm`) ve değiştirilmemiş mlx-lm için pip paketi (`integrations/pypi/mlx-lm-littlebit`). Bağımsız `littlebit_mlx` paketi için [ana README'ye](../README.md) bakın. Aşağıdaki komutlar deponun kökünden çalıştırılır.

---

## English

With this integration, mlx-lm loads LittleBit checkpoints by itself, with no patch at run time, and the new `mlx_lm.littlebit` command trains LittleBit models, next to `mlx_lm.dwq` and `mlx_lm.awq`.

### What is in `integrations/mlx-lm/`

| path | content |
|---|---|
| `files/mlx_lm/kernels/littlebit.py` | Metal kernels on the 1-bit packed factors: decode GEMVs and a tiled prefill GEMM |
| `files/mlx_lm/layers/littlebit.py` | `LittleBitLinear` (`packed` / `folded`, fp16 balancing), bit packing, `littlebit_quantize` |
| `files/mlx_lm/quant/littlebit.py` | training: SVD / ITQ initialization, SmoothSign / STE, distillation, export in the PyTorch format |
| `files/mlx_lm/LITTLEBIT.md` | documentation inside mlx-lm |
| `files/tests/test_littlebit.py` | 9 tests |
| `mlx-lm.patch` | changes to existing mlx-lm files: `utils.py` (+15 lines: detection in `load_model`, optional head quantization), `cli.py` and `pyproject.toml` (the `littlebit` command), `LEARNED_QUANTS.md` (a link to `LITTLEBIT.md`) |
| `BASE_COMMIT` | the mlx-lm commit that the patch was made and tested on (`3c5fda5`) |
| `install.sh` | applies the patch and copies the files into an mlx-lm clone |

### Install

```bash
git clone https://github.com/ml-explore/mlx-lm.git
git -C mlx-lm checkout 3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca   # optional: the tested commit
sh integrations/mlx-lm/install.sh mlx-lm
pip install -e mlx-lm
```

On a different mlx-lm commit, `install.sh` prints a note, and the patch may need small changes.

### Use

```bash
mlx_lm.generate  --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Hello"
mlx_lm.littlebit --model Qwen/Qwen3-0.6B --mlx-path out --eff-bit 0.55 --residual --use-itq
```

`load_model` finds the LittleBit layers from the checkpoint weights (`<path>.U_packed`, `<path>.V_packed` and the scales), so `mlx_lm.chat`, `mlx_lm.server` and `mlx_lm.evaluate` also work. Options go through mlx-lm's model configuration:

```python
from mlx_lm import load
model, tokenizer = load(
    "LittleBitLLM/littlebit-qwen3-8b-0.55bpw",
    model_config={"littlebit_mode": "packed", "littlebit_head_bits": 4},
)
```

- `littlebit_mode`: `"packed"` (default) keeps the factors at 1 bit and uses the Metal kernels; `"folded"` stores dense factors (faster prefill, 16× the weight memory).
- `littlebit_head_bits`: quantizes the embeddings and `lm_head`, which LittleBit keeps in 16 bits.

The options of `mlx_lm.littlebit` are in `files/mlx_lm/LITTLEBIT.md`.

### Checks

Apple M4, 16 GB, mlx 0.32.4, mlx-lm at `3c5fda5`:

| check | result |
|---|---|
| `install.sh` on a fresh mlx-lm clone | files equal to the development clone |
| `tests/test_littlebit.py` | 9 tests pass: kernels vs dense matmuls, bit packing, rank rule of the PyTorch code, SmoothSign / STE gradients, initialization, train → save → `load_model` (packed and folded), head quantization |
| mlx-lm's own tests | pass: `test_models` (136), `test_awq`, `test_tuner_utils`, `test_kernels`, `test_model_packages`, `test_losses` |
| tiny Llama, Qwen3, Phi-3 checkpoints of `tests/fixtures` through `load_model` | match Hugging Face transformers logits within bf16 precision, as the `littlebit_mlx` package |
| decode on Qwen3-8B shapes (0.55 bpw, residual) | 32.8 tok/s with a 16-bit head, 45.5 tok/s with a 4-bit head, as the `littlebit_mlx` package |
| `mlx_lm.littlebit` on Qwen3-0.6B, 3 steps | trains and saves; `mlx_lm.generate` loads the result with no patch |

`test_models`, `test_awq` and `test_tuner_utils` call `mx.distributed.init()`, which aborts on this machine because conda's MPICH is installed (MLX expects Open MPI). This also happens without the integration. These suites were run with a one-process `ring` group.

### PyPI package: `integrations/pypi/mlx-lm-littlebit`

The same code is also packaged as a plugin for the unmodified mlx-lm, so it can be installed with pip instead of patching an mlx-lm clone:

```bash
pip install mlx-lm-littlebit     # after it is uploaded to PyPI
mlx_lm.generate  --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Hello"
mlx_lm.littlebit --model Qwen/Qwen3-0.6B --eff-bit 0.55 --residual --use-itq
```

mlx-lm has no plugin interface for quantization methods. The wheel installs `mlx_lm_littlebit.pth`: at Python start it adds an import hook that imports nothing heavy, and when `mlx_lm.utils` is imported, the hook wraps `load_model` and `save_model`. LittleBit checkpoints load with LittleBit layers and LittleBit models save in the PyTorch checkpoint layout; everything else goes to mlx-lm unchanged. `MLX_LM_LITTLEBIT_DISABLE=1` turns the hook off. The package has its own README (shown on PyPI), license files and 27 tests.

Version 0.2.0 adds the following on top of the faithful port (only in this package for now; the patch for an mlx-lm clone does not have them yet):

- LoRA through mlx-lm's own `mlx_lm.lora` and `mlx_lm.fuse`. The Metal kernels get a backward pass in training mode, and the fused model stays at 1 bit: each adapter is a small 16-bit side branch saved next to the packed factors (`--dequantize` gives dense layers instead).
- Building blocks for your own training loop: `quantize_model` (SVD, ITQ and rank-one scales, as in the PyTorch code), `prepare_qat`, `unpack_model` (continue training a saved LittleBit model) and `save_model` (also behind `mlx_lm.utils.save_model`).
- `mlx_lm.littlebit --init-only` (initialize and save without training) and `--only-littlebit` (train only the LittleBit layers).

Version 0.3.0 makes training faster and lighter, without a loss in the measured quality:

- Mixed precision: the trained parameters stay in float32, the products run in bfloat16, and the scales are folded into the factors so that each layer is two matmuls (the main and residual pairs together). The step is compiled with `mx.compile`.
- Faster initialization: a thin SVD (the same singular vectors without the full square factors), ITQ on the GPU with Newton–Schulz iterations instead of a CPU SVD per step, and `--svd randomized` as an option.
- `--grad-clip 1.0` by default, the `max_grad_norm` of the Hugging Face Trainer that the PyTorch code uses.

On Qwen3-0.6B (0.55 bits per weight, residual, ITQ, M4 16 GB) a training step went from 5.5 s and 15.0 GB to 1.5 s and 7.9 GB, and the initialization from 183 s to 70 s (32 s with `--svd randomized`). The package README has the measurements. In a three-seed comparison with the same plain training loop, warmup and cosine decay, 200 steps, the 0.3.0 defaults reached WikiText-2 perplexity 1035 / 1380 / 1148 at 0.544 bits per weight. The thin SVD is also in the `littlebit_mlx` package and in the mlx-lm patch; the other 0.3.0 changes are only in this package.

Version 0.3.1 adds `mlx_lm.littlebit_dequantize`, which writes a LittleBit checkpoint as a dense one that an mlx-lm without this package loads (35 s and 6.5 GB of memory for the Qwen3-8B shapes; the output has the size of the original model). The package README describes it.

The bit budget counts the residual pair and the scales, as the PyTorch code does: `--eff-bit 0.55 --residual` gives `split_dim` 544 for a 4096×4096 layer, not 1120.

Measured again on 2026-12-07, with and without the ITQ initialization (`--use-itq`). Qwen3-0.6B, `--eff-bit 0.55 --residual` (0.544 bits per weight), 200 steps of the same plain loop on WikiText-2 train (batch 2 × 512 tokens, AdamW, 10 warmup steps to 1e-4, then cosine decay), WikiText-2 test perplexity on 32 × 512 tokens, M4 16 GB, three seeds:

| | perplexity, seeds 0 / 1 / 2 | geometric mean | spread (max / min) | step | peak memory | initialization |
|---|---|---|---|---|---|---|
| with ITQ | 1035 / 1380 / 1148 | **1179** | 1.33× | 1.29 s | 7.9 GB | 70 s |
| without ITQ | 1548 / 1457 / 1559 | 1521 | 1.07× | 1.45 s | 7.9 GB | 54 s |

ITQ lowers the perplexity by 22 % for 16 s more initialization, paid once per conversion. Without ITQ every seed starts from the same factors and only the data order changes, so the spread is smaller: part of the spread with ITQ comes from its random starting rotation. The seed 0 result with ITQ is the same as in the run of 2026-12-05 (1035), so the measurement repeats. The step times are those of seed 0.

| check | result |
|---|---|
| `python -m build` | `mlx_lm_littlebit-0.3.1.tar.gz` and `mlx_lm_littlebit-0.3.1-py3-none-any.whl`, metadata 2.4, `License-Expression: CC-BY-NC-4.0` |
| `twine check --strict` | passes for both files |
| wheel in a clean virtual environment | 25 tests pass; the other 2 need the test fixtures of this repository and are skipped outside it (they pass inside it); Python start does not import mlx; both hooks are active after `import mlx_lm.utils` |
| PyTorch checkpoints (Llama, Phi-3 fixtures) loaded and saved again | same tensor names, shapes, packed signs and scales |
| stock `mlx_lm.lora`, Qwen3-0.6B LittleBit (`--init-only`), 30 steps, 4 layers | validation loss 17.2 → 4.7 |
| stock `mlx_lm.fuse` on that adapter | 1-bit model with 28 adapters, loads and generates; `--dequantize` gives dense layers |
| decode speed of a packed layer | unchanged (the backward pass is only used in training mode) |
| `mlx_lm.littlebit` from the wheel, Qwen3-0.6B, 2 steps | trains and saves |
| `python -m mlx_lm generate` on that output | loads it through the hook; with `MLX_LM_LITTLEBIT_DISABLE=1` the same command fails ("parameters not in model"), so the support comes from the package |

To build and upload (needs a PyPI account and an API token):

```bash
cd integrations/pypi/mlx-lm-littlebit
python -m build
twine upload dist/*            # or first: twine upload --repository testpypi dist/*
```

### License and upstream

The integration files derive from SamsungLabs/LittleBit, which has the **CC BY-NC 4.0** license (non-commercial). mlx-lm has the MIT license. For this reason, the integration cannot go to the official mlx-lm repository; it is for a personal fork. mlx-lm's contribution rules also require that the person who submits code understands every line, discloses the use of AI tools, and writes their own commit messages and pull requests.

---

## Türkçe

Bu entegrasyonla mlx-lm, LittleBit checkpoint'lerini çalışma anında hiçbir yama gerekmeden kendisi yükler. Yeni `mlx_lm.littlebit` komutu da `mlx_lm.dwq` ve `mlx_lm.awq`'nun yanında LittleBit modeli eğitir.

### `integrations/mlx-lm/` içinde ne var

| yol | içerik |
|---|---|
| `files/mlx_lm/kernels/littlebit.py` | 1-bit paketli çarpanlar üzerinde Metal çekirdekleri: decode GEMV'leri ve döşemeli prefill GEMM'i |
| `files/mlx_lm/layers/littlebit.py` | `LittleBitLinear` (`packed` / `folded`, fp16 dengeleme), bit paketleme, `littlebit_quantize` |
| `files/mlx_lm/quant/littlebit.py` | eğitim: SVD / ITQ başlatma, SmoothSign / STE, distillation, PyTorch formatında kayıt |
| `files/mlx_lm/LITTLEBIT.md` | mlx-lm içindeki belge |
| `files/tests/test_littlebit.py` | 9 test |
| `mlx-lm.patch` | mlx-lm'in mevcut dosyalarındaki değişiklikler: `utils.py` (+15 satır: `load_model`'da algılama, isteğe bağlı head kuantizasyonu), `cli.py` ve `pyproject.toml` (`littlebit` komutu), `LEARNED_QUANTS.md` (`LITTLEBIT.md`'ye bağlantı) |
| `BASE_COMMIT` | patch'in hazırlandığı ve test edildiği mlx-lm commit'i (`3c5fda5`) |
| `install.sh` | patch'i uygular ve dosyaları bir mlx-lm klonuna kopyalar |

### Kurulum

```bash
git clone https://github.com/ml-explore/mlx-lm.git
git -C mlx-lm checkout 3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca   # isteğe bağlı: test edilen commit
sh integrations/mlx-lm/install.sh mlx-lm
pip install -e mlx-lm
```

mlx-lm'in başka bir commit'inde `install.sh` bir uyarı yazar; patch küçük düzeltmeler gerektirebilir.

### Kullanım

```bash
mlx_lm.generate  --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Merhaba"
mlx_lm.littlebit --model Qwen/Qwen3-0.6B --mlx-path out --eff-bit 0.55 --residual --use-itq
```

`load_model`, LittleBit katmanlarını checkpoint ağırlıklarından (`<path>.U_packed`, `<path>.V_packed` ve ölçekler) tanır. Bu yüzden `mlx_lm.chat`, `mlx_lm.server` ve `mlx_lm.evaluate` de çalışır. Ayarlar mlx-lm'in model yapılandırmasıyla verilir:

```python
from mlx_lm import load
model, tokenizer = load(
    "LittleBitLLM/littlebit-qwen3-8b-0.55bpw",
    model_config={"littlebit_mode": "packed", "littlebit_head_bits": 4},
)
```

- `littlebit_mode`: `"packed"` (varsayılan) çarpanları 1 bit tutar ve Metal çekirdeklerini kullanır. `"folded"` yoğun çarpanlar saklar: prefill daha hızlıdır, ağırlıklar 16 kat bellek tutar.
- `littlebit_head_bits`: LittleBit'in 16-bit bıraktığı embedding ve `lm_head`'i kuantize eder.

`mlx_lm.littlebit` seçenekleri `files/mlx_lm/LITTLEBIT.md` dosyasında.

### Kontroller

Apple M4, 16 GB, mlx 0.32.4, mlx-lm `3c5fda5`:

| kontrol | sonuç |
|---|---|
| `install.sh`, temiz bir mlx-lm klonunda | dosyalar geliştirme klonundakilerle aynı |
| `tests/test_littlebit.py` | 9 test geçiyor: çekirdekler yoğun matmul'a karşı, bit paketleme, PyTorch kodunun rank kuralı, SmoothSign / STE gradyanları, başlatma, eğit → kaydet → `load_model` (packed ve folded), head kuantizasyonu |
| mlx-lm'in kendi testleri | geçiyor: `test_models` (136), `test_awq`, `test_tuner_utils`, `test_kernels`, `test_model_packages`, `test_losses` |
| `tests/fixtures` altındaki küçük Llama, Qwen3, Phi-3 checkpoint'leri `load_model` ile | Hugging Face transformers logit'leriyle bf16 hassasiyetinde eşleşiyor; `littlebit_mlx` paketiyle aynı |
| Qwen3-8B boyutlarında decode (0.55 bit, residual) | 16-bit head ile 32.8 tok/s, 4-bit head ile 45.5 tok/s; `littlebit_mlx` paketiyle aynı |
| `mlx_lm.littlebit`, Qwen3-0.6B, 3 adım | eğitip kaydediyor; `mlx_lm.generate` sonucu yamasız açıyor |

`test_models`, `test_awq` ve `test_tuner_utils`, `mx.distributed.init()` çağırıyor. Bu çağrı, Anaconda'nın MPICH paketi kurulu olduğu için bu makinede süreci durduruyor (MLX Open MPI bekliyor). Aynı durum entegrasyon olmadan da yaşanıyor. Bu test paketleri tek süreçlik `ring` grubuyla çalıştırıldı.

### PyPI paketi: `integrations/pypi/mlx-lm-littlebit`

Aynı kod, değiştirilmemiş mlx-lm için bir eklenti olarak da paketlendi. Böylece bir mlx-lm klonuna patch uygulamak yerine pip ile kurulabilir:

```bash
pip install mlx-lm-littlebit     # PyPI'a yüklendikten sonra
mlx_lm.generate  --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Merhaba"
mlx_lm.littlebit --model Qwen/Qwen3-0.6B --eff-bit 0.55 --residual --use-itq
```

mlx-lm'de kuantizasyon yöntemleri için bir eklenti arayüzü yok. Wheel, `mlx_lm_littlebit.pth` dosyasını kurar: Python açılırken ağır hiçbir şey yüklemeyen bir içe aktarma kancası ekler; `mlx_lm.utils` içe aktarıldığında kanca `load_model` ve `save_model`'ı sarmalar. LittleBit checkpoint'leri LittleBit katmanlarıyla yüklenir, LittleBit modelleri PyTorch checkpoint düzeninde kaydedilir; geri kalan her şey hiç değişmeden mlx-lm'e gider. `MLX_LM_LITTLEBIT_DISABLE=1` kancayı kapatır. Paketin kendi README'si (PyPI'da görünen), lisans dosyaları ve 27 testi var.

0.2.0 sürümü, orijinale sadık portun üzerine şunları ekler (şimdilik yalnızca bu pakette; mlx-lm klonu için olan patch'te henüz yok):

- mlx-lm'in kendi `mlx_lm.lora` ve `mlx_lm.fuse` komutlarıyla LoRA. Metal çekirdekleri eğitim modunda geri yayılım kazanır ve birleştirilen model 1 bitte kalır: her adaptör, paketli çarpanların yanına kaydedilen küçük bir 16-bit yan daldır (`--dequantize` bunun yerine yoğun katmanlar verir).
- Kendi eğitim döngünüz için yapı taşları: `quantize_model` (PyTorch kodundaki gibi SVD, ITQ ve rank-one ölçekler), `prepare_qat`, `unpack_model` (kaydedilmiş bir LittleBit modelinin eğitimine devam) ve `save_model` (`mlx_lm.utils.save_model`'ın arkasında da çalışır).
- `mlx_lm.littlebit --init-only` (eğitmeden başlatıp kaydeder) ve `--only-littlebit` (yalnızca LittleBit katmanlarını eğitir).

0.3.0 sürümü eğitimi, ölçülen kaliteden kayıp olmadan daha hızlı ve hafif yapar:

- Karma hassasiyet: eğitilen parametreler float32'de kalır, çarpımlar bfloat16'da yapılır, ölçekler çarpanlara gömülür; böylece her katman iki matmul olur (ana ve residual çift birlikte). Eğitim adımı `mx.compile` ile derlenir.
- Daha hızlı başlatma: thin SVD (tam kare çarpanlar olmadan aynı tekil vektörler), her adımda CPU'da SVD yerine GPU'da Newton–Schulz iterasyonlarıyla ITQ, ve seçenek olarak `--svd randomized`.
- Varsayılan `--grad-clip 1.0`: PyTorch kodunun kullandığı Hugging Face Trainer'ın `max_grad_norm` değeri.

Qwen3-0.6B'de (0.55 bit/ağırlık, residual, ITQ, M4 16 GB) bir eğitim adımı 5,5 s ve 15,0 GB'tan 1,5 s ve 7,9 GB'a, başlatma 183 s'den 70 s'ye indi (`--svd randomized` ile 32 s). Ölçümler paketin README'sinde. Aynı sade eğitim döngüsüyle (warmup ve cosine düşüş, 200 adım) yapılan üç tohumluk karşılaştırmada 0.3.0 varsayılanları 0,544 bit/ağırlıkta WikiText-2 perplexity 1035 / 1380 / 1148'e ulaştı. Thin SVD `littlebit_mlx` paketinde ve mlx-lm patch'inde de var; 0.3.0'ın diğer değişiklikleri yalnızca bu pakette.

0.3.1 sürümü `mlx_lm.littlebit_dequantize` komutunu ekler: bir LittleBit checkpoint'ini, bu paketin kurulu olmadığı bir mlx-lm'in yüklediği yoğun bir checkpoint olarak yazar (Qwen3-8B boyutlarında 35 s ve 6,5 GB bellek; çıktı orijinal model boyutundadır). Ayrıntılar paketin README'sinde.

Bit bütçesi, PyTorch kodundaki gibi residual çifti ve ölçekleri de sayar: 4096×4096 bir katmanda `--eff-bit 0.55 --residual` ile `split_dim` 1120 değil 544 olur.

2026-12-07'de ITQ başlatması (`--use-itq`) açık ve kapalı olarak yeniden ölçüldü. Qwen3-0.6B, `--eff-bit 0.55 --residual` (0,544 bit/ağırlık), WikiText-2 train üzerinde aynı sade döngüyle 200 adım (batch 2 × 512 token, AdamW, 1e-4'e 10 adım warmup, ardından cosine düşüş), 32 × 512 token üzerinde WikiText-2 test perplexity, M4 16 GB, üç tohum:

| | perplexity, tohum 0 / 1 / 2 | geometrik ortalama | yayılım (en büyük / en küçük) | adım | en yüksek bellek | başlatma |
|---|---|---|---|---|---|---|
| ITQ ile | 1035 / 1380 / 1148 | **1179** | 1,33× | 1,29 s | 7,9 GB | 70 s |
| ITQ olmadan | 1548 / 1457 / 1559 | 1521 | 1,07× | 1,45 s | 7,9 GB | 54 s |

ITQ, dönüştürme başına bir kez ödenen 16 s'lik ek başlatma karşılığında perplexity'yi %22 düşürür. ITQ olmadan her tohum aynı çarpanlarla başlar, yalnızca veri sırası değişir; bu yüzden yayılım daha küçüktür: ITQ'lu yayılımın bir kısmı, rastgele başlangıç döndürmesinden gelir. ITQ'lu tohum 0 sonucu, 2026-12-05 ölçümüyle aynı (1035); yani ölçüm tekrarlanabiliyor. Adım süreleri tohum 0'ınkiler.

| kontrol | sonuç |
|---|---|
| `python -m build` | `mlx_lm_littlebit-0.3.1.tar.gz` ve `mlx_lm_littlebit-0.3.1-py3-none-any.whl`, meta veri 2.4, `License-Expression: CC-BY-NC-4.0` |
| `twine check --strict` | iki dosya için de geçiyor |
| wheel, temiz bir sanal ortamda | 25 test geçiyor; diğer 2 test bu deponun test verilerine ihtiyaç duyar, depo dışında atlanır (depo içinde geçer); Python açılışında mlx yüklenmiyor; `import mlx_lm.utils` sonrası iki kanca da etkin |
| PyTorch checkpoint'leri (Llama, Phi-3 fixture'ları) yüklenip yeniden kaydedildiğinde | aynı tensör adları, şekiller, paketli işaretler ve ölçekler |
| standart `mlx_lm.lora`, Qwen3-0.6B LittleBit (`--init-only`), 30 adım, 4 katman | doğrulama kaybı 17,2 → 4,7 |
| o adaptörle standart `mlx_lm.fuse` | 28 adaptörlü 1-bit model; yükleniyor ve metin üretiyor; `--dequantize` yoğun katmanlar veriyor |
| paketli katmanın decode hızı | değişmedi (geri yayılım yalnızca eğitim modunda kullanılıyor) |
| wheel'den gelen `mlx_lm.littlebit`, Qwen3-0.6B, 2 adım | eğitip kaydediyor |
| o çıktı üzerinde `python -m mlx_lm generate` | kanca üzerinden açıyor; `MLX_LM_LITTLEBIT_DISABLE=1` ile aynı komut başarısız oluyor ("parameters not in model"), yani desteği paket sağlıyor |

Derleyip yüklemek için (PyPI hesabı ve API token'ı gerekir):

```bash
cd integrations/pypi/mlx-lm-littlebit
python -m build
twine upload dist/*            # ya da önce: twine upload --repository testpypi dist/*
```

### Lisans ve resmi mlx-lm

Entegrasyon dosyaları **CC BY-NC 4.0** (ticari olmayan kullanım) lisanslı SamsungLabs/LittleBit'ten türetildi. mlx-lm ise MIT lisanslı. Bu yüzden entegrasyon resmi mlx-lm deposuna gönderilemez; kişisel bir kopya (fork) içindir. Ayrıca mlx-lm'in katkı kuralları, kodu gönderen kişinin her satırı anlamasını, yapay zeka araçlarını kullandıysa bunu belirtmesini ve commit mesajlarını ve PR'ları kendisinin yazmasını istiyor.

---

## Citation / Atıf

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
