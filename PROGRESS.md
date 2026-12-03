# PROGRESS — mlx-littlebit

Son güncelleme: 2026-12-03

## Nerede çalışıyoruz

- Yerel dizin: `/Users/om1f/Documents/Python/mlx-littlebit`
- **Devam edilecek dal:** `sonanakartbukucu24/littlebit-mlx` reposunun **`byOm1f`** dalı
  (yerel ilk commit `2acdcca`, `main` → fork `byOm1f` olarak push edildi)
- Diğer remote: `origin` → `https://github.com/Om1f/mlx-littlebit.git`
- Ortam: macOS (Apple Silicon), 16 GB RAM, Python 3.14,
  `mlx 0.32.4`, `mlx-lm 0.32.0`, `numpy`, `safetensors`
- İndirilen test modeli: `models/qwen3-8b-littlebit` (~2.8 GB, `.gitignore`'da)

## Amaç

Samsung Labs [LittleBit](https://github.com/SamsungLabs/LittleBit) sub‑1‑bit
quantization'ını MLX ile çalıştırmak: HF'deki LittleBit checkpoint'lerini
(`config.json` + `littlebit_config.json` + bit‑packed safetensors) mlx‑lm ile
yüklemek ve üretim yapmak.

LittleBit matematiği:

```
W ≈ diag(u1) · U · diag(u2·v1) · V · diag(v2),   U, V ∈ {-1, +1}
y = u1 · ( ( (x·v2) @ Vᵀ) · (v1·u2) ) @ Uᵀ  (+ residual çifti)
```

## Yapılanlar (tamamlandı)

| Dosya | İçerik |
|---|---|
| `mlx_littlebit/binary.py` | `pack_binary` / `unpack_binary` (int32, 32 değer/kelime, LSB‑first; referans packer ile birebir) |
| `mlx_littlebit/layer.py` | `LittleBitLinear` (folded iki matmul), `fold_factors` / `fold_littlebit` (residual dahil), `LittleBitPackedLinear` + `binary_matmul` Metal kernel (`littlebit_binmm`) |
| `mlx_littlebit/loading.py` | LittleBit checkpoint tespiti; `fold=True` dense / `fold=False` packed mod; `U_packed` + `*_shape` + ölçeklerden katman kurma; legacy float faktörleri destekleme; `load_littlebit_model()` |
| `mlx_littlebit/patch.py` | `mlx.nn.LittleBitLinear`, `mlx_lm.utils.load_model` yaması, `mlx_littlebit.load()` |
| `mlx_littlebit/convert.py` | LittleBit → dense MLX safetensors (stok mlx‑lm uyumu), CLI |
| `tests/run_tests.py` | NumPy referanslı bit/fold testleri, packed Metal testi, sentetik LittleBit Llama checkpoint ile uçtan uca yükleme (folded + packed), dense dönüşüm testi |
| `scripts/run_real_model.py` | Gerçek checkpoint yükle + stream üretim + bellek/hız ölçümü |
| `scripts/probe_real_model.py` | PPL + chat/raw prompt testi |
| `README.md`, `pyproject.toml`, `.gitignore` | Dokümantasyon, paket, büyük dosyaların hariç tutulması |

Mod seçimi:
- Varsayılan: `fold=True` (dense bf16 `W_in`/`W_out`).
- Paketli: `load_littlebit_model(..., fold=False)` veya `MLX_LITTLEBIT_PACKED=1`.
- Gelişmiş kullanım: `import mlx_littlebit; mlx_littlebit.patch()` sonrası
  normal `mlx_lm.load(...)` / `mlx_lm.generate(...)`.

## Doğrulama sonuçları

- `python tests/run_tests.py` → **hepsi geçiyor**.
  - Sentetik uçtan uca folded: dense modelle **max fark 0.00e+00**.
  - Sentetik uçtan uca packed: dense modelle **max fark 0.00e+00**.
- Gerçek model: [`LittleBitLLM/littlebit-qwen3-8b-0.55bpw`](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw)
  (Qwen3‑8B, LittleBit‑2, 0.55 bpw, residual, 252 quantized linear):

| | Folded (dense bf16) | Packed (Metal) |
|---|---:|---:|
| RAM | 9.91 GB | **2.97 GB** |
| Yükleme | ~5.4 s | **~0.9–1.6 s** |
| Hız | ~10 tok/s | **~20 tok/s** (≈50 ms/token) |
| PPL (119 token passage) | 13.19 | **13.19** |
| Üretilen metin | aynı | **birebir aynı** |

- Gerçek checkpoint header + tek katman byte doğrulaması: `U_packed` int32,
  `*_shape` I64, ölçekler BF16; unpack sonucu tam `{-1,+1}`; fold sonlu/makul.
- Model kalitesi: checkpoint 0.5 epoch erken distillation (kart: WikiText PPL
  24.48, ARC‑Easy 44 vs 83). Türkçe chat promptlarında `"2017. 2017."` gibi
  tekrarlar **model kalitesi**, yükleme/kernel hatası değil. Ham İngilizce
  tamamlamalar akıcı; PPL 13.19 rastgeleliğin (151936) çok altında.

## Komutlar

```bash
# testler
python tests/run_tests.py

# gerçek model (folded)
python scripts/run_real_model.py models/qwen3-8b-littlebit 16

# gerçek model (packed Metal)
MLX_LITTLEBIT_PACKED=1 python scripts/run_real_model.py models/qwen3-8b-littlebit 16

# PPL + prompt probe
python scripts/probe_real_model.py models/qwen3-8b-littlebit

# dense'e çevir
python -m mlx_littlebit.convert --src models/qwen3-8b-littlebit --dst models/dense
```

```python
import mlx_littlebit
mlx_littlebit.patch()
from mlx_lm import load, generate
model, tok = load("models/qwen3-8b-littlebit")
print(generate(model, tok, prompt="The capital of France is", max_tokens=32))
```

## Bilinen eksikler / sınırlar

1. **Kernel prefill maliyeti:** her `(batch, output_row)` için ayrı simdgroup;
   prompt prefill'de paketli ağırlıklar batch'teki her token için yeniden
   okunuyor. Decode iyi, uzun prompt'larda daha yavaş.
2. **Füzyon yok:** katman başına stage1 + stage2 ayrı kernel çağrıları
   (residual varsa 4). Tek füzyonlu kernel daha hızlı olur.
3. **Core MLX modu değil:** `libmlx`'e C++ quantization modu eklenmedi; Python
   katmanı + `mx.fast.metal_kernel`. `mlx.nn`'e isim yaması var.
4. **Mimari eşleşmesi:** mlx‑lm modül yolları HF checkpoint ile aynı olmalı
   (Llama 2/3, Qwen2.5/Qwen3, Gemma 2/3 test edildi). Phi gibi fused‑qkv
   modelleri özel işlem gerektirir; henüz yok.
5. **fp16:** fold sayısal güvenliği bf16 için; fp16 checkpoint'lerde referans
   fold'u kapatıyor. Gerekirse otomatik bf16/upcast yapılmalı.
6. **Test kapsamı:** `pytest` bağımlılığı yok; testler düz script. CI yok.
7. **Gerçek model kapsamı:** HF'de bilinen tek gerçek LittleBit safetensors
   checkpoint'i bu 8B; `littlebit-qwen3-4b-*` repoları normal MLX‑4bit/GGUF,
   LittleBit formatı değil.
8. **Paketleme:** PyPI/pip sürümü, lisans/atıf düzeni ve sürüm numarası
   netleştirilmedi. LittleBit upstream CC BY‑NC 4.0.
9. **Chat/tokenizer:** chat template doğru render ediliyor; bozuk chat çıktısı
   model kalitesinden. README'de örnek/uyarı genişletilebilir.
10. **Bellek seçimi otomatik değil:** `fold` varsayılan True; paketli mod opt‑in.

## Yapılacaklar (öncelik sırası)

1. **Füzyonlu Metal kernel:** stage1+stage2 tek kernel, threadgroup memory'de
   `h`/`h_R`; batch üzerinde tile → prefill hızı.
2. **Benchmark CLI:** tok/s, prefill/decode ayrımı, bellek, iki mod karşılaştırması;
   `MLX_LITTLEBIT_PACKED` ile otomatik rapor.
3. **PPL/benchmark komutu:** paket içinden `python -m mlx_littlebit.perplexity`
   (mlx‑lm perplexity'e benzer), model kalitesini hızlı ölçmek için.
4. **Fused‑qkv / Phi desteği** ve daha fazla mimari için adlandırma eşlemesi.
5. **fp16 güvenli yolu** (referanstaki power‑of‑two ölçekleme) veya otomatik bf16.
6. **Otomatik patch kolaylığı** (env/sitecustomize) ve `nn.LittleBitLinear`
   dokümantasyonu.
7. **pytest + CI**, küçük sentetik checkpoint fixture'ı; gerçek model testi
   `SKIP` (ağırlık yoksa).
8. **Paketleme/sürümleme**, `__version__` senkronu, lisans/atıf notları.
9. **Dense dönüşümde lm_head/embed bellek optimizasyonu** ve `--tie-embeddings`
   seçeneği (8B'de 2.48 GB kazanç potansiyeli).
10. **Packed prefill için unpack cache** (isteğe bağlı, bellek/hız dengesi).

## Yeniden üretim notları

- Model indirme:
  ```bash
  python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('LittleBitLLM/littlebit-qwen3-8b-0.55bpw', \
  local_dir='models/qwen3-8b-littlebit')"
  ```
- Gerçek checkpoint formatı için doğrulanan isimler:
  `<path>.U_packed`, `<path>.V_packed`, `<path>.U_shape`, `<path>.V_shape`,
  `<path>.u1/u2/v1/v2`, `<path>._split_dim_final`, `<path>._eff_bit_actual`,
  residual için `U_R_*`, `V_R_*`, `u1_R/u2_R/v1_R/v2_R`.
- `_split_dim_final` skaler I64 olabilir; loader bunu destekliyor.
- Push/remote: yerel `main` → `fork/byOm1f`. Token'ı URL'ye kalıcı yazmadık;
  `GITHUB_TOKEN` env üzerinden kullanılıyor.
