# PROGRESS — mlx-littlebit

Son güncelleme: 2026-12-05

## Nerede çalışıyoruz

- Yerel dizin: proje kökü
- Geliştirme dalı: `main`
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
| `mlx_littlebit/kernels.py` | Decode için SIMD-group GEMV (`binary_matmul`, `M <= 8`, çıktı satırı başına tam paralel), prefill için 64×64 `simdgroup_matrix` tiled GEMM (`binary_matmul_tiled`, ölçekler + branch toplamı kernel içinde). Tasarım `littlebit_mlx` portundan uyarlanmıştır (CC BY-NC 4.0 atıfı dosyada). |
| `mlx_littlebit/layer.py` | `LittleBitLinear`, `fold_factors` / `fold_littlebit` (`safe_fp16` dahil), `LittleBitPackedLinear` (G=1/2 dallı stacked `uint32` paketli depolama), `FusedLittleBitPackedLinear` |
| `mlx_littlebit/loading.py` | LittleBit checkpoint tespiti; varsayılan `fold=False` packed / `fold=True` dense mod; `qkv_proj`/`gate_up_proj` <-> ayrı projeksiyon eşlemesi; `load_model()` (LittleBit tespitinde otomatik) |
| `mlx_littlebit/patch.py` | `mlx.nn.LittleBitLinear` / `LittleBitPackedLinear`, `mlx_lm.utils.load_model` yaması, `MLX_LITTLEBIT_AUTO_PATCH=1` & `.pth` yardımcısı |
| `mlx_littlebit/convert.py` | LittleBit → dense MLX safetensors (`--tie-embeddings` ve bellek optimizasyonlu), CLI |
| `mlx_littlebit/benchmark.py` | Folded vs packed benchmark CLI (load, RAM, prefill/decode tok/s) |
| `mlx_littlebit/perplexity.py` | Kayan pencereli perplexity değerlendirme CLI |
| `mlx_littlebit/training.py` | Eğitilebilir `LittleBitTrainableLinear` (STE'li QAT), SVD init, `quantize_model`, `prepare_qat`/`set_qat`, `dequantize_model`, LoRA (`to_lora` / `apply_lora`), HF LittleBit formatında `save_model`/`save` |
| `mlx_littlebit/quantize.py` | Dense MLX modelini LittleBit'e çeviren CLI (`python -m mlx_littlebit.quantize`) |
| `tests/run_tests.py`, `tests/test_mlx_littlebit.py`, `tests/test_training.py` | NumPy referanslı testler + eğitim/QAT/LoRA testleri (44 pytest) |
| `scripts/run_real_model.py`, `scripts/probe_real_model.py` | Gerçek checkpoint çalıştırma, bellek/hız ölçümü ve PPL/prompt testi |
| `README.md`, `pyproject.toml`, `LICENSE`, `.github/workflows/ci.yml` | Dokümantasyon, `0.2.0` paketleme/CLI girişleri, MIT + CC BY-NC 4.0 atıfı, GitHub Actions CI |

Mod seçimi (v0.5'ten itibaren):
- Varsayılan: **packed** (`fold=False`, 2.98 GB); Metal kerneller.
- Folded: `load_model(..., fold=True)` veya `MLX_LITTLEBIT_PACKED=0`
  (dense bf16 `W_in`/`W_out`, 9.91 GB).
- Birincil kullanım: LittleBit destekli `mlx_lm` (drop-in paketler veya gömülü
  kaynak ağacı) ile doğrudan `mlx_lm.load(...)` / `mlx_lm.generate(...)`.
  Stok mlx-lm üzerinde `mlx_littlebit.load_model(...)`; `patch()` yalnızca
  geriye dönük uyumluluk için duruyor.

## Doğrulama sonuçları

- `python tests/run_tests.py` → **hepsi geçiyor**.
  - Sentetik uçtan uca folded: dense modelle **max fark 0.00e+00**.
  - Sentetik uçtan uca packed: dense modelle **max fark 0.00e+00**.
- Gerçek model: [`LittleBitLLM/littlebit-qwen3-8b-0.55bpw`](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw)
  (Qwen3‑8B, LittleBit‑2, 0.55 bpw, residual, 252 quantized linear):

| | Folded (dense bf16) | Packed (Metal, varsayılan) | Packed + 8-bit head | Packed + 4-bit head |
|---|---:|---:|---:|---:|
| RAM | 9.91 GB | 2.98 GB | **1.81 GB** | **1.19 GB** |
| Yükleme | 5.1 s | 1.9 s | **0.6 s** | **0.6 s** |
| Decode | ~9–10 tok/s | ~36.5 tok/s | **~47.5 tok/s** | **~55 tok/s** |
| Prefill (~1.1k token) | 416 tok/s | 380 tok/s | ~383 tok/s | ~383 tok/s |
| PPL (README, 2847 token) | 156.32 | 156.41 | 156.39 | 159.96 (+2.3%) |
| PPL (138 token passage) | 13.510 | 13.549 | 13.48 | 14.06 |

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

# gerçek model (packed Metal, varsayılan)
python scripts/run_real_model.py models/qwen3-8b-littlebit 16

# gerçek model (folded dense bf16)
MLX_LITTLEBIT_PACKED=0 python scripts/run_real_model.py models/qwen3-8b-littlebit 16

# PPL + prompt probe
python scripts/probe_real_model.py models/qwen3-8b-littlebit

# dense'e çevir
python -m mlx_littlebit.convert --src models/qwen3-8b-littlebit --dst models/dense
```

```python
from mlx_lm import load, generate   # LittleBit destekli mlx-lm (drop-in/gömülü)
model, tok = load("models/qwen3-8b-littlebit")
print(generate(model, tok, prompt="The capital of France is", max_tokens=32))
# Stok mlx-lm ile: import mlx_littlebit; mlx_littlebit.patch()  (legacy)
```

## Kalan notlar / sınırlar

1. **Core MLX modu değil:** `libmlx`'e C++ quantization modu eklenmedi; Python
   katmanı + `mx.fast.metal_kernel` kullanılıyor.
2. **Gerçek model kapsamı:** HF'de bilinen tek gerçek LittleBit safetensors
   checkpoint'i bu 8B; `littlebit-qwen3-4b-*` repoları normal MLX‑4bit/GGUF,
   LittleBit formatı değil.
3. **Bellek seçimi:** v0.5'ten itibaren varsayılan **packed** (`fold=False`,
   2.98 GB). Folded dense mod (`fold=True` / `MLX_LITTLEBIT_PACKED=0`,
   9.91 GB) opt-in.
4. **Doğrulama durumu:** `python tests/run_tests.py` tüm testleri geçiyor
   (decode + tiled kernel, residual, folded/packed uçtan uca, fused QKV,
   convert). Gerçek 8B modelde benchmark ve perplexity çalıştırıldı; sonuçlar
   yukarıdaki tabloda. Yerelde `pytest` kurulu değil — CI `macos-14` üzerinde
   pytest ile çalışıyor.

## Yapılanlar (eklenen geliştirmeler)

Tüm öncelikli yapılacaklar uygulandı:

1. **Packed kernel yeniden tasarımı (`mlx_littlebit/kernels.py`):** Eski tek-threadgroup'lu `littlebit_fused` kernel'i decode'da GPU'nun tek çekirdeğine sıkışıyordu (ölçülen 1.1 tok/s). Yerine (a) decode için çıktı satırı başına SIMD-group GEMV ve (b) prefill için 64×64 `simdgroup_matrix` tiled GEMM geldi. 8B'de decode 1.1 → **~30–33 tok/s**, prefill 9.9 → **380 tok/s** (~1.1k token).
2. **Benchmark CLI (`mlx_littlebit/benchmark.py`):** `python -m mlx_littlebit.benchmark <model_dir> --mode both` ile load süresi, aktif/peak RAM, prefill ve decode tok/s karşılaştırması.
3. **Perplexity CLI (`mlx_littlebit/perplexity.py`):** `python -m mlx_littlebit.perplexity <model_dir>` ile kayan pencereli PPL ölçümü.
4. **Fused-QKV / Phi eşlemesi (`mlx_littlebit/loading.py`):** `qkv_proj` / `gate_up_proj` <-> ayrı `q/k/v_proj` / `gate/up_proj` çift yönlü dönüşümü (`FusedLittleBitPackedLinear` + block-diagonal folded birleştirme).
5. **fp16 güvenli yolu (`mlx_littlebit/layer.py`):** `_balance_fp16_scales` ile 2'nin kuvveti ölçek dengeleme ve taşma riskinde otomatik `bfloat16` fallback (`safe_fp16=True`).
6. **Otomatik patch (`mlx_littlebit/patch.py`, `__init__.py`):** `MLX_LITTLEBIT_AUTO_PATCH=1` env desteği, `install_auto_patch()` / `uninstall_auto_patch()` `.pth` yardımcısı, `nn.LittleBitPackedLinear` ve `README.md` dokümantasyonu.
7. **pytest + CI (`tests/test_mlx_littlebit.py`, `.github/workflows/ci.yml`):** Sentetik fixture ve gerçek model `skipif` testi ile `pytest` paketi ve GitHub Actions macOS-14 CI.
8. **Paketleme/sürümleme (`pyproject.toml`, `__init__.py`, `LICENSE`):** `0.2.0` sürüm senkronu, CLI script giriş noktaları (`mlx-littlebit-convert`, `mlx-littlebit-bench`, `mlx-littlebit-ppl`), MIT lisans + Samsung Labs CC BY-NC 4.0 atıfı.
9. **Dense dönüşüm bellek optimizasyonu (`mlx_littlebit/convert.py`):** `--tie-embeddings` ile `lm_head.weight` düşürme ve katman katman `gc.collect()`.
10. **Prefill unpack cache kaldırıldı:** Tiled GEMM prefill'i folded'a yaklaştırdığı için `cache_unpacked` / `MLX_LITTLEBIT_UNPACK_CACHE` / `clear_cache()` gereksiz kaldı ve 10 GB'a çıkan bellek tepesini önlüyor.
11. **Decode GEMV'de ölçek/bias/branch füzyonu (`mlx_littlebit/kernels.py`):** `v1·u2` çıkış ölçeği stage 1 epiloğunda, `u1` + main/residual toplamı + bias stage 2'de hesaplanıyor; katman başına ~6 launch 3'e indi. Input ölçeği `x·v2` bilerek dışarıda bırakıldı: stage 1'e gömmek her latent satır için çarpımı tekrarladığından 8B'de ~%30 daha yavaştı (42 → 55 tok/s farkı).
12. **Varsayılan mod packed (v0.5):** `_default_fold` artık `fold=False` döndürüyor; 8B varsayılan çalıştırma 9.91 GB yerine **2.98 GB** yüklüyor ve ~36.5 tok/s decode veriyor. Folded dense mod `fold=True` veya `MLX_LITTLEBIT_PACKED=0` ile opt-in. `benchmark --mode auto` da yeni varsayılana uyuyor.
13. **Opsiyonel head quantization (`loading.py`):** LittleBit embedding/lm_head'i 16-bit bırakıyor; 8B'de 2.5 GB'ı bunlar oluşturuyor. `head_bits=8` (≈kayıpsız, +~30% decode) veya `head_bits=4` (+~50% decode, PPL +2.3%) ile `nn.Embedding`/`lm_head` mlx-lm group quantization'a çevriliyor. `MLX_LITTLEBIT_HEAD_BITS` env ve `--head-bits` CLI.

## MLX / mlx-lm kaynak entegrasyonu (2026-12-04)

- `integration/patches/` — `mlx v0.32.4` ve `mlx-lm v0.32.0` için patch'ler;
  `integration/apply.sh` ile klonlayıp uygulanır.
- **MLX:** `mlx.nn.LittleBitLinear` / `LittleBitPackedLinear` /
  `FusedLittleBitPackedLinear` kaynak ağacından export edilir. Python
  seviyesinde (`mx.fast.metal_kernel`), C++ yeniden derlemesi gerekmez;
  `PYTHONPATH=<mlx-src>/python` ile kurulu `mlx.core` ile birlikte çalışır.
- **mlx-lm:** `mlx_lm.utils.load_model` LittleBit checkpoint'lerini tespit
  edip `mlx_lm/littlebit/` yükleyicisine devreder. `mlx_lm.generate --model
  <checkpoint>` monkeypatch/.pth/env olmadan çalışır. Gömülü testler:
  31 passed, 1 skipped (gerçek model yoksa).
- Seçenek önceliği: argüman > env > `littlebit_config.json`/`config.json` >
  varsayılan (`fold=false/packed`, `head_bits` kapalı).
- **Drop-in paketler:** `packages/` altında iki dağıtım üretilir:
  `mlx-littlebit` (`mlx` importunu sağlar; Python katmanları + mevcut
  `core.so`, `mlx-metal`'a bağımlı) ve `mlx-littlebit-lm` (`mlx_lm` importu +
  tüm CLI'lar). `packages/build_wheels.sh` ile wheel üretilir. Temiz bir
  venv'de test edildi: `import mlx`, `import mlx_lm`,
  `nn.LittleBitPackedLinear` ve `mlx_lm.generate` çalışıyor.
  Not: dağıtım adları import adlarından farklı olduğu için başka paketlerin
  `mlx`/`mlx-lm` gereksinimleri pip tarafından karşılanmış sayılmaz; gerekirse
  `--no-deps` veya pyproject'te adları `mlx`/`mlx-lm` yapıp yeniden derleyin.
- **Yapılmayan:** Gerçek C++ `littlebit` quantizasyon modu (mode enum, yeni
  primitif, ops/bindings, Metal+CPU backend, metallib derleme) ~2–6 haftalık
  yüksek riskli iş; bu yüzden Python seviyesinde bırakıldı.

## Denenip reddedilen optimizasyonlar (2026-12-04)

Aşağıdakiler implement edilip gerçek 8B checkpoint'te ölçüldü; kazanç
sağlamadıkları için koda alınmadı:

1. **q/k/v ve gate/up projeksiyon füzyonu.** Ortak `x` alan projeksiyonlar
   için `MultiProjectionPackedLinear` + projeksiyon başına satır/segment
   indeksli GEMV'ler yazıldı; katman başına LittleBit launch sayısı 21 → 12'ye
   indi. Sonuç: decode **54.0 vs 55.3 tok/s**, prefill 206 vs 222 tok/s, load
   1.9 vs 0.6 s. Neden: decode darboğazı kernel launch sayısı değil; mevcut
   projeksiyon kernel'leri GPU'yu zaten dolduruyor. (Stage 2'de 4-kelimeli
   unroll olmadan 34 tok/s'ye düşüyordu; unroll sonrası ancak eşitlendi.)
2. **Warp başına çoklu çıktı satırı (R-row GEMV).** R = 1/2/4/8 denendi;
   bellek gecikmesini gizleme açısından fark yok (R=1 en iyi).
3. **Input ölçeğini stage 1'e gömmek.** Tek launch kazandırıyor ama her latent
   satır için çarpımı tekrarlıyor: 42 vs 55 tok/s. Dışarıda bırakıldı.

Head-bit trade-off'u (aynı README korpusu, 3222 token; packed taban 126.19):

| head_bits | Decode tok/s | RAM | PPL | PPL farkı |
|---:|---:|---:|---:|---:|
| yok (16-bit) | 36.5 | 2.98 GB | 126.19 | — |
| 8 | 47.5 | 1.81 GB | 126.29 | +0.08% |
| 4 | 54.9 | 1.19 GB | 129.20 | +2.4% |
| 3 | 56.9 | 1.03 GB | 137.12 | +8.7% |
| 2 | 60.5 | 0.88 GB | 210.78 | +67% |

Öneri: kalite öncelikli `head_bits=8`, hız öncelikli `head_bits=4`;
2–3 bit kaliteyi belirgin bozuyor.

## Eğitim / QAT / LoRA (2026-12-05)

Inference katmanları statik (paketli bitler Metal kernellerle çalışır), bu
yüzden eğitim için ayrı bir katman eklendi:

- **`LittleBitTrainableLinear`**: `U`, `V` (latent, SVD'den init) ve
  `u1,u2,v1,v2` skalerleri normal `mlx.core` parametreleri. QAT modunda
  forward'da `binarize_ste` kullanılır: ileri `sign`, geri kimlik (STE).
  QAT kapalıyken düz low-rank `x @ Vᵀ @ Uᵀ` çalışır (SVD ısınması).
- **Init**: `randomized_svd` (GPU matmul + CPU'da küçük QR/SVD) ile
  `split_dim` rank'li ayrışım; ölçekler `fit_scales` ALS ile uydurulur.
  `split_dim_for_bitrate` eff-bit → latent genişliği (32'nin katına yuvarlar).
- **`quantize_model`**: `nn.Linear` yapraklarını katman katman dönüştürür;
  `lm_head`/embedding/norm dense kalır (referansla aynı). mlx-lm'in
  `quantize_model(model, config, group_size, bits, ...)` çağrısı verilirse
  orijinal mlx-lm uygulamasına delege edilir; aksi halde LittleBit dönüşümü
  yapılıp `(model, config)` döner (çıktı sözleşmesi aynı). Açık seçim için
  mlx-lm'in mevcut parametresi kullanılıyor: `mode="littlebit"` (veya
  `"little-bit"`/`"little_bit"`/`"lb"`); `mode="affine"` vb. stok yolu korur.
  `eff_bit`/`split_dim`/`residual` config dict'inden de okunur, ör.
  `quantize_model(model, {"eff_bit": 0.55, "residual": True}, None, None,
  mode="littlebit")`.
- **`prepare_qat`**: `model.freeze()` + sadece faktor/ölçek (ve istenirse bias)
  `unfreeze`; böylece `nn.value_and_grad` ve herhangi bir `mlx.optimizers`
  optimizer doğrudan çalışır. Ayrı bir `qat()` fonksiyonu bilinçli olarak yok.
- **LoRA**: katmanlarda `to_lora` var; mlx-lm'in
  `linear_to_lora_layers`'ı `hasattr(layer, "to_lora")` ile bulup sarıyor.
  `lora_a`/`lora_b` isim-şekilleri standart, `fuse()` destekli.
  `apply_lora` / `remove_lora_layers` bağımsız kullanım için eklendi.
- **Kaydetme**: `save_model`/`save` (mlx-lm ile aynı isim ve sıra) modelde
  LittleBit katmanı görürse referans HF formatını yazar
  (`U_packed/V_packed`, `U_shape/V_shape`, `u1/u2/v1/v2`, `_R` çifti,
  `littlebit_config.json`, `model.safetensors.index.json`); başka modeller
  orijinal mlx-lm koduna gider.
- **API ilkesi**: paralel `*_littlebit_*` fonksiyonları yok. `load`,
  `load_model`, `save`, `save_model`, `quantize_model`, `dequantize_model`
  checkpoint/model içeriğine bakıp yönlendiriyor; drop-in/gömülü mlx-lm'de
  aynısı `mlx_lm.utils.*` için de geçerli. Stok mlx-lm için geriye dönük
  `patch()` aynı yönlendirmeyi kurar.
- **Mevcut checkpoint'i eğitme**: `dequantize_model(model)` paketli bitleri
  eğitilebilir latentlere çevirir; ardından `prepare_qat`.
- **`python -m mlx_littlebit.quantize`** dense → LittleBit CLI (mlx-lm
  `load` + `quantize_model` + `save_model`).

Doğrulama: `pytest` 67 passed; sentetik llama üzerinde quantize → save →
`load_model` logit farkı `~8e-3` (ölçek 1.86); stock mlx-lm LoRA
dönüşümü yalnızca `lora_a/lora_b` bırakıyor; packed → trainable roundtrip
`<1e-4`. Not: `residual=True` bit oranını yaklaşık ikiye katlar; `eff_bit`
tek faktor çifti için yorumlanır.

**QAT bellek maliyeti (önemli):** eğitilebilir latentler her *bit* için bir
float parametre tutar; yani paketli faktor boyutunun fp32'de ~32×, bf16'da
~16×. 8B 0.55bpw checkpoint'te ~0.65 GB paketli faktor → bf16'da ~10 GB latent
(+ aktivasyon/optimizer), 16 GB makinede 8B QAT pratik değil. 16 GB için
≤1–2B modellerde QAT, büyük modellerde paketli taban üzerine LoRA uygundur.

### Uçtan uca örnek script (2026-12-05)

`scripts/qat_wikitext.py`: HF'den model indirir (varsayılan
`mlx-community/Qwen3-0.6B-bf16`), `quantize_model(mode="littlebit")` ile
LittleBit'e çevirir, WikiText-2 (`Salesforce/wikitext`,
`wikitext-2-raw-v1`) ile QAT yapar ve standart `save` ile checkpoint yazar.
`--quantize-only`, `--steps`, `--seq-len`, `--batch-size`, `--grad-accum`,
`--eff-bit`, `--split-dim`, `--no-residual`, `--dtype`, `--baseline`,
`--max-train-tokens` bayrakları var.

Ölçümler (16 GB M-series):

- 0.6B, 196 katman quantize: **~13.5 s**.
- SVD+sign init 0.55 bpw'de bilinçli olarak kaba: packed model loss ~17.9
  (dense ~0.48 aynı metinde). QAT hızlı toparlıyor: 30 adım, seq 128 →
  loss **2.53** (~1.1 s/adım).
- **Düzeltilen performans hatası:** ölçek vektörleri float32 olduğu için
  forward'daki çarpım tüm matmul'ü fp32'ye yükseltiyordu; adım ~45 s
  sürüyordu. Ölçekler latent dtype'a cast edilince adım ~0.5–1.1 s'ye indi
  (`training.py` `_branch`).
- İlk forward Metal shader derlemesi nedeniyle ~13 s; sonrası hızlı.

Bu katman ayrıca kaynak ağaçlarına da gömüldü: `mlx.nn` altında
`LittleBitTrainableLinear`, `quantize_model`, `prepare_qat`, `apply_lora` ve
diğer eğitim yardımcıları; `mlx_lm.littlebit` aynı API. Gömülü mlx-lm'de
`mlx_lm.utils.save_model/load_model/dequantize_model` ve `quantize_model`
checkpoint/model içeriğine bakıp yönlendiriyor. Gömülü testler: 66 passed,
1 skipped. `integration/patches/*.patch` yeniden üretildi ve
`packages/dist` wheel'leri (`post2`) bu sürümle yeniden derlendi.

## Dış inceleme bulguları (2026-12-05)

Bir ajan incelemesinin iddiaları kodla karşılaştırıldı:

**Doğru çıkan ve düzeltilenler**
1. `LoRALittleBitLinear.fuse()` folded `LittleBitLinear` üzerinde
   `AttributeError` veriyordu (`dtype` yok). dtype artık `getattr` ile
   türetiliyor; regresyon testi eklendi.
2. `M == 0` boş batch'te decode kernelleri `float acc[0]` üretiyordu.
   `LittleBitPackedLinear.__call__` ve `binary_matmul` boş girdide erken
   dönüyor; test eklendi.
3. `pack_binary` ±1 dışındaki değerlerde sessizce taşabiliyordu. Artık
   `x < 0 -> 1` (binarize ile aynı) ve uint32 aritmetiği kullanılıyor; bit
   deseni referans int32 ile aynı, GPU integer yolu daha hızlı.
4. `quantize_model` tüm katmanların SVD grafiğini biriktiriyordu. Katman
   dönüştürülüp hemen `update_modules` + `mx.eval` ile yerleştiriliyor; dense
   ağırlık ve graph serbest kalıyor.
5. Katman dtype'ı `v1` ölçeğinden alınıyordu; fp32 ölçekli checkpoint tüm
   modeli fp32 çalıştırıyordu. Artık dtype yoğun ağırlıklardan
   (embed/head/norm) seçiliyor; fp16 checkpoint'ler LittleBit katmanlarında
   bf16'ya eşleniyor (packed yolda ölçek dengelemesi yok).
6. QAT forward'ı `W_in`/`W_out` dense matrislerini kuruyordu; artık
   `u1 * (((x*v2) @ Vᵀ) * (v1*u2) @ Uᵀ)` (STE ile) hesaplanıyor, bellek ve
   ara tampon azalıyor.
7. Paketli checkpoint yazarken `U_packed/V_packed` açılıp yeniden
   paketleniyordu; artık doğrudan `.view(mx.int32)` ile kopyalanıyor.

**Doğru ama uygulanmayan (düşük getiri / mimari iş)**
- `convert_to_dense` çıktı sharding'i: zirve bellek zaten `_load_weights`'in
  tüm checkpoint'i yüklemesiyle belirleniyor; yalnız çıktıyı parçalamak
  düşürmez. Gerçek çözüm checkpoint'i shard shard işlemek (gelecek iş).
- Decode çıktısını bf16 üretmek: M≤8'de çıktı/ara tensörler çok küçük; ölçülen
  launch sayısı darboğaz değildi.
- uint4 vektörel yükleme: mevcut döngü zaten ardışık 4 uint okuyor; derleyici
  bunları birleştirebiliyor, kernel değişikliği ve ölçüm gerekir.
- `mx.array([M])` önbelleği: prefill başına ~1000 küçük allokasyon GEMM'in
  yanında ihmal edilebilir.
- Prefill bias füzyonu: katman başına 1 launch; launch sayısı darboğaz değil.
- `prepare_littlebit_model` anahtar silme O(n²)'si: yüzlerce katmanda bile
  ihmal edilebilir.

## İkinci dış inceleme (2026-12-05)

**Doğru çıkan ve düzeltilenler**
1. `fold=True` + fp16 checkpoint: dtype bf16 seçildiği için `LittleBitLinear`
   içinde `float16 @ bfloat16` float32'ye terfi ediyordu. Katman artık girdiyi
   faktor dtype'ına cast edip çıktıyı geri çeviriyor; test eklendi.
2. `quantize_model` yalnızca `nn.Linear` arıyordu; `nn.QuantizedLinear`
   (ör. 4-bit yüklenmiş model) dönüştürülmüyordu. Artık ikisi de kabul
   ediliyor (`_linear_weight` zaten dequantize ediyordu).
3. `head_bits` ile yüklenmiş model geri kaydedilince `config.json`'da
   quantization bilgisi yoktu ve `strict=True` ile tekrar yüklenemiyordu.
   Kaydetme artık `config["quantization"]` yazıyor; loader da
   `load_weights`'ten önce aynı `nn.quantize` predicate'ini uyguluyor.
   Uçtan uca test: load(head_bits=8) → save → load.
4. `_load_weights` yalnızca `model*.safetensors` arıyordu, tespit ise tüm
   `*.safetensors` dosyalarına bakıyordu. İkisi de tüm shard'ları okuyor.
5. `perplexity.py` tüm logits dizisini float32'ye çeviriyordu; artık
   `[:-1]` diliminden sonra cast ediliyor.
6. `quantize.py` `littlebit_config.json`'ı iki kez yazıyordu; `save_model`
   artık `extra_littlebit_config` alıyor ve tek yazım yapılıyor.

**Değerlendirilip uygulanmayan**
- LoRA `lora_a`/`lora_b` parametrelerini taban dtype'ında başlatmak: mlx-lm
  kendi `LoRALinear`'ında da float32 adaptör kullanıyor (küçük ranklı
  güncellemelerde kararlılık için); upstream davranışı korundu.

## Üçüncü dış inceleme (2026-12-05)

**Doğru çıkan ve düzeltilenler**
1. `apply_lora(num_layers=...)` yalnızca `model.layers`'a bakıyordu; blokları
   `model.model.layers` gibi tutan sarmalayıcılarda num_layers yok sayılıyordu.
   Artık `...layers.<i>` yolları keşfedilip en sondaki N blok seçiliyor;
   regresyon testi eklendi.
2. `scripts/qat_wikitext.py` grad-accum döngüsünde `loss.item()` her
   mikro-batch'te GPU senkronize ediyordu. Kayıp artık dizi olarak biriktirilip
   yalnızca log/eval anında `float(...)` yapılıyor.
3. `--max-train-tokens < seq_len+2` batch üretiminde hata veriyordu; artık
   net bir `parser.error` mesajıyla erken doğrulama var (eval penceresi
   oluşmazsa da hata).
4. Kaynak ağaçları/yamalar/wheel'ler bu turdaki düzeltmelerle senkronlandı ve
   yeniden üretildi.
5. `_block_paths(num_layers=0)`: `blocks[-0:]` tüm blokları seçiyordu; açık
   `0` artık hiçbir blok seçmiyor (`return []`), test eklendi.

**Değerlendirilip uygulanmayan**
- QAT adımını `mx.compile` ile sarmalamak: mlx-lm'in kendi eğitim döngüsü de
  compile kullanmıyor; adım başına değişen learning-rate ve optimizer
  state'iyle doğru bir compile kurulumu ek karmaşıklık getirir. Gelecekte
  sabit LR'li bir varyant denenebilir.
- QKV / gate-up füzyonu: daha önce gerçek 8B checkpoint'te implement edilip
  ölçüldü (PROGRESS "Denenip reddedilen optimizasyonlar"); 54.0 vs 55.3
  tok/s ile kazanç sağlamadı, launch sayısı darboğaz değil.

## Dördüncü dış inceleme (2026-12-05)

**Doğru çıkan ve düzeltilenler**
1. `load_littlebit_model(head_bits=...)` checkpoint'te `config["quantization"]`
   varken bu ayarı yok sayıyordu (önceden kuantize edilmiş head tensor'ları
   strict=True ile çakılıyordu). Artık checkpoint'in kendi mizanpajı öncelikli;
   head_bits yalnızca checkpoint kuantize değilse uygulanıyor.
2. `api.save` → mlx-lm `save` içindeki `save_config` caller config'ini yazıp
   `save_model`'in eklediği quantization bilgisini eziyordu. `api.save` artık
   config'i quantization ile zenginleştirip veriyor.
3. `quantize_model(model)` argümansız çağrıda `mode="affine"` olmasına rağmen
   sessizce LittleBit yapıyordu. Artık açık seçim istiyor
   (`mode="littlebit"` veya `eff_bit`/`split_dim`/`residual`; stok kuantizasyon
   için config/bits). `quant_predicate` LittleBit yolunda reddediliyor.
   Not: `training.quantize_model` iç implementasyon olarak `infos` döndürüyor;
   public `mlx_littlebit.quantize_model` her zaman `(model, config)` döner.
4. Folded fused katmanlarda alt projeksiyonların yalnızca bir kısmında bias
   varsa `all(...)` yüzünden bias'lar siliniyordu. Artık modülün bias'ı esas
   alınıyor, eksik alt bias'lar sıfırla doldurulup birleştiriliyor.
5. `LoRALittleBitLinear.fuse` folded `LittleBitLinear`'da float32'ye
   düşebiliyordu; dtype artık `W_in` dtype'ından türetiliyor. `dequantize`
   argümanının LittleBit'te anlamsız olduğu (LoRA deltası yoğun) belgelendi.
6. `littlebit_config.json` yalnızca tek faktor çiftinin `eff_bit`'ini yazıyordu;
   `eff_bit_total` (residual çifti dahil) eklendi.
7. `binary_matmul_tiled` artık `bk`'nin 32'nin katı olduğunu doğruluyor.
   VEC yolundaki `device uint4*` cast'i sorun değil: MLX girişleri device
   buffer'ı olarak geçiriyor.
8. `load_model` HF repo ID'sini kabul ediyor (`_download` ile önbelleğe alıp
   tespit ediyor); önceden yalnızca yerel dizin çalışıyordu.
9. Lisans metadatası `MIT AND CC-BY-NC-4.0` yapıldı (MLX/mlx-lm entegrasyonu
   MIT, LittleBit kernel/türevleri CC BY-NC 4.0); README ve paketler tutarlı.
10. `mlx-littlebit` wheel'i artık binary dağıtım olarak işaretli
    (`setup.py` + `BinaryDistribution`), böylece `py3-none-any` yerine
    `cp314-cp314-macosx_..._arm64` gibi doğru ABI/platform etiketi alıyor.
11. Depo hijyeni: kullanılmayan `_ONE` / `_trainable_keys` kaldırıldı,
    `.DS_Store` / `__pycache__` artıkları temizlendi (zaten `.gitignore`'da).

**Uygulanmayanlar**
- `convert_to_dense` sharding: zirve bellek `_load_weights`'in tüm checkpoint'i
  yüklemesiyle belirleniyor; gerçek çözüm shard shard işlemek (gelecek iş).
- `training.quantize_model`'in `infos` döndürmesi: internal fonksiyon; public
  API sözleşmesi `(model, config)`.

## Beşinci dış inceleme (2026-12-05)

**Doğru çıkan ve düzeltilenler**
1. `bk` kontrolü ters yöndeydi: `bk >= 32 ve 32'nin katı` diyordu, oysa
   kernel bir kelimeyi `32/BK` adımda işliyor (`boff + c`, `c < BK`) ve
   unroll/vector yükü `8`'in katını gerektiriyor. Doğru kısıt:
   `bk ∈ {8, 16, 32}` (`bk > 0 and 32 % bk == 0 and bk % 8 == 0`); 64/96
   artık reddediliyor.
2. `quant_predicate` kontrolü yalnızca "config/bits yok" bloğunun içindeydi;
   açık `mode="littlebit"` ile verilen predicate sessizce yok sayılıyordu.
   Kontrol `littlebit` belirlendikten hemen sonra dışarı alındı ve her iki
   yolda da reddediliyor.

Testler: repo 65 passed, gömülü mlx-lm 64 passed / 1 skipped; patch'ler ve
wheel'ler yeniden üretildi.

## Altıncı dış inceleme (2026-12-05)

**Düzeltilenler**
1. Ajan incelemesi: `scripts/probe_real_model.py` ve `run_real_model.py`
   `sys.path.insert(0, ".")` kullanıyordu; proje kökü dışından çalışınca
   `mlx_littlebit` bulunamıyordu. Artık `Path(__file__).resolve().parents[1]`
   kullanılıyor; varsayılan model yolu da repo köküne göre çözülüyor.
2. `convert_to_dense`, `head_bits` ile kuantize edilmiş checkpoint'lerde
   `scales/biases` tensor'larını bırakıp config'den `quantization` anahtarını
   siliyordu (çıktı yüklenemiyordu). Artık `config["quantization"]`'a göre
   `mx.dequantize` ile yoğun ağırlığa çeviriyor, scales/biases'ı siliyor.
   Uçtan uca test: head_bits=8 checkpoint → convert_to_dense → stok mlx-lm yükleme.
   (Büyük model sharding sınırı hâlâ geçerli; ayrı iş.)

## Streaming + shard'lı convert (2026-12-05)

`convert_to_dense` artık checkpoint'i tensor tensor okuyup (safetensors header
+ ham bayt; bf16 için uint16 view) katman katman katlıyor ve çıktıyı
`--max-shard-bytes` (varsayılan 2 GiB) sınırında shard'lara yazıyor. Zirve
bellek ≈ bir katmanın folded hali + shard buffer; tüm yoğun modeli RAM'de
tutmuyor. Çıktı boyutu yine yoğun model boyutu (8B ≈ 16 GB), yani 16 GB
makinede packed/folded tercih edilmeli. Grup-kuantize head de streaming
sırasında `mx.dequantize` ile açılıyor. Shard'lı çıktı, index dosyası ve
stok mlx-lm yüklemesi test edildi (küçük modelde `max_shard_bytes=1024` ile
çoklu shard).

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
