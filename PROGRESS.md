# PROGRESS — mlx-littlebit

Son güncelleme: 2026-12-04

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
| `mlx_littlebit/kernels.py` | Decode için SIMD-group GEMV (`binary_matmul`, `M <= 8`, çıktı satırı başına tam paralel), prefill için 64×64 `simdgroup_matrix` tiled GEMM (`binary_matmul_tiled`, ölçekler + branch toplamı kernel içinde). Tasarım `littlebit_mlx` portundan uyarlanmıştır (CC BY-NC 4.0 atıfı dosyada). |
| `mlx_littlebit/layer.py` | `LittleBitLinear`, `fold_factors` / `fold_littlebit` (`safe_fp16` dahil), `LittleBitPackedLinear` (G=1/2 dallı stacked `uint32` paketli depolama), `FusedLittleBitPackedLinear` |
| `mlx_littlebit/loading.py` | LittleBit checkpoint tespiti; varsayılan `fold=False` packed / `fold=True` dense mod; `qkv_proj`/`gate_up_proj` <-> ayrı projeksiyon eşlemesi; `load_littlebit_model()` |
| `mlx_littlebit/patch.py` | `mlx.nn.LittleBitLinear` / `LittleBitPackedLinear`, `mlx_lm.utils.load_model` yaması, `MLX_LITTLEBIT_AUTO_PATCH=1` & `.pth` yardımcısı |
| `mlx_littlebit/convert.py` | LittleBit → dense MLX safetensors (`--tie-embeddings` ve bellek optimizasyonlu), CLI |
| `mlx_littlebit/benchmark.py` | Folded vs packed benchmark CLI (load, RAM, prefill/decode tok/s) |
| `mlx_littlebit/perplexity.py` | Kayan pencereli perplexity değerlendirme CLI |
| `tests/run_tests.py`, `tests/test_mlx_littlebit.py` | NumPy referanslı testler + `pytest` paketi (sentetik fixture + gerçek model `skipif`) |
| `scripts/run_real_model.py`, `scripts/probe_real_model.py` | Gerçek checkpoint çalıştırma, bellek/hız ölçümü ve PPL/prompt testi |
| `README.md`, `pyproject.toml`, `LICENSE`, `.github/workflows/ci.yml` | Dokümantasyon, `0.2.0` paketleme/CLI girişleri, MIT + CC BY-NC 4.0 atıfı, GitHub Actions CI |

Mod seçimi (v0.5'ten itibaren):
- Varsayılan: **packed** (`fold=False`, 2.98 GB); Metal kerneller.
- Folded: `load_littlebit_model(..., fold=True)` veya `MLX_LITTLEBIT_PACKED=0`
  (dense bf16 `W_in`/`W_out`, 9.91 GB).
- Gelişmiş kullanım: `import mlx_littlebit; mlx_littlebit.patch()` sonrası
  normal `mlx_lm.load(...)` / `mlx_lm.generate(...)`.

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
import mlx_littlebit
mlx_littlebit.patch()
from mlx_lm import load, generate
model, tok = load("models/qwen3-8b-littlebit")
print(generate(model, tok, prompt="The capital of France is", max_tokens=32))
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
