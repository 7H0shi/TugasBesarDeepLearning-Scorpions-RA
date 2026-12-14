# Tugas Besar Deep Learning — Replikasi & Pengembangan Mambular (Dataset Abalone)

Implementasi kode **Mambular** (*pure PyTorch*) berdasarkan implementasi resmi [`basf/mamba-tabular` (v0.2.4)](https://github.com/basf/mamba-tabular) dan paper:

- **Judul Paper**: *Mambular: A Sequential Model for Tabular Deep Learning* (Anton Frederik Thielmann et al., 2024/2025)
- **Link Paper (arXiv / DOI)**: https://arxiv.org/abs/2408.06291 | https://doi.org/10.48550/arXiv.2408.06291
- **Dataset**: [UCI Abalone](https://archive.ics.uci.edu/dataset/1/abalone) (DOI: https://doi.org/10.24432/C55C7W) — 4.177 sampel, 7 fitur numerik + 1 fitur kategorikal (`Sex`), target regresi `Rings` (total 9 kolom).
- **Peta Paper ke Kode**: Lihat [`PAPER_TO_CODE.md`](PAPER_TO_CODE.md) untuk pemetaan lengkap diagram, persamaan, bentuk tensor, dan protokol ke baris kode.
- **Video Presentasi (YouTube)**: https://youtu.be/n94iDx_mGB8
- **Laporan IEEE (PDF)**: [`docs/Laporan_IEEE_Mambular_Abalone.pdf`](docs/Laporan_IEEE_Mambular_Abalone.pdf)
- **Snapshot Baseline Murni**: Disimpan permanen pada Git tag `v1.0-baseline`.

---

## Cara Cepat untuk Dosen (Menjalankan & Melihat Semua Hasil)

1. **Install dependensi**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Lihat ringkasan perbandingan hasil (Baseline + Eksperimen 1–4)**:
   ```bash
   python compare_results.py
   ```

3. **Jalankan seluruh eksperimen yang tersedia secara berurutan**:
   ```bash
   python -u run_all_experiments.py --exp all
   ```
   Atau jalankan eksperimen tertentu saja:
   ```bash
   python -u run_all_experiments.py --exp baseline
   python -u run_all_experiments.py --exp exp2
   ```
   Untuk uji coba cepat (*smoke test* 2 epoch tanpa menimpa folder `results/`):
   ```bash
   python -u run_all_experiments.py --exp all --quick
   ```

4. **Jalankan unit test**:
   ```bash
   python -m pytest tests -q
   ```

> **Estimasi waktu penuh**: Pada GPU NVIDIA RTX 3060 Laptop, 1 epoch membutuhkan **~3,2 detik** (~13 menit per eksperimen untuk 5-fold CV penuh).

---

## Struktur Repositori

```text
TugasBesarDeepLearning-Scorpions-RA/
├── data/
│   └── abalone.csv                     # Dataset UCI Abalone (4.177 baris, 9 kolom)
├── docs/
│   ├── Laporan_IEEE_Mambular_Abalone.pdf # Laporan Tugas Besar format IEEE (PDF)
│   ├── exp1_plr_embedding.md             # Dokumentasi desain & hasil Eksperimen 1 (PLR)
│   └── exp2_rgap_pooling.md            # Dokumentasi desain & catatan Eksperimen 2 (RGAP)
├── mambular/
│   ├── arch_utils/
│   │   ├── crossnet.py                 # CrossLayerV2 & CrossNet DCN-v2 (Eksperimen 4)
│   │   ├── embedding_layer.py          # Embedding numerik (Linear/PLE & PeriodicEmbedding/PLR) & kategorikal
│   │   ├── mamba_arch.py               # Mamba, ResidualBlock, MambaBlock, selective_scan_seq (+ Shared Bi-SSM Exp 3)
│   │   ├── mlp_utils.py                # Tabular head (single linear layer sesuai paper)
│   │   ├── normalization_layers.py     # RMSNorm, LayerNorm, BatchNorm, dll.
│   │   └── pooling_layers.py           # ResidualGatedAttentionPooling (Eksperimen 2)
│   ├── base_models/
│   │   ├── basemodel.py                # BaseModel (parameter counting, save/load)
│   │   └── mambular.py                 # Arsitektur utama Mambular (avg/max/sum/cls/rgap)
│   ├── configs/
│   │   └── mambular_config.py          # DefaultMambularConfig (sesuai Table 14 & Table 22)
│   └── preprocessing/
│       ├── ple_encoding.py             # Piecewise Linear Encoding (PLE) berbasis Decision Tree
│       ├── prepro_utils.py             # ContinuousOrdinalEncoder, CustomBinner, OneHotFromOrdinal
│       └── preprocessor.py             # MinMaxScaler(-1, +1) + PLE/Normalization + OrdinalEncoder
├── results/
│   ├── baseline_abalone.json           # Hasil verifikasi baseline 5-fold CV
│   ├── exp1_plr_abalone.json           # Hasil Eksperimen 1 (PLR) 5-fold CV
│   ├── exp2_rgap_abalone.json          # Hasil Eksperimen 2 (RGAP) 5-fold CV
│   ├── exp2_feature_importance.csv     # Tabel importance Eksperimen 2
│   ├── exp2_feature_importance.png     # Grafik feature importance Eksperimen 2
│   ├── exp3_bissm_abalone.json         # Hasil Eksperimen 3 (Shared Bi-SSM + K=J) 5-fold CV
│   └── exp4_crossnet_abalone.json      # Hasil Eksperimen 4 (Parallel CrossNet DCN-v2) 5-fold CV
├── src/
│   ├── data.py                         # 5-fold CV split, standardisasi target y, Preprocessor
│   ├── explain.py                      # Ekstraksi bobot attention, permutation importance & plot (Exp 2)
│   └── trainer.py                      # Training loop PyTorch (Adam, ReduceLROnPlateau, EarlyStopping)
├── tests/
│   ├── conftest.py                     # Konfigurasi path pytest
│   ├── test_bissm.py                   # 6 unit test Eksperimen 3 (Shared Bi-SSM + K=J)
│   ├── test_crossnet.py                # 5 unit test Eksperimen 4 (Parallel CrossNet DCN-v2)
│   ├── test_plr_embedding.py           # Unit test Eksperimen 1 (PLR) & kompatibilitas
│   └── test_rgap_pooling.py            # 15 unit test (RGAP + parity baseline)
├── PAPER_TO_CODE.md                    # Peta lengkap diagram & persamaan paper -> kode
├── compare_results.py                  # Tabel perbandingan otomatis Baseline & Exp 1–4 (+ paired t-test)
├── run_all_experiments.py              # Runner terpadu untuk menjalankan baseline & seluruh eksperimen
├── train_abalone.py                    # Entry point Baseline Mambular (5-fold CV)
├── train_abalone_plr.py                # Entry point Eksperimen 1: Learnable Periodic Embedding (PLR)
├── train_abalone_rgap.py               # Entry point Eksperimen 2: RGAP + Feature Importance
├── train_abalone_bissm.py              # Entry point Eksperimen 3: Weight-Shared Bi-SSM + K=J
├── train_abalone_crossnet.py           # Entry point Eksperimen 4: Parallel CrossNet (DCN-v2)
└── requirements.txt
```

---

## Konfigurasi Baseline Penuh (Sesuai Paper)

Mengikuti **Section 3 (Hal. 6)**, **Appendix B (Hal. 12)**, **Table 14 (Hal. 18)**, dan **Table 22 (Hal. 21)**:

- **Arsitektur**: `d_model = 64`, `n_layers = 4`, `expand_factor = 2`, `d_conv = 4`, `conv_bias = True`, `d_state = 128`, `dropout = 0.0`, `norm = RMSNorm`, `activation = SiLU`, `pooling_method = avg`, `bidirectional = False`, `use_learnable_interaction = False`, `head_layer_sizes = ()` (single output layer).
- **Preprocessing**: Hapus *missing values*, standardisasi target `Rings` (`StandardScaler` pada `y_train` per fold), scaling fitur numerik ke `(-1, +1)` sebelum `PLE(n_bins=64)`, *integer-encoding* fitur kategorikal (`Sex`), urutan sekuens `Num|Cat`.
- **Training**: `Adam`, `lr = 1e-4`, `weight_decay = 1e-6`, `batch_size = 128`, `max_epochs = 200`, `early_stopping patience = 15` (`val_loss`), `ReduceLROnPlateau` (`factor = 0.1`, `patience = 10`).

---

## Hasil Verifikasi Replikasi Baseline (5-Fold CV)

Hasil eksekusi penuh pada `results/baseline_abalone.json` (RTX 3060 Laptop GPU, `seed=42`):

| Fold | Split (Train / Val / Test) | Trainable Params | Best Epoch / Total | Val MSE | Test MSE | Waktu / Epoch |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 2672 / 669 / 836 | 331.073 | 26 / 41 | 0.3653 | 0.4780 | 3.14s |
| 2 | 2672 / 669 / 836 | 331.009 | 18 / 33 | 0.4286 | 0.4049 | 3.17s |
| 3 | 2673 / 669 / 835 | 331.073 | 25 / 40 | 0.5555 | 0.5272 | 3.21s |
| 4 | 2673 / 669 / 835 | 331.009 | 52 / 67 | 0.4153 | 0.5134 | 3.26s |
| 5 | 2673 / 669 / 835 | 331.073 | 48 / 63 | 0.4639 | 0.3659 | 3.25s |
| **Rata-rata** | **~2673 / 669 / 835** | **331.047** | — | — | **0.4579 ± 0.0625** | **3.21s** |
| **Target Paper** | **2673 / 668 / 835** *(Hal. 13)* | **~331k** *(Hal. 21)* | — | — | **0.452 ± 0.043** *(Hal. 12)* | — |

### Ringkasan Hasil Eksperimen 1 — PLR (`results/exp1_plr_abalone.json`)
- **5-Fold Test MSE**: **`0.4280 ± 0.0630`** ($\Delta$ MSE = **`-0.0299`** vs baseline lokal, paired t-test **`p = 0.0105`**), **332.641** parameter (+1.594), rata-rata `3.26s/epoch`.
- PLR mengungguli baseline pada **seluruh 5 fold** (`0.4340`, `0.3924`, `0.5115`, `0.4723`, `0.3301`) dan melampaui target Mambular di paper (`0.452`).

### Ringkasan Hasil Eksperimen 2 — RGAP (`results/exp2_rgap_abalone.json`)
- **5-Fold Test MSE**: **`0.4576 ± 0.0612`** ($\Delta$ MSE = `-0.0003` vs baseline lokal, paired t-test `p = 0.8274`), **335.431** parameter (+4.384), rata-rata `3.27s/epoch`.
- **Top Feature Importance** (korelasi Spearman antara *RGAP attention* dan *permutation importance* = **`0.81`**): `Shucked_weight` (`0.1291`), `Shell_weight` (`0.1285`), `Whole_weight` (`0.1265`), sedangkan `Sex` terendah (`0.1196`). Grafik tersimpan di `results/exp2_feature_importance.png`.

### Ringkasan Hasil Eksperimen 3 — Shared Bi-SSM + `K=J` (`results/exp3_bissm_abalone.json`)
- **5-Fold Test MSE**: **`0.4631 ± 0.0671`** ($\Delta$ MSE = `+0.0052` vs baseline lokal, paired t-test `p = 0.1384`), **333.095** parameter (+2.048 dari pelebaran `d_conv` `4 → 8`), rata-rata `7.69s/epoch`.
- Per fold (1–5): `0.4808`, `0.4025`, `0.5376`, `0.5264`, `0.3683`. Pembagian bobot dua arah menjaga jumlah parameter tetap efisien dibanding Bi-Mambular penuh, namun belum menurunkan MSE dibanding baseline pada Abalone.

### Ringkasan Hasil Eksperimen 4 — Parallel CrossNet (DCN-v2) (`results/exp4_crossnet_abalone.json`)
- **5-Fold Test MSE**: **`0.4631 ± 0.0609`** ($\Delta$ MSE = `+0.0052` vs baseline lokal, paired t-test `p = 0.1157`), **398.631** parameter (+67.584 total; cabang CrossNet low-rank `67.072` parameter), rata-rata `33.07s/epoch` (CPU).
- Per fold (1–5): `0.4894`, `0.4164`, `0.5280`, `0.5132`, `0.3684`. Interaksi fitur multiplikatif eksplisit berjalan stabil dengan sedikit perbaikan pada fold 4 (`-0.0002`), namun secara rata-rata belum melampaui baseline pada Abalone.

---

## Panduan & Standar Pull Request untuk Anggota (Eksperimen 1–4)

Agar setiap PR **tidak merusak baseline** (`DefaultMambularConfig` harus tetap `avg` + `PLE` + `unidirectional`) dan otomatis terdeteksi oleh `run_all_experiments.py` serta `compare_results.py`, ikuti konvensi berikut:

| Eksperimen | Fokus Pembongkaran Layer | File Skrip Training (di Root) | Output JSON (di `results/`) | Lokasi Modul yang Dimodifikasi | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Baseline** | Replikasi Paper Penuh | `train_abalone.py` | `results/baseline_abalone.json` | — *(jangan diubah default-nya)* | Selesai |
| **Exp 1** | Embedding: Learnable PLR / Hybrid | `train_abalone_plr.py` | `results/exp1_plr_abalone.json` | `mambular/arch_utils/embedding_layer.py` | Selesai (`0.4280 ± 0.0630`) |
| **Exp 2** | Pooling: Residual Gated Attention (RGAP) | `train_abalone_rgap.py` | `results/exp2_rgap_abalone.json` | `mambular/arch_utils/pooling_layers.py`, `src/explain.py` | Selesai (`0.4576 ± 0.0612`) |
| **Exp 3** | Mamba Block: Shared Bi-SSM + `K=J` | `train_abalone_bissm.py` | `results/exp3_bissm_abalone.json` | `mambular/arch_utils/mamba_arch.py` | Selesai (`0.4631 ± 0.0671`) |
| **Exp 4** | Interaction: Parallel CrossNet (DCN-v2) | `train_abalone_crossnet.py` | `results/exp4_crossnet_abalone.json` | `mambular/base_models/mambular.py`, `mambular/arch_utils/crossnet.py` | Selesai (`0.4631 ± 0.0609`) |

> **Penting saat membuat PR**: Jangan gunakan *"Add files via upload"* di folder root web GitHub untuk file yang seharusnya berada di dalam `mambular/`, `src/`, `tests/`, atau `docs/`. Gunakan `git clone` / `git push` atau upload langsung di dalam subfolder masing-masing agar struktur paket tidak rusak.
