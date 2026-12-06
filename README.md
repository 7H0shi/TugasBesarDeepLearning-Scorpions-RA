# Tugas Besar Deep Learning — Replikasi Mambular (Dataset Abalone)

Implementasi kode **Mambular** (*pure PyTorch*) berdasarkan implementasi resmi [`basf/mamba-tabular` (v0.2.4)](https://github.com/basf/mamba-tabular) dan paper:

- **Judul Paper**: *Mambular: A Sequential Model for Tabular Deep Learning* (Anton Frederik Thielmann et al., 2024/2025)
- **Link Paper (arXiv / DOI)**: https://arxiv.org/abs/2408.06291 | https://doi.org/10.48550/arXiv.2408.06291
- **Dataset**: [UCI Abalone](https://archive.ics.uci.edu/dataset/1/abalone) (DOI: https://doi.org/10.24432/C55C7W) — 4.177 sampel, 8 fitur numerik + 1 fitur kategorikal (`Sex`), target regresi `Rings`.

---

## Struktur Repositori

```text
TugasBesarDeepLearning-Scorpions-RA/
├── data/
│   └── abalone.csv                  # Dataset UCI Abalone (4.177 baris, 9 kolom)
├── mambular/
│   ├── arch_utils/
│   │   ├── embedding_layer.py       # Embedding fitur numerik (PLE->Linear) & kategorikal
│   │   ├── mamba_arch.py            # Mamba, ResidualBlock, MambaBlock, selective_scan_seq
│   │   ├── mlp_utils.py             # Tabular head (single linear layer sesuai paper)
│   │   └── normalization_layers.py  # RMSNorm, LayerNorm, BatchNorm, dll.
│   ├── base_models/
│   │   ├── basemodel.py             # BaseModel (parameter counting, save/load)
│   │   └── mambular.py              # Arsitektur utama Mambular
│   ├── configs/
│   │   └── mambular_config.py       # DefaultMambularConfig (sesuai Table 14 & Table 22)
│   └── preprocessing/
│       ├── ple_encoding.py          # Piecewise Linear Encoding (PLE) berbasis Decision Tree
│       ├── prepro_utils.py          # ContinuousOrdinalEncoder, CustomBinner, OneHotFromOrdinal
│       └── preprocessor.py          # MinMaxScaler(-1, +1) + PLE + OrdinalEncoder
├── results/
│   └── baseline_abalone.json        # Hasil verifikasi baseline 5-fold CV
├── src/
│   ├── data.py                      # 5-fold CV split, standardisasi target y, Preprocessor
│   └── trainer.py                   # Training loop PyTorch (Adam, ReduceLROnPlateau, EarlyStopping)
├── requirements.txt
└── train_abalone.py                 # Entry point CLI untuk menjalankan baseline 5-fold CV
```

---

## Konfigurasi Baseline Penuh (Sesuai Paper)

Mengikuti **Section 3 (Hal. 6)**, **Appendix B (Hal. 12)**, **Table 14 (Hal. 18)**, dan **Table 22 (Hal. 21)**:

- **Arsitektur**: `d_model = 64`, `n_layers = 4`, `expand_factor = 2`, `d_conv = 4`, `conv_bias = True`, `d_state = 128`, `dropout = 0.0`, `norm = RMSNorm`, `activation = SiLU`, `pooling_method = avg`, `bidirectional = False`, `use_learnable_interaction = False`, `head_layer_sizes = ()` (single output layer).
- **Preprocessing**:
  - Hapus *missing values*.
  - Standardisasi target `Rings` (`StandardScaler` di-*fit* pada `y_train` per fold).
  - Scaling fitur numerik ke `(-1, +1)` sebelum *Piecewise Linear Encoding* (`PLE`, `n_bins = 64`).
  - *Integer-encoding* fitur kategorikal (`Sex`).
  - Urutan sekuens fitur `Num|Cat` (numerik terlebih dahulu, diikuti kategorikal).
- **Training**: `optimizer = Adam`, `lr = 1e-4`, `weight_decay = 1e-6`, `batch_size = 128`, `max_epochs = 200`, `early_stopping patience = 15` (`val_loss`), `ReduceLROnPlateau` (`factor = 0.1`, `patience = 10`).

---

## Cara Instalasi & Menjalankan

```bash
pip install -r requirements.txt
python -u train_abalone.py
```

Opsi CLI yang tersedia:
```bash
python -u train_abalone.py --seed 42 --n-splits 5 --epochs 200 --batch-size 128 --patience 15 --n-bins 64 --device auto
```

> **Estimasi waktu**: Pada GPU NVIDIA RTX 3060 Laptop, 1 epoch membutuhkan rata-rata **~3,2 detik**, sehingga total 5-fold CV penuh (sekitar ~244 epoch gabungan dengan *early stopping*) selesai dalam **~13 menit**.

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

---

## Panduan Titik Modifikasi Layer (Untuk Eksperimen Kelompok)

Agar eksperimen arsitektur tetap adil (*controlled ablation*), pertahankan `src/data.py`, `src/trainer.py`, dan hyperparameter default tetap sama, lalu ubah layer target sesuai tugas masing-masing:

- **Eksperimen 1 (Embedding Layer — PLR / Hybrid PLE+PLR)**: Modifikasi `mambular/arch_utils/embedding_layer.py` (dan opsi di `src/data.py` jika menggunakan fitur ternormalisasi langsung tanpa PLE).
- **Eksperimen 2 (Pooling Layer — Residual Gated Attention Pooling)**: Modifikasi bagian pooling sebelum `self.norm_f` & `self.tabular_head` di `mambular/base_models/mambular.py`.
- **Eksperimen 3 (Mamba Block — Weight-Shared Bidirectional SSM + `K = J`)**: Modifikasi `MambaBlock` di `mambular/arch_utils/mamba_arch.py` (`conv1d` kernel size & *shared-weight bidirectional pass*).
- **Eksperimen 4 (Feature Interaction — Parallel DCN-v2 / CrossNet)**: Tambahkan cabang CrossNet paralel pada `mambular/base_models/mambular.py`.
