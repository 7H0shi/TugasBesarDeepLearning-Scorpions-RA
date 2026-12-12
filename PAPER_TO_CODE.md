# Peta Paper ke Kode (*Paper-to-Code Mapping*)

Dokumen ini memetakan setiap diagram, persamaan matematis, dan protokol eksperimen pada paper referensi langsung ke berkas, kelas, dan baris kode di repositori ini.

## 1. Identitas Paper & Target Replikasi

- **Judul Paper**: *Mambular: A Sequential Model for Tabular Deep Learning* (Anton Frederik Thielmann, Manish Kumar, Christoph Weisser, Arik Reuter, Benjamin Säfken, Soheila Samiee)
- **Tautan Paper**: https://arxiv.org/abs/2408.06291 (`arXiv:2408.06291v2`) | DOI: https://doi.org/10.48550/arXiv.2408.06291
- **Kode Rujukan Resmi**: https://github.com/basf/mamba-tabular (`v0.2.4`)
- **Dataset Benchmark**: [UCI Abalone (`AB`)](https://archive.ics.uci.edu/dataset/1/abalone) — `4.177` sampel (`7` numerik, `1` kategorikal `Sex`, target `Rings`)
- **Capaian Replikasi**:
  - **Target Paper** *(Table 5, Hal. 12; Table 23, Hal. 21)*: 5-Fold Test MSE **`0.452 ± 0.043`**, parameter **`~331k`**
  - **Replikasi Baseline Lokal** (`train_abalone.py`): **`0.4579 ± 0.0625`** (**capaian `98,7%` ≥ 95%**), **`331,047`** parameter
  - **Eksperimen 1 — PLR** (`train_abalone_plr.py`): **`0.4280 ± 0.0630`** ($\Delta = -0.0299$, `p = 0.0105`), **`332,641`** parameter
  - **Eksperimen 2 — RGAP** (`train_abalone_rgap.py`): **`0.4576 ± 0.0612`** ($\Delta = -0.0003$, Spearman `0.81`), **`335,431`** parameter
  - **Eksperimen 3 — Shared Bi-SSM + `K=J`** (`train_abalone_bissm.py`): **`0.4631 ± 0.0671`** ($\Delta = +0.0052$, `p = 0.1384`), **`333,095`** parameter
  - **Eksperimen 4 — Parallel CrossNet (DCN-v2)** (`train_abalone_crossnet.py`): **`0.4631 ± 0.0609`** ($\Delta = +0.0052$, `p = 0.1157`), **`398,631`** parameter

---

## 2. Pemetaan Diagram, Persamaan, & Bagian Paper ke Kode

### A. Figure 1 (Hal. 2) & Persamaan 1 (Hal. 3) — Pra-pemrosesan & Embedding Layer

| Elemen di Paper | Penjelasan Paper | File & Simbol di Kode | Baris |
| :--- | :--- | :--- | :---: |
| **Drop Missing & Target Norm** *(Sec. 3, Hal. 6; App. B, Hal. 12)* | Hapus *missing value*; standardisasi target regresi $y$ hanya menggunakan statistik data latih fold tersebut | `src/data.py` → `load_abalone_dataframe`, `prepare_abalone_folds` (`StandardScaler`) | `L67–L81`, `L136–L143` |
| **Scaling `(-1, +1)`** *(App. B, Hal. 12)* | Fitur numerik di-scale ke rentang `(-1, +1)` sebelum masuk PLE | `mambular/preprocessing/preprocessor.py` → `MinMaxScaler(feature_range=(-1, 1))` | `L150` |
| **PLE Eq. 1** *(Sec. 2, Hal. 3)* | Decision tree (`max_leaf_nodes=64`) mendeteksi batas *bin* $b_t$, lalu mengkodekan $z^t = \text{clip}\big(\frac{x - b_{t-1}}{b_t - b_{t-1}}, 0, 1\big)$ | `mambular/preprocessing/ple_encoding.py` → `PLE.fit`, `PLE.transform` | `L6–L63` |
| **Integer Cat Encoding + `<UNK>`** *(Sec. 2, Hal. 2–3)* | Fitur kategorikal (`Sex`) dipetakan ke indeks `1..K` per kolom (`0` untuk kategori tak dikenal `<UNK>`) | `mambular/preprocessing/prepro_utils.py` → `ContinuousOrdinalEncoder` | `L29–L65` |
| **Linear Embedder ($x_{\text{num}}$)** *(Fig. 1, Hal. 2)* | Tiap fitur numerik punya proyeksi linear terpisah `nn.Linear(n_bins, d_model, bias=False)` | `mambular/arch_utils/embedding_layer.py` → `EmbeddingLayer` (`self.num_embeddings`) | `L81–L89` |
| **Token Embedder ($x_{\text{cat}}$)** *(Fig. 1, Hal. 2)* | `nn.Embedding(num_categories + 1, d_model)` terpisah per fitur kategorikal | `mambular/arch_utils/embedding_layer.py` → `EmbeddingLayer` (`self.cat_embeddings`) | `L109–L119` |
| **Sequence Matrix $\mathbf{Z} \in \mathbb{R}^{N \times J \times d}$** *(Sec. 3, Hal. 6; Table 4, Hal. 8)* | Penggabungan token fitur dengan urutan default **`Num\|Cat`** (`num_cat`) | `mambular/arch_utils/embedding_layer.py` → `EmbeddingLayer.forward` | `L172–L176` |

---

### B. Figure 2 (Hal. 4), Figure 3 (Hal. 5), & Persamaan 2–4 (Hal. 3–4) — `N× Mamba Block`

| Elemen di Paper | Penjelasan Paper | File & Simbol di Kode | Baris |
| :--- | :--- | :--- | :---: |
| **Stack `N× Mamba Block` (`N=4`)** *(Fig. 3, Hal. 5; Table 22, Hal. 21)* | 4 blok Mamba bertingkat dengan *Pre-Norm* (`RMSNorm`) dan *skip connection* (`output = block(norm(x)) + x`) | `mambular/arch_utils/mamba_arch.py` → `Mamba`, `ResidualBlock.forward` | `L19–L78`, `L81–L158` |
| **Proyeksi Awal $\mathbf{z}$ dan $\mathbf{z}'$** *(Fig. 3 bawah, Hal. 5)* | Proyeksi input `d_model=64` → `2*d_inner=256`, dibelah dua menjadi cabang SSM (`x_fwd`) & cabang gate (`z_fwd`) | `mambular/arch_utils/mamba_arch.py` → `MambaBlock.forward` (`in_proj_fwd`, `.chunk(2)`) | `L287–L288` |
| **1D Convolution (`K=4`)** *(Sec. 2, Hal. 3; Fig. 3)* | Konvolusi 1D depthwise sepanjang sumbu fitur $J$ (`kernel_size=4`, `padding=3`, slice `:L`) + aktivasi `SiLU` | `mambular/arch_utils/mamba_arch.py` → `conv1d_fwd`, `MambaBlock.forward` | `L195–L202`, `L290–L308` |
| **Matriks $\mathbf{A}, \mathbf{B}, \Delta, \mathbf{C}, \alpha$** *(Sec. 2, Hal. 3–4)* | $\mathbf{A} = -\exp(A_{\log})$ (peluruhan stabil), $\alpha = \mathbf{D}$ (*skip* skala), sedangkan $(\Delta, \mathbf{B}, \mathbf{C})$ bergantung input (*selective*) | `mambular/arch_utils/mamba_arch.py` → `MambaBlock.ssm` | `L334–L354` |
| **Persamaan 2 (Update Rekursif $\mathbf{h}_j$)** *(Hal. 3; Fig. 2, Hal. 4)* | $\mathbf{h}_j = \exp(\Delta \odot \mathbf{A}) \mathbf{h}_{j-1} + (\Delta \odot \mathbf{B})\bar{\mathbf{z}}_j$ diiterasi dari fitur $t=0$ sampai $J-1$ | `mambular/arch_utils/mamba_arch.py` → `MambaBlock.selective_scan_seq` | `L356–L371` |
| **Persamaan 3 ($\tilde{\mathbf{x}}$)** *(Hal. 4; Fig. 3)* | $\tilde{\mathbf{x}} = (\mathbf{H} \cdot \mathbf{C}^T) + \alpha \odot \mathbf{z}$ | `mambular/arch_utils/mamba_arch.py` → `MambaBlock.selective_scan_seq` | `L372–L374` |
| **Persamaan 4 ($\tilde{\mathbf{x}}_{\text{final}}$)** *(Hal. 4; Fig. 3 atas)* | Gating dengan cabang $\mathbf{z}'$ (`y * SiLU(z_fwd)`) lalu proyeksi balik `d_inner=128 → d_model=64` | `mambular/arch_utils/mamba_arch.py` → `MambaBlock.forward` (`out_proj`) | `L319–L323` |

---

### C. Figure 3 Atas (Hal. 5) & Section 3 (Hal. 6) — Pooling, Norm, & Tabular Head

| Elemen di Paper | Penjelasan Paper | File & Simbol di Kode | Baris |
| :--- | :--- | :--- | :---: |
| **Average Pooling** *(Sec. 2, Hal. 4; Table 1, Hal. 6)* | Rata-rata sepanjang sumbu fitur $J$: `(N, J, d) → (N, d)` | `mambular/base_models/mambular.py` → `Mambular.forward` (`torch.mean(x, dim=1)`) | `L174–L175` |
| **Final Norm (`RMSNorm`)** *(Table 22, Hal. 21)* | Normalisasi vektor representasi sebelum *head* | `mambular/base_models/mambular.py` → `self.norm_f` | `L93–L98`, `L190` |
| **Tabular Head** *(Sec. 3, Hal. 6)* | 1 layer output linear `nn.Linear(64, 1)` tanpa aktivasi/dropout (`head_layer_sizes=()`) | `mambular/base_models/mambular.py` & `mambular/arch_utils/mlp_utils.py` → `MLP` | `L125–L138`, `L191` |

---

### D. Protokol Eksperimen, Validasi, & Hyperparameter (Hal. 6, 12, 13, 18, 21)

| Protokol di Paper | Nilai Spesifikasi | File & Simbol di Kode | Baris |
| :--- | :--- | :--- | :---: |
| **5-Fold CV & Split 64/16/20** *(Table 7, Hal. 13)* | `KFold(n_splits=5)` lalu split train/val `80/20` → rata-rata `~2673 / 669 / 835` sampel | `src/data.py` → `prepare_abalone_folds` | `L100–L135` |
| **Hyperparameter Arsitektur** *(Table 22, Hal. 21)* | `d_model=64`, `n_layers=4`, `expand_factor=2`, `d_conv=4`, `d_state=128`, `dropout=0.0`, `RMSNorm`, `SiLU` | `mambular/configs/mambular_config.py` → `DefaultMambularConfig` | `L7–L53` |
| **Optimizer, LR, & Scheduler** *(Sec. 3, Hal. 6; Table 14, Hal. 18)* | `MSELoss`, `Adam(lr=1e-4, weight_decay=1e-6)`, `ReduceLROnPlateau(factor=0.1, patience=10)` | `src/trainer.py` → `train_and_evaluate_fold` | `L90–L100` |
| **Early Stopping & Best Checkpoint** *(Sec. 3, Hal. 6)* | `max_epochs=200`, `batch_size=128`, `patience=15` pada `val_loss`, simpan & pulihkan bobot terbaik | `src/trainer.py` → `best_state`, `_evaluate_mse` | `L44–L54`, `L101–L134` |

---

## 3. Pelacakan Bentuk Tensor (*Tensor Shape Flow*) — 1 Batch Abalone

Untuk batch size `N = 128`, jumlah fitur `J = 8` (`7` numerik + `1` kategorikal `Sex`), `d_model = 64`, `expand_factor = 2` (`d_inner = 128`), `d_state = 128`:

1. **Input mentah**: `7` fitur numerik `(128, ≤64)` pasca-PLE + `1` fitur kategorikal `(128, 1)`
2. **Output `EmbeddingLayer`**: `Z` berbentuk **`(128, 8, 64)`** (`Num|Cat`)
3. **Di dalam `MambaBlock`**:
   - `in_proj_fwd(x)` → `(128, 8, 256)` → `chunk(2)` menjadi `x_fwd` `(128, 8, 128)` dan `z_fwd` `(128, 8, 128)`
   - `conv1d_fwd` (`K=4`) → `(128, 8, 128)`
   - `selective_scan_seq`: *hidden state* per langkah `h` berbentuk `(128, 128, 128)`, ditumpuk menjadi `H` `(128, 8, 128, 128)`, lalu diproyeksi `C` + `D*x` → `(128, 8, 128)`
   - `out_proj(y * SiLU(z_fwd))` → **`(128, 8, 64)`** (diulang 4 kali dengan residual)
4. **Pooling (`avg` / `rgap`)**: `(128, 8, 64)` → **`(128, 64)`**
5. **`norm_f` → `tabular_head`**: `(128, 64)` → **`(128, 1)`** (prediksi target `Rings` ternormalisasi)

---

## 4. Peta Modifikasi Eksperimen Tambahan

| Eksperimen | Hipotesis & Perubahan Arsitektur | Berkas Terkait |
| :--- | :--- | :--- |
| **Exp 1 — Learnable Periodic Embedding (PLR)** | Mengganti *frozen* PLE berbasis *decision tree* dengan modul neural `PeriodicEmbedding`: $\text{SiLU}(\mathbf{W}[\sin(2\pi \mathbf{c}x), \cos(2\pi \mathbf{c}x)] + \mathbf{b})$ berfrekuensi *learnable* (`n_freq=32`, dimensi setara PLE 64). | `mambular/arch_utils/embedding_layer.py` (`PeriodicEmbedding` `L15–L47`), `train_abalone_plr.py`, `results/exp1_plr_abalone.json`, `docs/exp1_plr_embedding.md` |
| **Exp 2 — Residual Gated Attention Pooling (RGAP)** | Mengganti `torch.mean` dengan `ResidualGatedAttentionPooling` ($\alpha_j = \text{softmax}(\mathbf{w}^\top(\tanh(\mathbf{V}\hat{\mathbf{h}}_j)\odot\sigma(\mathbf{U}\hat{\mathbf{h}}_j)))$, $\text{out} = \bar{\mathbf{h}} + \mathbf{g}\odot\sum \alpha_j \mathbf{h}_j$) untuk interpretabilitas bobot fitur. | `mambular/arch_utils/pooling_layers.py` (`L5–L66`), `mambular/base_models/mambular.py` (`L180–L185`), `src/explain.py`, `train_abalone_rgap.py`, `results/exp2_*`, `docs/exp2_rgap_pooling.md` |
| **Exp 3 — Weight-Shared Bi-SSM + Full Kernel `K=J`** | Memperlebar kernel `conv1d` menjadi `K = J = 8` (`full_sequence_kernel=True`) dan menjalankan arah maju + terbalik memakai satu set bobot SSM bersama (`y_fwd + flip(y_bwd)`) agar *flip-equivariant* tanpa menggandakan parameter 2×. | `mambular/arch_utils/mamba_arch.py` (`_conv_act_ssm`, `_forward_shared_bidirectional`), `mambular/base_models/mambular.py`, `train_abalone_bissm.py`, `results/exp3_bissm_abalone.json`, `tests/test_bissm.py` |
| **Exp 4 — Parallel CrossNet (DCN-v2)** | Menambahkan cabang paralel 2-layer *low-rank* CrossNet ($\mathbf{x}_{l+1} = \mathbf{x}_0 \odot (\mathbf{U}_l(\mathbf{V}_l^\top \mathbf{x}_l) + \mathbf{b}_l) + \mathbf{x}_l$, `r=32`) berdampingan dengan Mamba untuk interaksi multiplikatif eksplisit lalu digabung sebelum `tabular_head`. | `mambular/arch_utils/crossnet.py` (`CrossLayerV2`, `CrossNet`), `mambular/base_models/mambular.py`, `train_abalone_crossnet.py`, `results/exp4_crossnet_abalone.json`, `tests/test_crossnet.py` |
| **Runner & Evaluator Terpadu** | Menjalankan seluruh eksperimen secara konsisten & menghitung $\Delta$ MSE + *paired t-test* antar-5 fold. | `run_all_experiments.py`, `compare_results.py`, `tests/` |
