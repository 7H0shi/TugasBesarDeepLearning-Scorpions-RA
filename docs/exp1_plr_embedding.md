# Eksperimen 1 — Learnable Periodic Embedding (PLR)

Mengganti *Piecewise Linear Encoding* (**PLE**) berbasis *decision tree* (batas *bin* statis/beku sebelum training) dengan **Periodic–Linear–SiLU Embedding (PLR)** yang melatih frekuensi Fourier secara *end-to-end* (Gorishniy et al., NeurIPS 2022).

Protokol eksperimen identik dengan baseline (`train_abalone.py`): split 5-fold, seed, optimizer Adam (`lr=1e-4`, `weight_decay=1e-6`), batch size 128, early stopping patience 15, dan backbone Mamba tidak diubah.

## Desain Layer (`PeriodicEmbedding`)

Untuk setiap fitur numerik skalar $x \in [-1, 1]$ (setelah `MinMaxScaler(-1, 1)`):

```text
v = 2 * pi * x * c                 (c in R^{n_freq}, diinisialisasi N(0, sigma^2), learnable)
p = [sin(v), cos(v)]               (dimensi 2 * n_freq = 64 untuk n_freq = 32)
e = SiLU(W * p + b)                (proyeksi linear ke d_model = 64)
```

- **Kenapa cocok untuk Abalone**: 7 fitur numerik Abalone merupakan ukuran fisik kontinu yang halus (*Length, Diameter, Height, Weights*). PLR mempelajari representasi kontinu tanpa diskritisasi kaku.
- **Dimensi setara baseline**: Dengan `n_frequencies = 32`, panjang vektor periodik `2 * 32 = 64` setara dengan `n_bins = 64` pada PLE baseline.

## Cara Menjalankan

```bash
python -m pytest tests -q
python -u train_abalone_plr.py --device cuda
```

## Hasil (terverifikasi pada GPU CUDA, `seed=42`)

| Model | Test MSE (5-Fold) | $\Delta$ MSE vs Baseline | Paired *p*-value | Parameter |
|---|---|---:|---:|---|
| Paper Baseline | 0.4520 ± 0.0430 | — | — | ~331k |
| Baseline Repo (PLE + Avg) | 0.4579 ± 0.0625 | 0.0000 | — | 331,047 |
| **Exp 1 (PLR)** | **0.4280 ± 0.0630** | **-0.0299** | **0.0105** | **332,641** |

- **Konsistensi antar-fold**: PLR mengungguli baseline pada **seluruh 5 fold** (`-0.0440`, `-0.0125`, `-0.0158`, `-0.0411`, `-0.0359`) dengan peningkatan signifikan secara statistik ($p = 0.0105 < 0.05$).
- **Efisiensi parameter**: Hanya menambah `+1,594` parameter (< 0,5%) dibanding baseline (`332,641` vs `331,047`), dan sudah melampaui target Mambular di paper (`0.452`).
