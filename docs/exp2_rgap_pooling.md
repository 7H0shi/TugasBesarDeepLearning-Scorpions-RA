# Eksperimen 2 — Residual Gated Attention Pooling (RGAP)

Mengganti **average pooling** pada Mambular dengan **Residual Gated Attention Pooling**, lalu memakai bobot attention-nya (dan permutation importance sebagai pembanding) untuk memvisualisasikan **feature importance** per fitur Abalone.

Protokol eksperimen identik dengan baseline (`train_abalone.py`): fold, seed, optimizer, early stopping, dan preprocessing sama. `src/data.py` dan `src/trainer.py` **tidak diubah**. Satu-satunya perbedaan: `pooling_method: avg → rgap`.

## Desain layer

Input: token keluaran Mamba `H = [h_1 … h_J]`, bentuk `(B, J, d_model)`; untuk Abalone `J = 8` (7 numerik + `Sex`).

```
ĥ_j  = LayerNorm(h_j)                         # hanya untuk cabang skor
s_j  = wᵀ ( tanh(V ĥ_j) ⊙ sigmoid(U ĥ_j) )    # skor gated attention (Ilse et al., 2018)
a    = softmax_j(s)                           # a_j ≥ 0, Σ_j a_j = 1
z    = Σ_j a_j · h_j                          # vektor hasil attention pooling
out  = mean_j(h_j) + g ⊙ z                    # jalur residual + gate per-channel g
```

- **Gated**: skor attention memakai gerbang `tanh ⊙ sigmoid`.
- **Residual**: jalur rata-rata (baseline) tetap ada; cabang attention ditambahkan dengan gate per-channel `g` yang dipelajari.
- **Inisialisasi = baseline**: `w = 0` → attention tepat seragam (`z = mean`), `g = 1` → `out = 2·mean`. Faktor 2 dihilangkan oleh RMSNorm (`norm_f`) setelah pooling, sehingga training mulai dari fungsi yang (secara numerik) sama dengan average pooling.
- **Parameter tambahan**: `3·d_model + 2·attn_dim·(d_model+1) + attn_dim` = **4.384** untuk `d_model=64, attn_dim=32` (≈ +1,3% dari ~331k).
- Modul dibuat **paling akhir** di `Mambular.__init__`, sehingga inisialisasi acak seluruh modul baseline identik dengan `pooling="avg"` pada seed yang sama (diuji di `tests/`).

> Rumus persis "Residual Gated Attention Pooling" pada soal belum saya temukan terdefinisi di repo. Di atas adalah interpretasi yang dipakai di sini; jika dosen/soal menetapkan formula lain, cukup ubah `forward` di `mambular/arch_utils/pooling_layers.py`.

## File yang ditambah / diubah

| File | Status | Isi |
|---|---|---|
| `mambular/arch_utils/pooling_layers.py` | baru | `ResidualGatedAttentionPooling` |
| `mambular/base_models/mambular.py` | diubah (kecil) | opsi `pooling_method="rgap"` + `forward(..., return_attention=False)` |
| `src/explain.py` | baru | ekstraksi bobot attention, permutation importance, plot |
| `train_abalone_rgap.py` | baru | entry point eksperimen (5-fold CV + importance) |
| `tests/test_rgap_pooling.py` | baru | 15 unit test |
| `requirements.txt` | diubah | + `matplotlib` |

## Cara menjalankan

```bash
pip install -r requirements.txt
python -m pytest tests -q                 # opsional: verifikasi kode
python -u train_abalone_rgap.py           # 5-fold CV penuh, GPU dipakai otomatis
```

Opsi berguna: `--folds 1` (cek cepat 1 fold), `--attn-dim 32`, `--perm-repeats 5` (0 = matikan permutation importance), `--device cpu|cuda`, `--output-dir results`.

Output (di `results/`):

- `exp2_rgap_abalone.json` — MSE per fold, jumlah parameter, perbandingan berpasangan dengan baseline, bobot attention & permutation importance per fold.
- `exp2_feature_importance.csv` — tabel importance teragregasi (siap untuk laporan).
- `exp2_feature_importance.png` — gambar: panel kiri bobot attention relatif terhadap uniform (1,0 = average pooling), panel kanan permutation importance.

## Hasil (terverifikasi pada GPU CUDA, `seed=42`)

| | Test MSE (5-fold) | Parameter |
|---|---|---|
| Paper | 0,452 ± 0,043 | ~331k |
| Baseline repo (avg) | 0,4579 ± 0,0625 | 331.047 |
| **RGAP** | **0,4576 ± 0,0612** *(Δ = -0,0003; p = 0,8274)* | **335.431** *(+4.384)* |

`train_abalone_rgap.py` mencetak selisih berpasangan per fold terhadap `results/baseline_abalone.json`. Karena std antar-fold baseline besar (~0,06), selisih kecil kemungkinan masih dalam rentang noise; laporkan juga selisih per fold, jangan hanya rata-rata.

## Cara membaca feature importance (dan batasannya)

1. **Bobot attention ≠ importance kausal.** Mamba pada baseline bersifat kausal (searah): representasi token ke-j sudah memuat informasi token sebelumnya. Bobot di posisi j mencerminkan "informasi hingga posisi j", bukan hanya fitur j. `Sex` berada di akhir urutan (`Num|Cat`) sehingga bisa punya bias posisi. Eksperimen 3 (bidirectional) dapat mengubah gambaran ini.
2. **Permutation importance** dipakai sebagai pembanding independen dari bobot attention. Namun fitur Abalone saling berkorelasi tinggi (Length/Diameter/berat-berat), sehingga mengacak satu fitur sering "dikompensasi" fitur lain dan importance-nya bisa terlihat kecil. Nilai negatif kecil = noise.
3. Jika bobot attention hampir seragam (≈ 1/J) di semua fitur, model pada dasarnya berperilaku seperti average pooling; `attention_sample_std` di JSON menunjukkan apakah bobot bergantung pada input atau cenderung statis.
4. Dengan hanya 8 fitur dan 5 fold, korelasi peringkat (Spearman) bersifat deskriptif, bukan uji statistik.

## Catatan merge dengan eksperimen lain

Perubahan di `mambular.py` sengaja kecil dan terlokalisasi (1 baris import, 1 blok di akhir `__init__`, cabang `rgap` + `return_attention` di `forward`). Konflik paling mungkin dengan Eksperimen 4 (CrossNet) karena sama-sama menyentuh `forward`; selesaikan dengan mempertahankan kedua perubahan. `mambular/configs/mambular_config.py` dan `arch_utils/__init__.py` sengaja tidak disentuh untuk mengurangi konflik; ukuran hidden scorer dapat diubah lewat `--attn-dim`.
