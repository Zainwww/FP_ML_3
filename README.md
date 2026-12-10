# Prediksi Konsumsi Energi Peralatan Rumah Tangga: Benchmark 14 Model, Tanpa vs Dengan Feature Engineering

Final Project Praktikum Machine Learning (Praktikum ML RKA), **Kelompok 3**.

Proyek ini memprediksi energi yang dipakai peralatan rumah tangga (`Appliances`, dalam Wh) setiap 10 menit berdasarkan sensor dalam ruangan, data cuaca, dan riwayat konsumsi. Sebanyak **14 model** (2 baseline dan 12 model machine learning dari 6 keluarga algoritma) dibandingkan dalam dua skenario:

- **Skenario 1, tanpa feature engineering:** 27 fitur mentah dari dataset.
- **Skenario 2, dengan feature engineering:** 31 fitur rekayasa yang sepenuhnya kausal dan tahan terhadap pergeseran musiman (*seasonal drift*).

Kedua skenario memakai pembagian train/test kronologis yang sama persis, sehingga perbandingannya adil.

---

## Isi Repositori

| File | Keterangan |
|---|---|
| `FP_Energi_14Model_PerbandinganFE.ipynb` | Notebook utama: EDA, feature engineering, tuning, evaluasi, dan explainability |
| `energydata_complete.csv` | Dataset (UCI *Appliances Energy Prediction*, sekitar 19.735 baris dengan interval 10 menit) |
| `ProposalAwal_Kelompok3.pptx` | Slide proposal awal Kelompok 3 |

---

## Dataset

[Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) dari UCI Machine Learning Repository. Data berasal dari sebuah rumah di Belgia dan mencakup periode **11 Januari sampai 27 Mei 2016**, dicatat setiap 10 menit.

| Kolom | Arti |
|---|---|
| `date` | Waktu pencatatan (langkah 10 menit) |
| `Appliances` | **Target**: energi yang dipakai peralatan (Wh) |
| `lights` | Energi yang dipakai lampu (Wh) |
| `T1`–`T9`, `RH_1`–`RH_9` | Suhu (°C) dan kelembapan relatif (%) di 9 ruangan atau area rumah |
| `T_out`, `RH_out`, `Press_mm_hg`, `Windspeed`, `Visibility`, `Tdewpoint` | Data stasiun cuaca |
| `rv1`, `rv2` | Variabel acak (noise yang sengaja disertakan dalam dataset untuk menguji seleksi fitur) |

---

## Model

| Keluarga | Model | Akselerasi di GPU Colab |
|---|---|---|
| Baseline (2) | `Train Mean`, `Persistence (lag 1)` | CPU |
| Linear & Polinomial (3) | `Linear Regression`, `Ridge`, `Polynomial Ridge (d=2)` | RAPIDS `cuML`, cadangan CPU |
| Jarak & Kernel (2) | `KNN`, `SVR (RBF)` | RAPIDS `cuML`, cadangan CPU |
| Single Tree (2) | `Decision Tree`, `Extra Tree` | CPU (scikit-learn) |
| Bagging Ensemble (2) | `Random Forest`, `Extra Trees` | RF: `cuML`, cadangan CPU · ET: CPU multi-core |
| Gradient Boosting (3) | `Histogram GBM`, `LightGBM`, `XGBoost` | XGBoost: CUDA · LightGBM: GPU jika didukung · HistGBM: CPU |

Notebook mendeteksi backend GPU yang tersedia secara otomatis, menguji masing-masing (*smoke-test*), dan beralih ke CPU jika backend tidak ada atau gagal.

---

## Metodologi

### 1. Pembagian data kronologis tanpa kebocoran (*leakage*)
- **144 baris** pertama (24 jam) dibuang pada kedua skenario. Baris ini menjadi *warmup* untuk fitur lag terpanjang (`lag_144`).
- Sisa data dibagi **80:20 sesuai urutan waktu**: **15.672 baris train** (12 Januari sampai 30 April 2016) dan **3.919 baris test** (Mei 2016).
- Seluruh EDA, seleksi fitur, uji ablasi, dan tuning hyperparameter **hanya memakai data train**. Data test dievaluasi **satu kali saja**, di tahap akhir.

### 2. EDA khusus data train
- **Distribusi target:** sangat condong ke kanan (*right-skewed*), sehingga target dimodelkan sebagai `log1p(Wh)`.
- **Pola waktu:** heatmap jam × hari dan autokorelasi (ACF) menunjukkan siklus harian serta autokorelasi kuat pada lag pendek dan lag 24 jam (lag 144).
- **Pergeseran kovariat musiman:** suhu dalam dan luar ruangan naik dari Januari ke April, sedangkan `Appliances` tetap stasioner, sehingga suhu absolut bukan fitur yang andal.
- **Multikolinearitas dan *noise floor*:** `rv1` dan `rv2` identik dan tidak membawa informasi (MI = 0). `T6` dan `T_out` berkorelasi sangat tinggi (r ≈ 0,97). `Visibility` memiliki sinyal paling lemah.

### 3. Feature engineering (Skenario 2, 31 fitur)
Dibuang: `rv1`, `rv2`, `Visibility`, dan suhu absolut musiman (`T1`–`T9`, `T_out`, `Tdewpoint`).

| Kelompok | Fitur |
|---|---|
| Waktu siklikal & kalender (5) | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend` |
| Riwayat target dalam skala `log1p`, sepenuhnya kausal dengan `shift ≥ 1` (13) | `log_lag_{1,2,3,6,18,144}`, `log_roll_mean_{3,6,18}`, `log_roll_std_{3,6}`, `log_ewm_6`, `log_diff_1_2` |
| Fitur suhu/kelembapan relatif dan perubahan 30 menit (10) | `T_in_minus_out`, `RH_in_minus_out`, `T1_rel`, `T2_rel`, `T3_rel`, `RH1_rel`, `RH8_rel`, `T3_diff3`, `RH1_diff3`, `lights_log` |
| Cuaca dengan drift rendah (3) | `RH_out`, `Press_mm_hg`, `Windspeed` |

**Uji ablasi** (5-fold `TimeSeriesSplit`, hanya pada data train) membandingkan fitur mentah, set fitur lama, fitur baru ditambah suhu absolut, dan set fitur final yang tahan drift.

### 4. Audit anti-leakage otomatis
Serangkaian *assertion* yang harus lulus semua sebelum pemodelan:
- Periode train berakhir sebelum periode test dimulai, dan kedua skenario memiliki tanggal serta target yang identik.
- Target dan `date` tidak muncul di matriks fitur mana pun, dan tidak ada nilai NaN.
- **Uji perturbasi:** satu nilai target diubah sebesar +10.000, lalu dicek bahwa tidak ada fitur pada atau sebelum langkah waktu tersebut yang ikut berubah.
- Nilai lag dan rolling dicek secara numerik, dan setiap fold CV dicek agar mengikuti urutan waktu.

### 5. Pemodelan dan tuning
- Setiap model dibungkus dalam `TransformedTargetRegressor(Pipeline(...))`, dengan `log1p`/`expm1` pada target serta scaling atau ekspansi polinomial di dalam pipeline, sehingga setiap fold CV benar-benar terisolasi.
- Hyperparameter dituning dengan `GridSearchCV` dan 5-fold `TimeSeriesSplit`, dengan skor RMSE pada skala Wh asli.
- Model GPU dijalankan dengan `n_jobs=1` agar tidak berebut memori CUDA. Model CPU memakai multithreading.

### 6. Evaluasi dan analisis
- Metrik pada data test: **RMSE, MAE, R², MAPE**.
- Grafik benchmark 3 panel untuk setiap skenario, serta perbandingan berdampingan tanpa dan dengan feature engineering.
- Akurasi dibandingkan dengan waktu tuning, dan kesesuaian peringkat CV dengan peringkat test (korelasi Spearman).
- Diagnostik model terbaik: aktual vs prediksi, residual, dan error per jam.
- **Explainability:** permutation importance per fitur dan per kelompok fitur, serta **SHAP** (beeswarm global, dan waterfall lokal untuk satu momen beban puncak dan satu momen beban rendah).
- **Uji sensitivitas operasional:** prediksi *t-1* yang ketat, di mana semua sensor dan `lights` juga di-lag satu langkah, dibandingkan dengan pengaturan standar UCI yang memakai pembacaan sensor pada waktu yang sama.

---

## Cara Menjalankan

### Google Colab (disarankan)
1. Buka notebook di [Google Colab](https://colab.research.google.com/).
2. Pilih **Runtime → Change runtime type**, lalu pilih GPU (**T4**, L4, atau A100).
3. Upload `energydata_complete.csv` ke `/content/`, atau simpan di Google Drive (`MyDrive/` atau `MyDrive/FP/`). Sel pertama juga menyediakan prompt upload.
4. Klik **Runtime → Run all**. Paket yang belum ada (`lightgbm`, `xgboost`, `shap`, `cuml-cu12`) akan diinstal otomatis.
5. Di akhir, semua CSV hasil dan grafik dikemas dalam `hasil_FP_14model_Colab.zip` untuk diunduh.

### Lokal (Jupyter)
```bash
pip install numpy pandas matplotlib seaborn scikit-learn lightgbm xgboost shap jupyter
jupyter notebook FP_Energi_14Model_PerbandinganFE.ipynb
```
Simpan `energydata_complete.csv` di folder yang sama dengan notebook. Tanpa GPU NVIDIA, semuanya berjalan di CPU. Hasilnya tetap jalan tetapi lebih lambat, terutama untuk tuning SVR dan Random Forest.

> Dibutuhkan `scikit-learn` versi 1.4 atau lebih baru (notebook memakai `root_mean_squared_error`).

---

## Hasil Keluaran

| File | Isi |
|---|---|
| `hasil_evaluasi_14model_tanpa_FE.csv` | Metrik test untuk 14 model, Skenario 1 (tanpa FE) |
| `hasil_evaluasi_14model_dengan_FE.csv` | Metrik test untuk 14 model, Skenario 2 (dengan FE) |
| `perbandingan_14model_FE_vs_NoFE.csv` | Perbandingan berdampingan dan penurunan RMSE berkat feature engineering |
| `hasil_shap_importance.csv` | Rata-rata absolut, rata-rata bertanda, dan simpangan baku nilai SHAP per fitur (skala `log1p`) |
| `figures/14m_*.png` | Semua grafik (EDA, benchmark, diagnostik, importance, SHAP) |
| `hasil_FP_14model_Colab.zip` | Arsip berisi semua file di atas |

---

## Teknologi

Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost · RAPIDS cuML · SHAP · Matplotlib · Seaborn · Google Colab (GPU)
