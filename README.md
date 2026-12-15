# Prediksi Konsumsi Energi Peralatan Rumah Tangga: Benchmark 14 Model (Tanpa vs Dengan Feature Engineering)

Repositori ini memuat Final Project Praktikum Machine Learning (Praktikum ML RKA) oleh **Kelompok 3**.

Proyek ini memprediksi konsumsi energi peralatan rumah tangga (`Appliances`, dalam satuan Wh) pada interval 10 menit. Prediksi memanfaatkan pembacaan sensor ruangan, data stasiun cuaca, serta riwayat konsumsi energi sebelumnya. Pengujian membandingkan **14 model** (2 model baseline dan 12 model machine learning dari 6 keluarga algoritma) dalam dua skenario eksperimen:

- **Skenario 1 (Tanpa Feature Engineering):** memakai 27 fitur mentah langsung dari dataset.
- **Skenario 2 (Dengan Feature Engineering):** memakai 31 fitur rekayasa yang kausal dan tahan terhadap pergeseran musiman (*seasonal drift*).

Kedua skenario memakai pembagian data train dan test kronologis yang identik. Perbandingan kinerjanya pun berlangsung adil. Hyperparameter setiap model dioptimasi dengan **Optuna** (TPE Bayesian Optimization), dan parameter default selalu dievaluasi lebih dulu sebagai pembanding.

---

## Ringkasan Hasil Utama

Hasil di bawah berasal dari eksekusi penuh [FP_Energi_14Model_PerbandinganFE.ipynb](FP_Energi_14Model_PerbandinganFE.ipynb) dengan tuning Optuna dalam mode CPU (GPU tidak terdeteksi). Hasil evaluasi pada held-out test set (3.919 baris pada Mei 2016) menunjukkan perbedaan kinerja yang tajam antara kedua skenario:

- **Baseline:** `Train Mean` menghasilkan RMSE **87,90 Wh** (R² = -0,002), sedangkan `Persistence (lag 1)` menghasilkan RMSE **65,19 Wh** (MAE 26,05 Wh, R² = 0,449).
- **Skenario 1 (Tanpa FE):** Model terbaik adalah **Linear Regression** dengan RMSE **82,69 Wh**, MAE **41,40 Wh**, R² **0,1134**, dan MAPE **40,70%**. Hanya 5 dari 12 model machine learning yang melampaui baseline `Train Mean`, dan tidak ada satu model pun yang dapat mengalahkan baseline `Persistence (lag 1)`.
- **Skenario 2 (Dengan FE):** Model terbaik adalah **Random Forest** dengan RMSE **56,18 Wh**, MAE **22,40 Wh**, R² **0,5909**, dan MAPE **18,72%** (parameter terbaik Optuna: `n_estimators=300`, `max_depth=17`, `min_samples_leaf=9`, `max_features≈0,781`). Empat model lain menyusul ketat di bawah 56,70 Wh, yaitu **LightGBM** (56,50 Wh), **XGBoost** (56,54 Wh), **Extra Trees** (56,58 Wh), dan **Histogram GBM** (56,65 Wh). Seluruh 12 model machine learning berhasil mengalahkan `Persistence (lag 1)`, dan feature engineering menurunkan RMSE rata-rata sebesar **35,53%**.
- **Optuna:** pada Skenario 2, Optuna memperbaiki CV RMSE rata-rata sebesar **9,57%** dibanding parameter default (Trial 0) pada 11 model yang memiliki hyperparameter.

---

## Alur Kerja Eksperimen

Diagram berikut merangkum tahapan pipeline dari pemuatan data mentah sampai evaluasi akhir dan ekspor keluaran.

```mermaid
flowchart TD
    A["Dataset Mentah: energydata_complete.csv<br/>19.735 baris · interval 10 menit · 0 missing values"] --> B["Buang Warmup 24 Jam (144 baris)<br/>Split Kronologis Terkunci 80:20"]
    B --> C["Data Train (80%)<br/>15.672 baris · 12 Jan - 30 Apr 2016"]
    B --> D["Held-Out Test Set (20%)<br/>3.919 baris · 30 Apr - 27 Mei 2016<br/>Terkunci hingga evaluasi akhir"]

    C --> E["Train-Only EDA<br/>Distribusi log1p · Pola Temporal & ACF<br/>Seasonal Drift · Multikolinearitas & Noise Floor"]

    E --> F1["Skenario 1: Tanpa Feature Engineering<br/>27 fitur mentah"]
    E --> F2["Skenario 2: Dengan Feature Engineering<br/>31 fitur kausal & tahan drift"]

    F2 --> G["Uji Ablasi 4 Konfigurasi (A, B, C, D)<br/>5-Fold TimeSeriesSplit CV pada Train"]

    F1 --> H["Audit Anti-Leakage Otomatis (6 Pemeriksaan)<br/>Termasuk Uji Perturbasi +10.000"]
    G --> H

    H --> I["Pemodelan & Tuning 14 Model<br/>TransformedTargetRegressor(Pipeline)<br/>Optuna TPE (Trial 0 = Default) + 5-Fold TimeSeriesSplit (RMSE Wh)"]

    I --> J["Evaluasi Sekali Pakai pada Held-Out Test Set<br/>RMSE · MAE · R2 · MAPE"]
    D --> J

    J --> K["Analisis Lanjutan & Explainability<br/>Permutation Importance · SHAP (Beeswarm & Waterfall)<br/>Uji Sensitivitas Operasional Pure t-1"]
    K --> L["Ekspor Keluaran<br/>7 file CSV (termasuk log trial Optuna) · Grafik figures/14m_*.png · Arsip ZIP"]
```

---

## Struktur Repositori

```text
FP_ML_3/
├── FP_Energi_14Model_PerbandinganFE.ipynb   # Notebook utama
├── energydata_complete.csv                  # Dataset UCI Appliances Energy Prediction
├── requirements.txt                         # Daftar dependensi Python
├── README.md                                # Dokumentasi proyek
├── .gitignore                               # Aturan pengecualian file sementara
├── .gitattributes                           # Pengaturan normalisasi line ending & biner Git
├── presentasi/                              # Folder slide presentasi Kelompok 3
│   ├── Presentasi FP Machine Learning.pdf   # Slide presentasi final (21 halaman)
│   └── ProposalAwal_Kelompok3.pptx          # Slide proposal awal
├── DataCSV/                                 # Folder 7 file CSV hasil evaluasi, Optuna, & SHAP
└── figures/                                 # Folder 17 grafik output (14m_*.png)
```

---

## Dataset

Penelitian ini memakai dataset [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) dari UCI Machine Learning Repository. Data direkam dari sebuah rumah di Belgia pada **11 Januari sampai 27 Mei 2016** dengan interval pencatatan tepat setiap 10 menit. Jumlah total observasinya adalah **19.735 baris** dan 29 kolom tanpa missing values maupun duplikat.

| Kolom | Keterangan |
|---|---|
| `date` | Timestamp pencatatan dengan interval 10 menit |
| `Appliances` | **Target**: konsumsi energi peralatan rumah tangga (Wh) |
| `lights` | Konsumsi energi lampu (Wh) |
| `T1` sampai `T9`, `RH_1` sampai `RH_9` | Suhu (°C) dan kelembapan relatif (%) pada 9 ruangan atau area rumah |
| `T_out`, `RH_out`, `Press_mm_hg`, `Windspeed`, `Visibility`, `Tdewpoint` | Pengukuran dari stasiun cuaca terdekat |
| `rv1`, `rv2` | Dua variabel acak (*noise*) yang memang disertakan dalam dataset sebagai pembanding seleksi fitur |

---

## Daftar Model dan Akselerasi Komputasi

Sebanyak 14 model dievaluasi untuk melihat perilaku berbagai keluarga algoritma sebelum dan sesudah feature engineering diterapkan.

| Keluarga Algoritma | Model | Akselerasi di GPU Colab |
|---|---|---|
| Baseline (2) | `Train Mean`, `Persistence (lag 1)` | CPU |
| Linear & Polinomial (3) | `Linear Regression`, `Ridge`, `Polynomial Ridge (d=2)` | RAPIDS `cuML` (cadangan CPU) |
| Jarak & Kernel (2) | `KNN`, `SVR (RBF)` | RAPIDS `cuML` (cadangan CPU) |
| Single Tree (2) | `Decision Tree`, `Extra Tree` | CPU (`scikit-learn`) |
| Bagging Ensemble (2) | `Random Forest`, `Extra Trees` | RF: `cuML` (cadangan CPU) · ET: CPU multi-core |
| Gradient Boosting (3) | `Histogram GBM`, `LightGBM`, `XGBoost` | XGBoost: CUDA · LightGBM: GPU jika didukung · HistGBM: CPU |

Sebelum pelatihan dimulai, notebook mendeteksi ketersediaan GPU secara otomatis lalu menjalankan *smoke-test* pada setiap backend. Jika sebuah backend GPU tidak tersedia atau gagal dalam uji singkat itu, eksekusi akan dialihkan ke CPU tanpa menghentikan proses.

---

## Metodologi

### 1. Pembagian Data Kronologis Tanpa Kebocoran (*Data Leakage*)
Sebanyak **144 baris pertama** (24 jam, 11 Januari 17:00 sampai 12 Januari 16:50) dibuang pada kedua skenario karena dipakai sebagai periode *warmup* bagi fitur lag terpanjang (`lag_144`). Sisa data kemudian dipisahkan secara kronologis dengan rasio **80:20**:
- **Data train:** **15.672 baris** (12 Januari 17:00 sampai 30 April 12:50 2016).
- **Held-out test set:** **3.919 baris** (30 April 13:00 sampai 27 Mei 18:00 2016).

Seluruh analisis EDA, seleksi fitur, uji ablasi, dan hyperparameter tuning hanya memakai data train. Data test dikunci sejak awal dan baru dibuka satu kali pada tahap evaluasi akhir.

### 2. Exploratory Data Analysis (Khusus Data Train)
Pemeriksaan pada data train mengungkap empat karakteristik utama yang menjadi dasar perancangan fitur:
- **Distribusi target condong ke kanan (*right-skewed*):** rata-rata `Appliances` berada di 98,36 Wh dengan median 60,00 Wh dan nilai maksimum 1.080 Wh (*skewness* 3,32). Transformasi `log1p(Wh)` menurunkan *skewness* tersebut menjadi 1,15. Karena itu, seluruh model dilatih pada target skala `log1p`.
- **Pola diurnal dan autokorelasi:** heatmap jam dan hari serta grafik ACF menunjukkan siklus harian yang berulang. Autokorelasi tertinggi muncul pada lag jangka pendek dan lag 24 jam (`lag_144`).
- **Pergeseran kovariat musiman (*seasonal covariate shift*):** suhu luar `T_out` naik dari rata-rata 4,04 °C pada Januari menjadi 8,51 °C pada April, dan suhu dalam ruangan ikut meningkat. Sebaliknya, konsumsi `Appliances` tetap stabil di kisaran 96,66 sampai 100,95 Wh. Kondisi itu membuat suhu absolut kurang andal saat model memprediksi bulan Mei yang lebih hangat.
- **Multikolinearitas dan *noise floor*:** `rv1` dan `rv2` terbukti 100% identik pada data train dengan mutual information mendekati nol. Pasangan `T6` dan `T_out` pun memiliki korelasi Pearson sangat tinggi (`r = 0,9706`), sedangkan `Visibility` membawa sinyal prediktif paling lemah.

### 3. Feature Engineering (Skenario 2, 31 Fitur) dan Uji Ablasi
Berdasarkan temuan EDA tersebut, fitur `rv1`, `rv2`, `Visibility`, serta suhu absolut musiman (`T1` sampai `T9`, `T_out`, `Tdewpoint`) dibuang dan digantikan oleh 31 fitur yang tahan drift:

| Kelompok Fitur | Jumlah | Daftar Fitur |
|---|---|---|
| Waktu siklikal & kalender | 5 | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend` |
| Autoregresif target (`log1p`, kausal `shift >= 1`) | 13 | `log_lag_{1,2,3,6,18,144}`, `log_roll_mean_{3,6,18}`, `log_roll_std_{3,6}`, `log_ewm_6`, `log_diff_1_2` |
| Termal & kelembapan relatif serta delta 30 menit | 10 | `T_in_minus_out`, `RH_in_minus_out`, `T1_rel`, `T2_rel`, `T3_rel`, `RH1_rel`, `RH8_rel`, `T3_diff3`, `RH1_diff3`, `lights_log` |
| Cuaca rendah-drift | 3 | `RH_out`, `Press_mm_hg`, `Windspeed` |

Untuk memastikan setiap keputusan rekayasa fitur memang meningkatkan kinerja, dilakukan **uji ablasi** dengan 5-fold `TimeSeriesSplit` CV pada data train saja (RMSE dalam Wh):

| Konfigurasi Fitur | Jumlah Fitur | Ridge | SVR (RBF) | XGBoost | LightGBM |
|---|---:|---:|---:|---:|---:|
| A. Skenario 1 (27 Fitur Mentah) | 27 | 101,75 | 98,60 | 98,85 | 100,82 |
| B. FE Lama (Raw Lags + Suhu Absolut) | 39 | 82,53 | 74,56 | 69,07 | 68,52 |
| C. FE Baru + Suhu Absolut (41 Fitur) | 41 | 67,13 | 70,44 | 67,01 | 66,57 |
| **D. FE Final (31 Fitur Tahan Drift)** | **31** | **67,48** | **68,14** | **65,88** | **65,97** |

Membuang 10 fitur suhu absolut dari konfigurasi C ke D justru memperbaiki RMSE CV pada `SVR (RBF)`, `XGBoost`, dan `LightGBM` sekaligus memangkas jumlah fitur menjadi 31.

### 4. Audit Anti-Leakage Otomatis
Sebelum pelatihan berjalan, notebook mengeksekusi 6 pemeriksaan otomatis (*assertions*) yang seluruhnya lulus:
1. Split kronologis ketat dan kesamaan indeks antara Skenario 1 dan Skenario 2 (15.672 train dan 3.919 test).
2. Kolom target dan `date` tidak muncul di matriks fitur mana pun, dengan 0 nilai NaN.
3. **Uji perturbasi:** satu nilai target diubah sebesar +10.000 pada tengah data train maupun baris pertama test. Setelah itu, skrip memeriksa bahwa tidak ada satu pun fitur pada atau sebelum waktu tersebut yang ikut berubah (0,0 kebocoran masa depan).
4. Verifikasi numerik eksak untuk `log_lag_1`, `log_roll_mean_6`, dan `log_lag_144`.
5. Nilai `Persistence (lag 1)` pada baris pertama test cocok dengan `Appliances` terakhir pada data train.
6. Seluruh 5 fold `TimeSeriesSplit` bergerak maju dalam waktu dengan proses scaling terisolasi di dalam `Pipeline`.

### 5. Pemodelan dan Optimasi Hyperparameter dengan Optuna
Setiap model dibungkus di dalam `TransformedTargetRegressor(Pipeline(...))`. Pembungkusan itu memastikan transformasi target `log1p`/`expm1`, `StandardScaler`, dan `PolynomialFeatures` dihitung ulang secara terpisah pada tiap fold CV.

Hyperparameter dicari dengan **Optuna** (`TPESampler`, Bayesian Optimization) pada ruang pencarian kontinu, log-uniform, dan kategorikal. Fungsi objektifnya adalah rata-rata RMSE 5-fold `TimeSeriesSplit` pada skala Wh asli, dihitung hanya pada data train:
- **Trial 0 = parameter default** (`enqueue_trial`). Setiap studi Optuna mengevaluasi setelan default lebih dulu, sehingga perbandingan **Default vs Best Optuna vs Worst Trial** bisa dilihat langsung.
- **Anggaran trial per model:** `Linear Regression` 1 (tanpa hyperparameter), `Ridge`, `Polynomial Ridge (d=2)`, dan `KNN` 20, `Decision Tree`, `Extra Tree`, `LightGBM`, dan `XGBoost` 25, `Histogram GBM` 22, `Extra Trees` 15, `Random Forest` 12 (16 di GPU), dan `SVR (RBF)` 10 (16 di GPU). Anggaran ini bisa diperbesar lewat `OPTUNA_TRIAL_SCALE`.
- Model GPU mengevaluasi fold CV secara berurutan (`n_jobs=1`) agar tidak berebut memori CUDA, sedangkan model CPU memanfaatkan pemrosesan multi-core.

Bagian 5.3 notebook menyajikan tabel Default vs Best vs Worst, tabel 3 kombinasi terbaik untuk 5 model teratas, kurva konvergensi Optuna, grafik rentang sensitivitas, serta *hyperparameter importance* (fANOVA) dan *slice plot* untuk 4 model terbaik. Ringkasan untuk Skenario 2 (CV RMSE dalam Wh, data train saja):

| Model | Jumlah Trial | CV Default (Trial 0) | CV Best Optuna | Perbaikan |
|---|---:|---:|---:|---:|
| Random Forest | 12 | 65,71 | **64,41** | 1,97% |
| Extra Trees | 15 | 65,20 | 64,73 | 0,71% |
| Histogram GBM | 22 | 66,21 | 64,78 | 2,15% |
| LightGBM | 25 | 66,11 | 64,83 | 1,94% |
| XGBoost | 25 | 70,22 | 65,16 | 7,20% |
| Decision Tree | 25 | 101,64 | 66,72 | 34,36% |
| SVR (RBF) | 10 | 71,86 | 66,72 | 7,14% |
| Linear Regression | 1 | 67,31 | 67,31 | - |
| Ridge | 20 | 67,31 | 67,31 | 0,00% |
| Extra Tree | 25 | 97,85 | 68,45 | 30,04% |
| Polynomial Ridge (d=2) | 20 | 83,15 | 70,36 | 15,38% |
| KNN | 20 | 75,22 | 71,91 | 4,41% |

Tuning memberi dampak terbesar pada model pohon tunggal (`Decision Tree`, `Extra Tree`) yang *overfit* dengan setelan default. Pada model ensemble, parameter default sudah cukup baik, sehingga perbaikannya hanya sekitar 1–2%.

### 6. Evaluasi, Explainability, dan Uji Sensitivitas Operasional
Evaluasi pada data test memakai empat metrik: **RMSE, MAE, R², dan MAPE**. Notebook juga membandingkan akurasi terhadap waktu tuning serta konsistensi peringkat antara CV dan test. Untuk analisis interpretabilitas, kontribusi fitur diukur lewat **Permutation Importance** dan **SHAP (`TreeExplainer`)** pada model tree cepat dengan RMSE terdekat ke juara (**LightGBM**, 1.000 observasi test). Pada tahap terakhir, tiga model terbaik diuji dalam skenario **Pure `t-1`** yang me-lag seluruh sensor dan `lights` satu langkah agar mendekati kondisi prediksi operasional ketat.

---

## Hasil Evaluasi Lengkap (Held-Out Test Set)

Tabel berikut membandingkan kinerja seluruh 14 model pada data test (Mei 2016) sebelum dan sesudah penerapan feature engineering.

| Model | Keluarga | RMSE Tanpa FE (Wh) | RMSE Dengan FE (Wh) | Reduksi RMSE (%) | MAE Dengan FE (Wh) | R² Tanpa FE | R² Dengan FE |
|---|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** | Bagging Ensemble | 99,89 | **56,18** | **43,76%** | **22,40** | -0,294 | **0,591** |
| **LightGBM** | Gradient Boosting | 91,55 | **56,50** | 38,28% | 22,47 | -0,087 | 0,586 |
| **XGBoost** | Gradient Boosting | 98,21 | **56,54** | 42,43% | 22,56 | -0,251 | 0,586 |
| **Extra Trees** | Bagging Ensemble | 95,74 | **56,58** | 40,90% | 22,41 | -0,188 | 0,585 |
| **Histogram GBM** | Gradient Boosting | 87,88 | **56,65** | 35,53% | 22,59 | -0,001 | 0,584 |
| **SVR (RBF)** | Distance / Kernel | 84,10 | 57,32 | 31,84% | 22,61 | 0,083 | 0,574 |
| **Polynomial Ridge (d=2)** | Linear / Poly | 84,52 | 58,76 | 30,48% | 24,18 | 0,074 | 0,552 |
| **Ridge** | Linear / Poly | 83,10 | 59,31 | 28,63% | 23,96 | 0,105 | 0,544 |
| **Linear Regression** | Linear / Poly | **82,69** | 59,31 | 28,28% | 23,96 | **0,113** | 0,544 |
| **Decision Tree** | Single Tree | 91,82 | 59,33 | 35,39% | 24,25 | -0,093 | 0,544 |
| **Extra Tree** | Single Tree | 97,47 | 59,54 | 38,91% | 24,63 | -0,232 | 0,540 |
| **KNN** | Distance / Kernel | 88,12 | 59,95 | 31,97% | 24,75 | -0,007 | 0,534 |
| *Persistence (lag 1)* | *Baseline* | *65,19* | *65,19* | *-* | *26,05* | *0,449* | *0,449* |
| *Train Mean* | *Baseline* | *87,90* | *87,90* | *-* | *51,60* | *-0,002* | *-0,002* |

### Temuan Explainability dan Uji Sensitivitas Pure `t-1`
- **Fitur paling dominan:** *Permutation Importance* pada Random Forest (kenaikan RMSE +34,85 Wh jika diacak) dan rata-rata absolut SHAP pada LightGBM (`0,2330` pada skala `log1p`) sama-sama menempatkan `log_lag_1` sebagai prediktor terkuat. Fitur berpengaruh berikutnya adalah `log_diff_1_2`, `log_roll_mean_3`, `log_ewm_6`, `log_roll_mean_18`, `hour_sin`, `hour_cos`, dan `T3_diff3`.
- **Ketahanan pada skenario Pure `t-1`:** Ketika seluruh pembacaan sensor dan `lights` ikut digeser satu langkah ke belakang, kinerja tiga model teratas hampir tidak berubah:

| Model | RMSE Sensor `t` (Standar UCI) | RMSE Pure `t-1` (Ketat) | Selisih RMSE (Wh) | R² Pure `t-1` |
|---|---:|---:|---:|---:|
| Random Forest | 56,18 | 56,24 | +0,06 | 0,590 |
| LightGBM | 56,50 | 56,62 | +0,11 | 0,584 |
| XGBoost | 56,54 | 56,72 | +0,17 | 0,583 |

Selisih kecil di bawah 0,2 Wh itu menunjukkan bahwa akurasi model terutama ditopang oleh fitur riwayat kausal dan dinamika termal. Model tetap stabil tanpa harus bergantung pada pembacaan sensor pada waktu yang sama.

---

## Cara Menjalankan

### Google Colab (Disarankan)
1. Buka atau unggah [FP_Energi_14Model_PerbandinganFE.ipynb](FP_Energi_14Model_PerbandinganFE.ipynb) ke [Google Colab](https://colab.research.google.com/).
2. Masuk ke **Runtime → Change runtime type**, lalu pilih akselerator GPU (**T4**, L4, atau A100).
3. Unggah `energydata_complete.csv` ke `/content/` atau simpan di Google Drive (`MyDrive/` maupun `MyDrive/FP/`). Sel 0 juga menyediakan prompt unggah otomatis jika file belum ditemukan.
4. Jalankan **Runtime → Run all**. Paket yang belum tersedia (`lightgbm`, `xgboost`, `optuna`, `shap`, `cuml-cu12`) akan dipasang secara otomatis.
5. Pada sel terakhir, seluruh file CSV, log trial Optuna, dan grafik dikemas menjadi `hasil_FP_14model_Colab.zip` untuk diunduh.

### Lokal (Jupyter)
```bash
pip install -r requirements.txt
jupyter notebook FP_Energi_14Model_PerbandinganFE.ipynb
```
Pastikan `energydata_complete.csv` berada pada folder yang sama dengan notebook. Jika komputer tidak memiliki GPU NVIDIA, seluruh proses tetap berjalan di CPU, tetapi waktu tuning untuk `SVR (RBF)` dan `Random Forest` akan jauh lebih lama. Sebagai gambaran, tuning Optuna `Random Forest` di CPU memakan sekitar 20–24 menit per skenario.

> **Catatan versi:** Notebook membutuhkan `scikit-learn` versi **1.4 atau lebih baru** karena menggunakan fungsi `root_mean_squared_error`.

---

## Hasil Keluaran

Saat notebook dijalankan penuh, file keluaran berikut akan dihasilkan:

| File | Keterangan |
|---|---|
| `DataCSV/hasil_evaluasi_14model_tanpa_FE.csv` | Metrik evaluasi test set untuk 14 model pada Skenario 1 (tanpa FE) |
| `DataCSV/hasil_evaluasi_14model_dengan_FE.csv` | Metrik evaluasi test set untuk 14 model pada Skenario 2 (dengan FE) |
| `DataCSV/perbandingan_14model_FE_vs_NoFE.csv` | Perbandingan berdampingan serta persentase reduksi RMSE dari feature engineering |
| `DataCSV/optuna_ringkasan_default_vs_best.csv` | Ringkasan CV RMSE Default (Trial 0) vs Best Optuna vs Worst Trial beserta parameter terbaik semua model |
| `DataCSV/optuna_trials_tanpa_FE.csv` | Log lengkap seluruh trial Optuna pada Skenario 1 (tanpa FE) |
| `DataCSV/optuna_trials_dengan_FE.csv` | Log lengkap seluruh trial Optuna pada Skenario 2 (dengan FE) |
| `DataCSV/hasil_shap_importance.csv` | Rata-rata absolut, rata-rata bertanda, dan simpangan baku nilai SHAP per fitur (skala `log1p`) |
| `figures/14m_*.png` | Seluruh visualisasi EDA, uji ablasi, konvergensi dan sensitivitas Optuna, benchmark model, diagnostik residual, dan SHAP |
| `hasil_FP_14model_Colab.zip` | Arsip unduhan Google Colab yang membungkus seluruh CSV dan grafik di atas |

---

## Teknologi

Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost · Optuna · RAPIDS cuML · SHAP · Matplotlib · Seaborn · Google Colab (GPU)
