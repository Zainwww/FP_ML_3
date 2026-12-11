# Prediksi Konsumsi Energi Peralatan Rumah Tangga: Benchmark 14 Model (Tanpa vs Dengan Feature Engineering)

Repositori ini memuat Final Project Praktikum Machine Learning (Praktikum ML RKA) oleh **Kelompok 3**.

Proyek ini memprediksi konsumsi energi peralatan rumah tangga (`Appliances`, dalam satuan Wh) pada interval 10 menit. Prediksi memanfaatkan pembacaan sensor ruangan, data stasiun cuaca, serta riwayat konsumsi energi sebelumnya. Pengujian membandingkan **14 model** (2 model baseline dan 12 model machine learning dari 6 keluarga algoritma) dalam dua skenario eksperimen:

- **Skenario 1 (Tanpa Feature Engineering):** memakai 27 fitur mentah langsung dari dataset.
- **Skenario 2 (Dengan Feature Engineering):** memakai 31 fitur rekayasa yang kausal dan tahan terhadap pergeseran musiman (*seasonal drift*).

Kedua skenario memakai pembagian data train dan test kronologis yang identik. Perbandingan kinerjanya pun berlangsung adil.

---

## Ringkasan Hasil Utama

Seluruh eksperimen pada [FP_Energi_14Model_PerbandinganFE.ipynb](FP_Energi_14Model_PerbandinganFE.ipynb) dijalankan di Google Colab dengan GPU **Tesla T4** (15.360 MiB). Hasil evaluasi pada held-out test set (3.919 baris pada Mei 2016) menunjukkan perbedaan kinerja yang tajam antara kedua skenario:

- **Baseline:** `Train Mean` menghasilkan RMSE **87,90 Wh** (R² = -0,002), sedangkan `Persistence (lag 1)` menghasilkan RMSE **65,19 Wh** (MAE 26,05 Wh, R² = 0,449).
- **Skenario 1 (Tanpa FE):** Model terbaik adalah **Ridge** dengan RMSE **83,24 Wh**, MAE **42,25 Wh**, R² **0,1017**, dan MAPE **42,35%**. Hanya 3 dari 12 model machine learning yang melampaui baseline `Train Mean`. Belum ada satu model pun yang dapat mengalahkan baseline `Persistence (lag 1)`.
- **Skenario 2 (Dengan FE):** Model terbaik adalah **Random Forest** dengan RMSE **55,96 Wh**, MAE **22,78 Wh**, R² **0,5940**, dan MAPE **19,20%** (`max_depth=16`, `max_features=0.7`, `min_samples_leaf=5`). Empat model lain menyusul ketat di bawah 56,50 Wh, yaitu **Histogram GBM** (56,15 Wh), **Extra Trees** (56,29 Wh), **XGBoost** (56,44 Wh), dan **LightGBM** (56,47 Wh). Seluruh 12 model machine learning berhasil mengalahkan `Persistence (lag 1)` dengan rata-rata penurunan RMSE sebesar **36,58%**.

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

    H --> I["Pemodelan & Tuning 14 Model<br/>TransformedTargetRegressor(Pipeline)<br/>GridSearchCV + 5-Fold TimeSeriesSplit (RMSE Wh)"]

    I --> J["Evaluasi Sekali Pakai pada Held-Out Test Set<br/>RMSE · MAE · R2 · MAPE"]
    D --> J

    J --> K["Analisis Lanjutan & Explainability<br/>Permutation Importance · SHAP (Beeswarm & Waterfall)<br/>Uji Sensitivitas Operasional Pure t-1"]
    K --> L["Ekspor Keluaran<br/>4 file CSV · Grafik figures/14m_*.png · Arsip ZIP"]
```

---

## Struktur Repositori

```text
FP_ML_3/
├── FP_Energi_14Model_PerbandinganFE.ipynb   # Notebook utama
├── energydata_complete.csv                  # Dataset UCI Appliances Energy Prediction
├── ProposalAwal_Kelompok3.pptx              # Slide presentasi Kelompok 3
├── requirements.txt                         # Daftar dependensi Python
├── README.md                                # Dokumentasi proyek
├── .gitignore                               # Aturan pengecualian file sementara
├── .gitattributes                           # Pengaturan normalisasi line ending Git
├── figures/                                 # Folder penyimpanan grafik output
└── results/                                 # Folder penyimpanan file CSV hasil evaluasi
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
| A. Skenario 1 (27 Fitur Mentah) | 27 | 101,75 | 98,60 | 98,78 | 100,79 |
| B. FE Lama (Raw Lags + Suhu Absolut) | 39 | 82,53 | 74,56 | 68,84 | 68,51 |
| C. FE Baru + Suhu Absolut (41 Fitur) | 41 | 67,13 | 70,44 | 67,54 | 66,38 |
| **D. FE Final (31 Fitur Tahan Drift)** | **31** | **67,48** | **68,14** | **65,80** | **65,85** |

Membuang 10 fitur suhu absolut dari konfigurasi C ke D justru memperbaiki RMSE CV pada `SVR (RBF)`, `XGBoost`, dan `LightGBM` sekaligus memangkas jumlah fitur menjadi 31.

### 4. Audit Anti-Leakage Otomatis
Sebelum pelatihan berjalan, notebook mengeksekusi 6 pemeriksaan otomatis (*assertions*) yang seluruhnya lulus:
1. Split kronologis ketat dan kesamaan indeks antara Skenario 1 dan Skenario 2 (15.672 train dan 3.919 test).
2. Kolom target dan `date` tidak muncul di matriks fitur mana pun, dengan 0 nilai NaN.
3. **Uji perturbasi:** satu nilai target diubah sebesar +10.000 pada tengah data train maupun baris pertama test. Setelah itu, skrip memeriksa bahwa tidak ada satu pun fitur pada atau sebelum waktu tersebut yang ikut berubah (0,0 kebocoran masa depan).
4. Verifikasi numerik eksak untuk `log_lag_1`, `log_roll_mean_6`, dan `log_lag_144`.
5. Nilai `Persistence (lag 1)` pada baris pertama test cocok dengan `Appliances` terakhir pada data train.
6. Seluruh 5 fold `TimeSeriesSplit` bergerak maju dalam waktu dengan proses scaling terisolasi di dalam `Pipeline`.

### 5. Pemodelan dan Hyperparameter Tuning
Setiap model dibungkus di dalam `TransformedTargetRegressor(Pipeline(...))`. Pembungkusan itu memastikan transformasi target `log1p`/`expm1`, `StandardScaler`, dan `PolynomialFeatures` dihitung ulang secara terpisah pada tiap fold CV. Pencarian hyperparameter memakai `GridSearchCV` dengan 5-fold `TimeSeriesSplit` yang langsung mengoptimalkan RMSE pada skala Wh asli. Untuk menjaga stabilitas memori CUDA, model berbasis GPU dijalankan dengan `n_jobs=1`, sedangkan model CPU memanfaatkan pemrosesan multi-core.

### 6. Evaluasi, Explainability, dan Uji Sensitivitas Operasional
Evaluasi pada data test memakai empat metrik: **RMSE, MAE, R², dan MAPE**. Notebook juga membandingkan akurasi terhadap waktu tuning serta konsistensi peringkat antara CV dan test. Untuk analisis interpretabilitas, kontribusi fitur diukur lewat **Permutation Importance** dan **SHAP (`TreeExplainer`)** pada model tree cepat (**Histogram GBM**, 1.000 observasi test). Pada tahap terakhir, tiga model terbaik diuji dalam skenario **Pure `t-1`** yang me-lag seluruh sensor dan `lights` satu langkah agar mendekati kondisi prediksi operasional ketat.

---

## Hasil Evaluasi Lengkap (Held-Out Test Set)

Tabel berikut membandingkan kinerja seluruh 14 model pada data test (Mei 2016) sebelum dan sesudah penerapan feature engineering.

| Model | Keluarga | RMSE Tanpa FE (Wh) | RMSE Dengan FE (Wh) | Reduksi RMSE (%) | MAE Dengan FE (Wh) | R² Tanpa FE | R² Dengan FE |
|---|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** | Bagging Ensemble | 96,42 | **55,96** | 41,97% | 22,78 | -0,205 | **0,594** |
| **Histogram GBM** | Gradient Boosting | 95,98 | **56,15** | 41,50% | **22,30** | -0,194 | 0,591 |
| **Extra Trees** | Bagging Ensemble | 95,19 | **56,29** | 40,87% | 22,54 | -0,175 | 0,589 |
| **XGBoost** | Gradient Boosting | 103,15 | **56,44** | **45,28%** | 22,39 | -0,379 | 0,587 |
| **LightGBM** | Gradient Boosting | 97,58 | **56,47** | 42,14% | 22,49 | -0,235 | 0,587 |
| **SVR (RBF)** | Distance / Kernel | 94,69 | 57,11 | 39,69% | 22,48 | -0,163 | 0,577 |
| **Polynomial Ridge (d=2)** | Linear / Poly | 84,52 | 58,84 | 30,38% | 24,21 | 0,074 | 0,551 |
| **Ridge** | Linear / Poly | **83,24** | 59,31 | 28,75% | 23,96 | **0,102** | 0,544 |
| **Decision Tree** | Single Tree | 91,70 | 59,67 | 34,93% | 24,04 | -0,090 | 0,538 |
| **Linear Regression** | Linear / Poly | 83,89 | 59,92 | 28,58% | 24,00 | 0,088 | 0,535 |
| **KNN** | Distance / Kernel | 88,85 | 61,05 | 31,29% | 25,39 | -0,024 | 0,517 |
| **Extra Tree** | Single Tree | 91,94 | 61,06 | 33,58% | 25,08 | -0,096 | 0,517 |
| *Persistence (lag 1)* | *Baseline* | *65,19* | *65,19* | *-* | *26,05* | *0,449* | *0,449* |
| *Train Mean* | *Baseline* | *87,90* | *87,90* | *-* | *51,60* | *-0,002* | *-0,002* |

### Temuan Explainability dan Uji Sensitivitas Pure `t-1`
- **Fitur paling dominan:** *Permutation Importance* (kenaikan RMSE +33,30 Wh jika diacak) dan rata-rata absolut SHAP (`0,3086` pada skala `log1p`) sama-sama menempatkan `log_lag_1` sebagai prediktor terkuat. Fitur berpengaruh berikutnya adalah `log_diff_1_2`, `log_ewm_6`, `log_roll_mean_3`, `hour_cos`, `hour_sin`, dan `T3_diff3`.
- **Ketahanan pada skenario Pure `t-1`:** Ketika seluruh pembacaan sensor dan `lights` ikut digeser satu langkah ke belakang, kinerja tiga model teratas hampir tidak berubah:

| Model | RMSE Sensor `t` (Standar UCI) | RMSE Pure `t-1` (Ketat) | Selisih RMSE (Wh) | R² Pure `t-1` |
|---|---:|---:|---:|---:|
| Random Forest | 55,96 | 56,01 | +0,05 | 0,593 |
| Histogram GBM | 56,15 | 56,60 | +0,45 | 0,585 |
| Extra Trees | 56,29 | 56,30 | +0,02 | 0,589 |

Selisih kecil di bawah 0,5 Wh itu menunjukkan bahwa akurasi model terutama ditopang oleh fitur riwayat kausal dan dinamika termal. Model tetap stabil tanpa harus bergantung pada pembacaan sensor pada waktu yang sama.

---

## Cara Menjalankan

### Google Colab (Disarankan)
1. Buka atau unggah [FP_Energi_14Model_PerbandinganFE.ipynb](FP_Energi_14Model_PerbandinganFE.ipynb) ke [Google Colab](https://colab.research.google.com/).
2. Masuk ke **Runtime → Change runtime type**, lalu pilih akselerator GPU (**T4**, L4, atau A100).
3. Unggah `energydata_complete.csv` ke `/content/` atau simpan di Google Drive (`MyDrive/` maupun `MyDrive/FP/`). Sel 0 juga menyediakan prompt unggah otomatis jika file belum ditemukan.
4. Jalankan **Runtime → Run all**. Paket yang belum tersedia (`lightgbm`, `xgboost`, `shap`, `cuml-cu12`) akan dipasang secara otomatis.
5. Pada sel terakhir, seluruh file CSV dan grafik dikemas menjadi `hasil_FP_14model_Colab.zip` untuk diunduh.

### Lokal (Jupyter)
```bash
pip install -r requirements.txt
jupyter notebook FP_Energi_14Model_PerbandinganFE.ipynb
```
Pastikan `energydata_complete.csv` berada pada folder yang sama dengan notebook. Jika komputer tidak memiliki GPU NVIDIA, seluruh proses tetap berjalan di CPU, tetapi waktu tuning untuk `SVR (RBF)` dan `Random Forest` akan jauh lebih lama.

> **Catatan versi:** Notebook membutuhkan `scikit-learn` versi **1.4 atau lebih baru** karena menggunakan fungsi `root_mean_squared_error`.

---

## Hasil Keluaran

Saat notebook dijalankan penuh, file keluaran berikut akan dihasilkan:

| File | Keterangan |
|---|---|
| `hasil_evaluasi_14model_tanpa_FE.csv` | Metrik evaluasi test set untuk 14 model pada Skenario 1 (tanpa FE) |
| `hasil_evaluasi_14model_dengan_FE.csv` | Metrik evaluasi test set untuk 14 model pada Skenario 2 (dengan FE) |
| `perbandingan_14model_FE_vs_NoFE.csv` | Perbandingan berdampingan serta persentase reduksi RMSE dari feature engineering |
| `hasil_shap_importance.csv` | Rata-rata absolut, rata-rata bertanda, dan simpangan baku nilai SHAP per fitur (skala `log1p`) |
| `figures/14m_*.png` | Seluruh visualisasi EDA, uji ablasi, benchmark model, diagnostik residual, dan SHAP |
| `hasil_FP_14model_Colab.zip` | Arsip unduhan Google Colab yang membungkus seluruh CSV dan grafik di atas |

---

## Teknologi

Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost · RAPIDS cuML · SHAP · Matplotlib · Seaborn · Google Colab (GPU)
