# Prediksi Keinginan Pindah Kerja Peserta Pelatihan

Proyek Ujian Akhir Semester (UAS) Bengkel Koding peminatan Data Science, Fakultas Teknologi Cerdas, Universitas Dian Nuswantoro (UDINUS). Proyek ini membangun pipeline machine learning untuk memprediksi potensi keinginan pindah kerja (*job hopping*) peserta pelatihan data science dan mendeploy model terbaiknya ke aplikasi web interaktif Streamlit.

- **Nama:** Alfaturachman Maulana Pahlevi
- **NIM:** A11.2025.16609
- **Program Studi:** S1 Teknik Informatika, UDINUS
- **Dataset:** [Kaggle - Prediksi Pindah Kerja](https://www.kaggle.com/datasets/muhaldo/prediksi-pindah-kerja) (`25.000` baris, `27` kolom)

## Ringkasan Masalah & Pendekatan

Perusahaan penyelenggara pelatihan Data Science ingin merekrut peserta terbaik setelah program selesai. Sekitar `25%` peserta sebenarnya sedang mencari pekerjaan di tempat lain, sehingga biaya pelatihan dan waktu rekrutmen bisa terbuang jika tidak terdeteksi sejak awal.

Alur pengerjaan pada [uas_data_science.ipynb](uas_data_science.ipynb) mencakup enam tahap utama:

1. **Exploratory Data Analysis (EDA)** untuk memeriksa struktur 27 kolom, distribusi target (`3:1`), nilai kosong (`16` kolom), masalah kualitas data, serta korelasi dan multikolinearitas fitur numerik.
2. **Skenario 1 (Direct Modeling)** melatih 3 kategori model langsung pada data mentah (`25.000 x 26`) sebagai pembanding awal.
3. **Skenario 2 (Preprocessing Anti-Leakage + SMOTE)** membersihkan data menjadi `19.158` baris unik dan `19` fitur aktif, lalu mengunci imputasi, `StandardScaler`, `OneHotEncoder`, dan `SMOTE` di dalam `ImbPipeline` khusus data train (`15.326` train, `3.832` test).
4. **Skenario 3 (Hyperparameter Tuning)** mengoptimasi ketiga model memakai `5-Fold StratifiedKFold` dengan metrik `scoring='f1'` (`GridSearchCV` untuk Logistic Regression, `RandomizedSearchCV` untuk Random Forest dan Voting).
5. **Evaluasi 9 Model & Interpretasi** membandingkan seluruh eksperimen, memilih model terbaik secara teknis dan bisnis, serta menganalisis *Feature Importance*.
6. **Deployment Streamlit** menyimpan `SkPipeline` terlatih tanpa SMOTE (`6.34 MB`) dan mengintegrasikannya ke [website/app.py](website/app.py).

## Ringkasan Pembersihan Data

- **Duplikasi tersembunyi:** menghapus `5.842` baris kembar di luar `id_peserta`, menyisakan `19.158` peserta unik.
- **Penghapusan 7 kolom:** `id_peserta`, `sudah_ajukan_resign` (*data leakage*), `tanggal_daftar`, `kode_departemen_asal`, `kegiatan_ekstrakurikuler`, `sumber_info`, dan `kode_kota`.
- **Perbaikan format & teks:** mengembalikan `1.935` nilai `'Oct-49'` menjadi `'10-49'`, mengubah `1.125` sel teks kosong tersamar (`'-'`, `'?'`, `'tidak diisi'`) menjadi `NaN`, menyeragamkan huruf besar/kecil, serta mengonversi `lama_pengalaman_thn` dan `jeda_pindah_kerja_thn` ke tipe numerik.
- **Nilai kosong & outlier:** `263` sel angka di luar batas wajar (`indeks_pembangunan_kota > 1.0`, `jam_pelatihan < 0` atau `> 500`, `skor_tes_awal > 100`) diubah ke `NaN` tanpa membuang baris. Di dalam `Pipeline`, fitur numerik kosong diisi **median data train** dan fitur kategorikal kosong diberi label **`'Tidak Diketahui'`** agar sinyal peserta yang mengosongkan info perusahaan tetap terbaca.

## Hasil Evaluasi 9 Model

| Skenario | Kategori Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Direct Modeling (Raw)** | Logistic Regression | 80.38% | 70.86% | 36.87% | 48.50% |
| *(25.000 baris, kotor, duplikat, bocor)* | Random Forest | 94.58% | 91.33% | 86.59% | 88.90% |
| | Voting (LR + KNN + DT) | 87.94% | 87.10% | 60.89% | 71.68% |
| **2. Preprocessing + SMOTE** | Logistic Regression | 81.45% | 59.71% | 78.53% | 67.84% |
| *(19.158 baris unik, bersih, anti-leakage)* | Random Forest | 85.62% | 72.65% | 67.85% | 70.17% |
| | Voting (LR + KNN + DT) | 81.89% | 61.52% | 72.98% | 66.76% |
| **3. Preprocessing + Tuning** | Logistic Regression | 81.32% | 59.48% | 78.53% | 67.69% |
| *(19.158 baris unik, 5-Fold CV)* | **Random Forest (Terpilih)** | **85.31%** | **69.68%** | **72.67%** | **71.14%** |
| | Voting (LR + KNN + DT) | 82.78% | 62.06% | 79.48% | 69.70% |

Skor tinggi Random Forest pada Skenario 1 (`94.58%`) tidak dipilih karena berasal dari kebocoran kolom `sudah_ajukan_resign` dan data duplikat. Pada data bersih bebas bocoran, **Tuned Random Forest** (`n_estimators=200`, `max_depth=12`, `min_samples_split=2`, `min_samples_leaf=2`) menjadi model terbaik dengan F1-Score tertinggi (`71.14%`), menyeimbangkan deteksi peserta berisiko pindah (*Recall* `72.67%`) dan ketepatan prediksi (*Precision* `69.68%`).

### Lima Faktor Penentu Utama (*Feature Importance*)

1. `akses_lamaran_linkedin_Tidak Pernah` (`13.87%`)
2. `akses_lamaran_linkedin_Sering` (`13.21%`)
3. `skor_kepuasan_kerja` (`12.78%`)
4. `indeks_pembangunan_kota` (`12.12%`)
5. `persentase_kenaikan_gaji` (`6.01%`)

## Struktur Repositori

```text
.
├── uas_data_science.ipynb                 Notebook eksperimen lengkap (Tahap 1 sampai 5)
├── README.md                              Dokumentasi utama repositori
└── website/
    ├── .streamlit/
    │   └── config.toml                    Konfigurasi tema aplikasi Streamlit
    ├── models/
    │   ├── best_model_pipeline.joblib     Pipeline preprocessing + Tuned Random Forest (6.34 MB)
    │   └── model_metadata.joblib          Metadata dropdown UI, tabel 9 model, dan Feature Importance
    ├── app.py                             Aplikasi web interaktif Streamlit (3 tab utama)
    ├── README.md                          Panduan khusus folder aplikasi Streamlit
    └── requirements.txt                   Dependensi Python (scikit-learn==1.7.2)
```

## Menjalankan Aplikasi Secara Lokal

Pastikan Python 3.10 atau lebih baru sudah terpasang, lalu jalankan perintah berikut dari root repositori:

```bash
cd website
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi dapat diakses melalui `http://localhost:8501`.

## Deployment di Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io) dan hubungkan ke repositori `Alfaturachman/uas-bengkod-data-science`.
2. Pilih branch `main` dan arahkan **Main file path** ke `website/app.py`.
3. Dependensi akan terpasang otomatis dari `website/requirements.txt` dan model dimuat langsung dari `website/models/`.
