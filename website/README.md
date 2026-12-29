# Aplikasi Web Prediksi Keinginan Pindah Kerja (Streamlit)

Aplikasi web interaktif untuk proyek UAS Bengkel Koding Data Science (Alfaturachman Maulana Pahlevi, NIM `A11.2025.16609`).

## Struktur Folder

- `app.py` - Aplikasi Streamlit 2 kolom dengan 3 tab:
  1. **Prediksi Peserta:** form 19 fitur, tombol preset simulasi, tombol `Jalankan Prediksi`, `Reset Default`, hasil probabilitas, analisis faktor paling berpengaruh per peserta, simulasi *what-if*, dan rekomendasi HRD.
  2. **Evaluasi 9 Model:** tabel dan grafik perbandingan 9 eksperimen dari `models/model_metadata.joblib`.
  3. **Faktor Penentu & Informasi Fitur:** grafik Top 10 *Feature Importance* dan daftar spesifikasi 19 fitur aktif.
- `models/best_model_pipeline.joblib` - Pipeline `SkPipeline` terkompresi (`fitted_prep` + `Tuned Random Forest` tanpa `SMOTE`, `6.34 MB`).
- `models/model_metadata.joblib` - Pilihan dropdown UI, tabel evaluasi 9 model, dan Top 10 *Feature Importance*.
- `assets/` - Logo UDINUS dan Bengkel Koding untuk header aplikasi.
- `requirements.txt` - Dependensi Python dengan versi `scikit-learn==1.7.2`.
- `.streamlit/config.toml` - Pengaturan tema terang Streamlit.

## Menjalankan Secara Lokal

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi berjalan di `http://localhost:8501`.

## Deployment di Streamlit Community Cloud

1. Hubungkan repositori `Alfaturachman/uas-bengkod-data-science` di [share.streamlit.io](https://share.streamlit.io).
2. Pilih branch `main` dan arahkan **Main file path** ke `website/app.py`.
3. Klik **Deploy**.
