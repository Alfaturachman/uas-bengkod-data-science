# Website Prediksi Keinginan Pindah Kerja (Streamlit)

Folder mandiri berisi aplikasi web interaktif Streamlit beserta model terlatih untuk proyek UAS Bengkel Koding Data Science (Alfaturachman Maulana Pahlevi, NIM `A11.2025.16609`).

## Isi Folder

- **`app.py`**  
  Aplikasi web interaktif Streamlit dengan 3 tab utama:
  1. **Prediksi Peserta:** tombol preset uji cepat (`Simulasi Risiko Pindah`, `Simulasi Cenderung Bertahan`, `Reset Default`), form 19 fitur aktif, dan hasil prediksi beserta probabilitasnya.
  2. **Evaluasi 9 Model:** ringkasan perbandingan performa 9 eksperimen yang dibaca langsung dari `models/model_metadata.joblib`.
  3. **Faktor Penentu & Informasi Fitur:** visualisasi Top 10 *Feature Importance* dari Tuned Random Forest dan penjelasan arti fitur.

- **`models/best_model_pipeline.joblib`** (`6.34 MB`)  
  Pipeline `SkPipeline` terkompresi (`fitted_prep` + `Tuned Random Forest` tanpa `SMOTE`) hasil ekspor dari `../uas_data_science.ipynb`.

- **`models/model_metadata.joblib`**  
  Metadata antarmuka berisi pilihan kategori dropdown, daftar fitur, tabel evaluasi 9 model, dan Top 10 *Feature Importance*.

- **`requirements.txt`**  
  Daftar library Python yang dibutuhkan (termasuk `scikit-learn==1.7.2` agar cocok dengan versi serialisasi `.joblib`).

- **`.streamlit/config.toml`**  
  Konfigurasi tema terang (*Light Theme*) aplikasi Streamlit.

## Cara Menjalankan Secara Lokal

Jalankan perintah berikut dari dalam folder `uas/website/`:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Setelah aktif, buka `http://localhost:8501` di browser.

## Deployment ke Streamlit Community Cloud

1. Unggah proyek ke repositori GitHub publik (pastikan seluruh isi folder `website/` termasuk `models/`, `.streamlit/`, `app.py`, dan `requirements.txt` ikut terunggah).
2. Masuk ke [share.streamlit.io](https://share.streamlit.io) lalu pilih **Create app**.
3. Arahkan **Main file path** ke `website/app.py` (atau `app.py` jika root repositori adalah isi folder `website/`), lalu klik **Deploy**.
