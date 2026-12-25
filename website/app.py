import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN (APPLE HIG LIGHT THEME)
# ==============================================================================
st.set_page_config(
    page_title="Prediksi Retensi Talenta Data Science",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS berprinsip Apple Human Interface Guidelines:
# Flat, borderless soft gray panels, zero drop shadows, clean typography, single accent blue.
st.markdown("""
<style>
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "Segoe UI", sans-serif;
        color: #1D1D1F;
        background-color: #FBFBFD;
    }

    header[data-testid="stHeader"] {
        background-color: rgba(251, 251, 253, 0.85);
        backdrop-filter: blur(12px);
    }

    .block-container {
        padding-top: 4.5rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    /* Header & Tipografi */
    .eyebrow-text {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #0071E3;
        margin-bottom: 0.3rem;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.15;
        color: #1D1D1F;
        margin-bottom: 0.4rem;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        color: #6E6E73;
        line-height: 1.45;
        margin-bottom: 1.2rem;
    }
    .student-pill {
        display: inline-block;
        background-color: #F5F5F7;
        color: #1D1D1F;
        padding: 0.45rem 1rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 500;
        margin-bottom: 1.4rem;
    }

    /* Apple Soft Panels (Zero Shadow, Minimalist) */
    .apple-card {
        background-color: #F5F5F7;
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 1rem;
        border: none;
        box-shadow: none;
    }
    .card-kicker {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #6E6E73;
        margin-bottom: 0.25rem;
    }
    .card-value {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #1D1D1F;
    }
    .card-sub {
        font-size: 0.84rem;
        color: #6E6E73;
        margin-top: 0.2rem;
    }

    /* Section Headers di dalam Form */
    .section-label {
        font-size: 0.95rem;
        font-weight: 700;
        color: #1D1D1F;
        padding-bottom: 0.4rem;
        margin-top: 0.4rem;
        margin-bottom: 0.8rem;
        border-bottom: 1px solid #E5E5EA;
    }

    /* Result Banner */
    .result-stay {
        background-color: #EDF7F1;
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid #C8E6D4;
    }
    .result-leave {
        background-color: #FDEDEC;
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid #F5C6CB;
    }
    .result-title-stay {
        font-size: 1.4rem;
        font-weight: 700;
        color: #1D8348;
        margin-bottom: 0.35rem;
    }
    .result-title-leave {
        font-size: 1.4rem;
        font-weight: 700;
        color: #C0392B;
        margin-bottom: 0.35rem;
    }

    /* Button Styling (Apple Pill / Rounded Rectangle) */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        border: none;
        box-shadow: none;
        transition: background-color 0.2s ease;
    }
    .stButton > button[kind="primary"] {
        background-color: #0071E3;
        color: #FFFFFF;
        padding: 0.65rem 1.4rem;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #005BB5;
        color: #FFFFFF;
    }
    .stButton > button[kind="secondary"] {
        background-color: #F5F5F7;
        color: #1D1D1F;
    }
    .stButton > button[kind="secondary"]:hover {
        background-color: #E8E8ED;
        color: #1D1D1F;
    }

    /* Tabs Cleanup */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #E5E5EA;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
        color: #6E6E73;
    }
    .stTabs [aria-selected="true"] {
        color: #0071E3;
        border-bottom-color: #0071E3;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# PEMUATAN MODEL & METADATA (CACHED)
# ==============================================================================
@st.cache_resource
def load_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_candidates = [
        os.path.join(base_dir, 'models', 'best_model_pipeline.joblib'),
        os.path.join(base_dir, '..', 'models', 'best_model_pipeline.joblib'),
        'website/models/best_model_pipeline.joblib',
        'models/best_model_pipeline.joblib',
        'uas/website/models/best_model_pipeline.joblib'
    ]
    meta_candidates = [
        os.path.join(base_dir, 'models', 'model_metadata.joblib'),
        os.path.join(base_dir, '..', 'models', 'model_metadata.joblib'),
        'website/models/model_metadata.joblib',
        'models/model_metadata.joblib',
        'uas/website/models/model_metadata.joblib'
    ]
    model_path = next((p for p in model_candidates if os.path.exists(p)), None)
    meta_path = next((p for p in meta_candidates if os.path.exists(p)), None)
    if not model_path or not meta_path:
        raise FileNotFoundError("File model atau metadata tidak ditemukan di folder models/.")
    return joblib.load(model_path), joblib.load(meta_path)


try:
    model_pipeline, metadata = load_artifacts()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()


# ==============================================================================
# PROFIL PRESET UNTUK SIMULASI PENGUJIAN CEPAT
# ==============================================================================
PRESETS = {
    'default': {
        'jenis_kelamin': 'Laki-laki',
        'pendidikan': 'S1',
        'jurusan': 'STEM',
        'status_kuliah': 'Tidak kuliah',
        'indeks_pembangunan_kota': 0.85,
        'pengalaman_relevan': 'Ada',
        'lama_pengalaman_thn': 5.0,
        'jeda_pindah_kerja_thn': 1.0,
        'ukuran_perusahaan': '50-99',
        'tipe_perusahaan': 'Swasta (PT)',
        'jam_pelatihan': 50.0,
        'skor_tes_awal': 68.0,
        'jumlah_modul_selesai': 8,
        'sertifikasi_it': 'Data Science Bootcamp',
        'skor_kepuasan_kerja': 70.0,
        'persentase_kenaikan_gaji': 10.0,
        'estimasi_gaji_bulanan_juta': 18.0,
        'jarak_rumah_ke_kantor_km': 15.0,
        'akses_lamaran_linkedin': 'Tidak Pernah'
    },
    'high_risk': {
        'jenis_kelamin': 'Laki-laki',
        'pendidikan': 'S1',
        'jurusan': 'STEM',
        'status_kuliah': 'Tidak kuliah',
        'indeks_pembangunan_kota': 0.62,
        'pengalaman_relevan': 'Tidak ada',
        'lama_pengalaman_thn': 2.0,
        'jeda_pindah_kerja_thn': 1.0,
        'ukuran_perusahaan': 'Tidak Diketahui',
        'tipe_perusahaan': 'Tidak Diketahui',
        'jam_pelatihan': 36.0,
        'skor_tes_awal': 74.0,
        'jumlah_modul_selesai': 6,
        'sertifikasi_it': 'Data Science Bootcamp',
        'skor_kepuasan_kerja': 38.0,
        'persentase_kenaikan_gaji': 2.5,
        'estimasi_gaji_bulanan_juta': 7.5,
        'jarak_rumah_ke_kantor_km': 42.0,
        'akses_lamaran_linkedin': 'Sering'
    },
    'low_risk': {
        'jenis_kelamin': 'Perempuan',
        'pendidikan': 'S2',
        'jurusan': 'STEM',
        'status_kuliah': 'Tidak kuliah',
        'indeks_pembangunan_kota': 0.92,
        'pengalaman_relevan': 'Ada',
        'lama_pengalaman_thn': 9.0,
        'jeda_pindah_kerja_thn': 4.0,
        'ukuran_perusahaan': '1000-4999',
        'tipe_perusahaan': 'Swasta (PT)',
        'jam_pelatihan': 84.0,
        'skor_tes_awal': 82.0,
        'jumlah_modul_selesai': 12,
        'sertifikasi_it': 'Tidak Ada',
        'skor_kepuasan_kerja': 85.0,
        'persentase_kenaikan_gaji': 16.5,
        'estimasi_gaji_bulanan_juta': 29.0,
        'jarak_rumah_ke_kantor_km': 8.0,
        'akses_lamaran_linkedin': 'Tidak Pernah'
    }
}

for k, v in PRESETS['default'].items():
    if f"input_{k}" not in st.session_state:
        st.session_state[f"input_{k}"] = v


def apply_preset(key):
    for k, v in PRESETS[key].items():
        st.session_state[f"input_{k}"] = v


# ==============================================================================
# HEADER APLIKASI
# ==============================================================================
st.markdown('<div class="eyebrow-text">UAS Bengkel Koding Data Science | UDINUS</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Prediksi Keinginan Pindah Kerja Peserta Pelatihan</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Sistem pendukung keputusan rekrutmen berbasis Random Forest teroptimasi untuk memetakan potensi perpindahan kerja calon talenta Data Science.</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="student-pill">Alfaturachman Maulana Pahlevi &nbsp;|&nbsp; A11.2025.16609 &nbsp;|&nbsp; Tuned Random Forest Pipeline</div>',
    unsafe_allow_html=True
)


# ==============================================================================
# TABS NAVIGASI UTAMA
# ==============================================================================
tab_prediksi, tab_evaluasi, tab_fitur = st.tabs([
    "Prediksi Peserta",
    "Evaluasi 9 Model",
    "Faktor Penentu & Informasi Fitur"
])


# ==============================================================================
# TAB 1: FORM INPUT & PREDIKSI
# ==============================================================================
with tab_prediksi:
    # Baris tombol preset uji cepat
    col_p1, col_p2, col_p3, col_spacer = st.columns([1.3, 1.4, 0.9, 1.8])
    with col_p1:
        st.button("Simulasi Risiko Pindah", on_click=apply_preset, args=('high_risk',), width="stretch")
    with col_p2:
        st.button("Simulasi Cenderung Bertahan", on_click=apply_preset, args=('low_risk',), width="stretch")
    with col_p3:
        st.button("Reset Default", on_click=apply_preset, args=('default',), width="stretch")

    st.write("")

    # Daftar pilihan kategori (menambahkan 'Tidak Diketahui' untuk fitur yang wajar kosong saat belum bekerja)
    choices = metadata['cat_choices']
    opsi_gender = choices['jenis_kelamin'] + ['Tidak Diketahui']
    opsi_jurusan = choices['jurusan'] + ['Tidak Diketahui']
    opsi_ukuran = ['Tidak Diketahui'] + choices['ukuran_perusahaan']
    opsi_tipe = ['Tidak Diketahui'] + choices['tipe_perusahaan']

    with st.form("form_prediksi_peserta"):
        col_kiri, col_tengah, col_kanan = st.columns(3, gap="large")

        with col_kiri:
            st.markdown('<div class="section-label">1. Profil & Latar Belakang</div>', unsafe_allow_html=True)
            jenis_kelamin = st.selectbox("Jenis Kelamin", opsi_gender, key="input_jenis_kelamin")
            pendidikan = st.selectbox("Pendidikan Terakhir", choices['pendidikan'], key="input_pendidikan")
            jurusan = st.selectbox("Bidang Jurusan", opsi_jurusan, key="input_jurusan")
            status_kuliah = st.selectbox("Status Perkuliahan", choices['status_kuliah'], key="input_status_kuliah")
            indeks_pembangunan_kota = st.slider(
                "Indeks Pembangunan Kota (0.40 - 1.00)",
                min_value=0.40, max_value=1.00, step=0.01,
                key="input_indeks_pembangunan_kota",
                help="Skala tingkat pembangunan wilayah asal peserta."
            )
            sertifikasi_it = st.selectbox("Sertifikasi IT yang Dimiliki", choices['sertifikasi_it'], key="input_sertifikasi_it")

        with col_tengah:
            st.markdown('<div class="section-label">2. Pengalaman & Kondisi Perusahaan</div>', unsafe_allow_html=True)
            pengalaman_relevan = st.selectbox("Pengalaman Kerja Relevan", choices['pengalaman_relevan'], key="input_pengalaman_relevan")
            lama_pengalaman_thn = st.number_input(
                "Lama Pengalaman Kerja (Tahun)",
                min_value=0.0, max_value=25.0, step=0.5,
                key="input_lama_pengalaman_thn",
                help="Isi 0.5 untuk pengalaman di bawah 1 tahun, atau 21 untuk di atas 20 tahun."
            )
            jeda_pindah_kerja_thn = st.number_input(
                "Jeda Pindah Kerja Terakhir (Tahun)",
                min_value=0.0, max_value=5.0, step=1.0,
                key="input_jeda_pindah_kerja_thn",
                help="0 = Belum pernah pindah kerja, 5 = Lebih dari 4 tahun."
            )
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan Saat Ini (Karyawan)",
                opsi_ukuran,
                key="input_ukuran_perusahaan",
                help="Pilih 'Tidak Diketahui' jika peserta belum bekerja / fresh graduate."
            )
            tipe_perusahaan = st.selectbox("Tipe Perusahaan Saat Ini", opsi_tipe, key="input_tipe_perusahaan")
            jarak_rumah_ke_kantor_km = st.number_input(
                "Jarak Rumah ke Kantor (km)",
                min_value=0.0, max_value=100.0, step=1.0,
                key="input_jarak_rumah_ke_kantor_km"
            )

        with col_kanan:
            st.markdown('<div class="section-label">3. Pelatihan, Kepuasan, & Kompensasi</div>', unsafe_allow_html=True)
            skor_kepuasan_kerja = st.slider(
                "Skor Kepuasan Kerja Saat Ini (30 - 90)",
                min_value=20.0, max_value=100.0, step=0.5,
                key="input_skor_kepuasan_kerja"
            )
            persentase_kenaikan_gaji = st.number_input(
                "Persentase Kenaikan Gaji Terakhir (%)",
                min_value=0.0, max_value=30.0, step=0.5,
                key="input_persentase_kenaikan_gaji"
            )
            estimasi_gaji_bulanan_juta = st.number_input(
                "Estimasi Gaji Bulanan (Juta Rp)",
                min_value=0.0, max_value=60.0, step=0.5,
                key="input_estimasi_gaji_bulanan_juta"
            )
            akses_lamaran_linkedin = st.selectbox("Frekuensi Akses Lowongan di LinkedIn", choices['akses_lamaran_linkedin'], key="input_akses_lamaran_linkedin")
            jam_pelatihan = st.number_input(
                "Total Jam Pelatihan Diselesaikan",
                min_value=1.0, max_value=500.0, step=1.0,
                key="input_jam_pelatihan"
            )
            col_sub1, col_sub2 = st.columns(2)
            with col_sub1:
                skor_tes_awal = st.number_input(
                    "Skor Tes Awal (0-100)",
                    min_value=0.0, max_value=100.0, step=1.0,
                    key="input_skor_tes_awal"
                )
            with col_sub2:
                jumlah_modul_selesai = st.number_input(
                    "Modul Selesai",
                    min_value=0, max_value=50, step=1,
                    key="input_jumlah_modul_selesai"
                )

        st.write("")
        submitted = st.form_submit_button("Jalankan Prediksi", type="primary", width="stretch")

    # Eksekusi inferensi ketika tombol diklik
    if submitted:
        input_df = pd.DataFrame([{
            'indeks_pembangunan_kota': indeks_pembangunan_kota,
            'lama_pengalaman_thn': lama_pengalaman_thn,
            'jeda_pindah_kerja_thn': jeda_pindah_kerja_thn,
            'jam_pelatihan': jam_pelatihan,
            'skor_tes_awal': skor_tes_awal,
            'jumlah_modul_selesai': jumlah_modul_selesai,
            'skor_kepuasan_kerja': skor_kepuasan_kerja,
            'persentase_kenaikan_gaji': persentase_kenaikan_gaji,
            'jarak_rumah_ke_kantor_km': jarak_rumah_ke_kantor_km,
            'estimasi_gaji_bulanan_juta': estimasi_gaji_bulanan_juta,
            'jenis_kelamin': jenis_kelamin,
            'pengalaman_relevan': pengalaman_relevan,
            'status_kuliah': status_kuliah,
            'pendidikan': pendidikan,
            'jurusan': jurusan,
            'ukuran_perusahaan': ukuran_perusahaan,
            'tipe_perusahaan': tipe_perusahaan,
            'akses_lamaran_linkedin': akses_lamaran_linkedin,
            'sertifikasi_it': sertifikasi_it
        }])

        pred_label = int(model_pipeline.predict(input_df)[0])
        pred_proba = model_pipeline.predict_proba(input_df)[0]
        prob_stay = float(pred_proba[0]) * 100
        prob_leave = float(pred_proba[1]) * 100

        st.write("")
        res_col1, res_col2 = st.columns([1.3, 1.0], gap="large")

        with res_col1:
            if pred_label == 1:
                st.markdown(f"""
                <div class="result-leave">
                    <div class="card-kicker" style="color: #922B21;">HASIL PREDIKSI MODEL</div>
                    <div class="result-title-leave">Peserta Berpotensi Ingin Pindah Kerja (Kelas 1)</div>
                    <p style="margin-bottom: 0.75rem; color: #1D1D1F; font-size: 0.95rem;">
                        Model memprediksi probabilitas peserta mencari pekerjaan baru sebesar <strong>{prob_leave:.2f}%</strong>.
                    </p>
                    <div style="font-weight: 600; color: #1D1D1F; font-size: 0.88rem; margin-bottom: 0.2rem;">Rekomendasi Tindakan HRD</div>
                    <p style="margin-bottom: 0; color: #6E6E73; font-size: 0.88rem;">
                        Peserta memiliki motivasi tinggi untuk berpindah kerja atau berkarir di tempat baru. Prioritaskan wawancara penawaran kerja dengan penekanan pada kepuasan kerja dan paket kompensasi kompetitif bila skor teknisnya memenuhi standar.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-stay">
                    <div class="card-kicker" style="color: #196F3D;">HASIL PREDIKSI MODEL</div>
                    <div class="result-title-stay">Peserta Cenderung Bertahan / Tidak Pindah (Kelas 0)</div>
                    <p style="margin-bottom: 0.75rem; color: #1D1D1F; font-size: 0.95rem;">
                        Model memprediksi probabilitas peserta bertahan sebesar <strong>{prob_stay:.2f}%</strong> dengan peluang pindah hanya <strong>{prob_leave:.2f}%</strong>.
                    </p>
                    <div style="font-weight: 600; color: #1D1D1F; font-size: 0.88rem; margin-bottom: 0.2rem;">Rekomendasi Tindakan HRD</div>
                    <p style="margin-bottom: 0; color: #6E6E73; font-size: 0.88rem;">
                        Peserta cenderung stabil di kondisi kerjanya saat ini. Untuk mengonversi peserta menjadi kandidat rekrutmen internal, diperlukan penawaran nilai tambah karir yang lebih menarik dibanding tempat kerjanya sekarang.
                    </p>
                </div>
                """, unsafe_allow_html=True)

        with res_col2:
            st.markdown('<div class="apple-card" style="height: 100%;">', unsafe_allow_html=True)
            st.markdown('<div class="card-kicker" style="margin-bottom: 0.75rem;">DISTRIBUSI PROBABILITAS KEYAKINAN</div>', unsafe_allow_html=True)
            st.markdown(f"<div style='display:flex; justify-content:space-between; font-size:0.9rem; margin-bottom:4px;'><span>Bertahan (Kelas 0)</span><strong>{prob_stay:.2f}%</strong></div>", unsafe_allow_html=True)
            st.progress(min(max(prob_stay / 100.0, 0.0), 1.0))
            st.markdown(f"<div style='display:flex; justify-content:space-between; font-size:0.9rem; margin-top:10px; margin-bottom:4px;'><span>Ingin Pindah Kerja (Kelas 1)</span><strong>{prob_leave:.2f}%</strong></div>", unsafe_allow_html=True)
            st.progress(min(max(prob_leave / 100.0, 0.0), 1.0))
            st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# TAB 2: EVALUASI 9 MODEL
# ==============================================================================
with tab_evaluasi:
    m = metadata['best_model_metrics']
    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        ("AKURASI DATA UJI", f"{m['accuracy']*100:.2f}%", "Dari 3.832 data uji bebas duplikat"),
        ("PRECISION (PINDAH)", f"{m['precision']*100:.2f}%", "Ketepatan tebakan peserta pindah"),
        ("RECALL (PINDAH)", f"{m['recall']*100:.2f}%", "Cakupan deteksi peserta pindah"),
        ("F1-SCORE HARMONIK", f"{m['f1']*100:.2f}%", "Metrik utama penyeimbang kelas")
    ]
    for col_box, (kicker, val, sub) in zip([c1, c2, c3, c4], kpis):
        with col_box:
            st.markdown(f"""
            <div class="apple-card">
                <div class="card-kicker">{kicker}</div>
                <div class="card-value">{val}</div>
                <div class="card-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("### Matriks Perbandingan 9 Model (3 Kategori x 3 Skenario)")
    df_eval = pd.DataFrame(metadata['eval_9_models'])
    st.dataframe(
        df_eval.style.format({
            'Accuracy': '{:.4f}',
            'Precision': '{:.4f}',
            'Recall': '{:.4f}',
            'F1-Score': '{:.4f}'
        }),
        width="stretch",
        hide_index=True
    )

    col_chart1, col_chart2 = st.columns([1.4, 1.0], gap="large")
    with col_chart1:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        fig.patch.set_facecolor('#FBFBFD')
        ax.set_facecolor('#FBFBFD')

        skenarios = df_eval['Skenario'].unique()
        kategori_list = df_eval['Kategori Model'].unique()
        x = np.arange(len(kategori_list))
        width = 0.25
        colors = ['#C7C7CC', '#5AC8FA', '#0071E3']

        for i, sken in enumerate(skenarios):
            sub_df = df_eval[df_eval['Skenario'] == sken]
            vals = [sub_df[sub_df['Kategori Model'] == k]['F1-Score'].values[0] for k in kategori_list]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=sken, color=colors[i])
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width()/2, h + 0.015, f"{h:.2f}", ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#1D1D1F')

        ax.set_xticks(x)
        ax.set_xticklabels(['Konvensional\n(LogReg)', 'Bagging\n(Random Forest)', 'Voting\n(LR + KNN + DT)'], fontsize=9.5)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("F1-Score", fontweight='bold')
        ax.set_title("Perbandingan F1-Score Antar 9 Model", fontweight='bold', pad=12)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, loc='upper left', fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig)

    with col_chart2:
        st.markdown("""
        <div class="apple-card">
            <div class="card-kicker" style="margin-bottom: 0.75rem;">ANALISIS PEMILIHAN MODEL TERBAIK</div>
            <div style="font-weight: 600; font-size: 0.92rem; color: #1D1D1F; margin-bottom: 0.2rem;">1. Mengapa Direct Modeling Random Forest Tinggi (F1 88.90%)</div>
            <p style="font-size: 0.9rem; line-height: 1.5; color: #6E6E73; margin-bottom: 0.85rem;">
                Data mentah masih menyimpan 5.842 baris duplikat (hanya dibedakan oleh nomor <code>id_peserta</code>) yang bocor ke data latih sekaligus uji, serta kolom bocoran <code>sudah_ajukan_resign</code>.
            </p>
            <div style="font-weight: 600; font-size: 0.92rem; color: #1D1D1F; margin-bottom: 0.2rem;">2. Pengaruh Penghapusan Duplikat, Preprocessing, dan SMOTE</div>
            <p style="font-size: 0.9rem; line-height: 1.5; color: #6E6E73; margin-bottom: 0.85rem;">
                Setelah 5.842 duplikat dan 7 kolom bermasalah dihapus (tersisa 19.158 peserta unik), evaluasi menjadi objektif. SMOTE pada data latih mendongkrak Recall Logistic Regression dari 36.87% ke 78.53%.
            </p>
            <div style="font-weight: 600; font-size: 0.92rem; color: #1D1D1F; margin-bottom: 0.2rem;">3. Model Terbaik (Random Forest Tuning)</div>
            <p style="font-size: 0.9rem; line-height: 1.5; color: #6E6E73; margin-bottom: 0;">
                Meraih akurasi <strong>85.31%</strong>, Recall <strong>72.67%</strong>, dan F1-Score tertinggi <strong>71.14%</strong> pada skenario bersih bebas kebocoran data.
            </p>
        </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# TAB 3: FAKTOR PENENTU & INFORMASI FITUR
# ==============================================================================
with tab_fitur:
    col_imp, col_desc = st.columns([1.25, 1.0], gap="large")

    with col_imp:
        st.markdown("### Top 10 Faktor Penentu Keinginan Pindah Kerja")
        df_imp = pd.DataFrame(metadata['top10_importance']).sort_values(by='Tingkat Kepentingan', ascending=True)

        fig2, ax2 = plt.subplots(figsize=(8, 5))
        fig2.patch.set_facecolor('#FBFBFD')
        ax2.set_facecolor('#FBFBFD')

        bars = ax2.barh(df_imp['Fitur'], df_imp['Tingkat Kepentingan'] * 100, color='#0071E3', height=0.62)
        for b in bars:
            w = b.get_width()
            ax2.text(w + 0.25, b.get_y() + b.get_height()/2, f"{w:.2f}%", va='center', fontsize=9, fontweight='bold', color='#1D1D1F')

        ax2.set_xlabel("Kontribusi Keputusan Model (%)", fontweight='bold')
        ax2.set_xlim(0, df_imp['Tingkat Kepentingan'].max() * 100 + 2.5)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig2)

    with col_desc:
        st.markdown("### Ringkasan Pembersihan Data (Preprocessing)")
        st.markdown("""
        <div class="apple-card">
            <div class="card-kicker" style="margin-bottom: 0.75rem;">PENANGANAN ANOMALI DATASET</div>
            <div style="font-weight: 600; font-size: 0.92rem; color: #1D1D1F; margin-bottom: 0.2rem;">Penghapusan 5.842 Duplikat &amp; 7 Kolom</div>
            <p style="font-size: 0.9rem; line-height: 1.5; color: #6E6E73; margin-bottom: 0.85rem;">
                Baris duplikat tersembunyi di balik nomor <code>id_peserta</code> dihapus (tersisa 19.158 peserta unik) bersama 7 kolom ID, noise, dan kebocoran <code>sudah_ajukan_resign</code>.
            </p>
            <div style="font-weight: 600; font-size: 0.92rem; color: #1D1D1F; margin-bottom: 0.2rem;">Standarisasi Format Teks &amp; Nilai Error</div>
            <p style="font-size: 0.9rem; line-height: 1.5; color: #6E6E73; margin-bottom: 0.85rem;">
                Nilai <code>Oct-49</code> (1.935 baris) dikembalikan menjadi <code>10-49</code>, kapitalisasi diseragamkan, dan skor tes &gt; 100 atau jam negatif dibersihkan sebelum penskalaan.
            </p>
            <div style="font-weight: 600; font-size: 0.92rem; color: #1D1D1F; margin-bottom: 0.2rem;">Penanganan Nilai Kosong</div>
            <p style="font-size: 0.9rem; line-height: 1.5; color: #6E6E73; margin-bottom: 0;">
                Nilai kosong perusahaan diisi label <code>Tidak Diketahui</code> guna menjaga sinyal pelamar yang belum bekerja (proporsi pindah ~40%), sedangkan nilai kosong angka diisi median data latih.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Spesifikasi 19 Fitur Input Aktif Model")
    fitur_info = [
        ("skor_kepuasan_kerja", "Numerik (20 - 100)", "Tingkat kepuasan kerja di tempat kerja saat ini (penentu terkuat)."),
        ("indeks_pembangunan_kota", "Numerik (0.40 - 1.00)", "Indeks kemajuan ekonomi wilayah tempat tinggal peserta."),
        ("akses_lamaran_linkedin", "Kategorikal", "Frekuensi membuka lowongan di LinkedIn (Tidak Pernah / Kadang / Sering)."),
        ("persentase_kenaikan_gaji", "Numerik (%)", "Persentase kenaikan gaji terakhir di perusahaan asal."),
        ("estimasi_gaji_bulanan_juta", "Numerik (Juta Rp)", "Estimasi penghasilan bulanan peserta saat ini."),
        ("ukuran_perusahaan", "Kategorikal", "Jumlah karyawan tempat bekerja saat ini (atau 'Tidak Diketahui')."),
        ("tipe_perusahaan", "Kategorikal", "Jenis institusi tempat bekerja (Swasta, Startup, Publik, LSM, dsb)."),
        ("lama_pengalaman_thn", "Numerik (Tahun)", "Total lama pengalaman kerja (0.5 untuk <1 thn, 21 untuk >20 thn)."),
        ("jeda_pindah_kerja_thn", "Numerik (Tahun)", "Jarak waktu sejak pindah kerja terakhir (0 = Belum pernah)."),
        ("jam_pelatihan", "Numerik (Jam)", "Total jam pelatihan Data Science yang telah diselesaikan."),
        ("skor_tes_awal", "Numerik (0 - 100)", "Nilai asesmen kemampuan awal saat mendaftar pelatihan."),
        ("jumlah_modul_selesai", "Numerik (Modul)", "Banyaknya modul materi pelatihan yang dituntaskan."),
        ("jarak_rumah_ke_kantor_km", "Numerik (km)", "Jarak tempuh antara tempat tinggal dan kantor."),
        ("pengalaman_relevan", "Kategorikal", "Apakah memiliki pengalaman relevan di bidang data/IT."),
        ("pendidikan", "Kategorikal", "Jenjang pendidikan formal terakhir (SD, SMA, S1, S2, S3)."),
        ("jurusan", "Kategorikal", "Bidang keilmuan utama peserta (STEM, Bisnis, Humaniora, dll)."),
        ("status_kuliah", "Kategorikal", "Status perkuliahan saat ini (Tidak kuliah / Paruh waktu / Penuh waktu)."),
        ("sertifikasi_it", "Kategorikal", "Kepemilikan sertifikat pelatihan IT atau bootcamp."),
        ("jenis_kelamin", "Kategorikal", "Identitas jenis kelamin peserta.")
    ]
    st.dataframe(pd.DataFrame(fitur_info, columns=["Nama Fitur", "Tipe & Rentang", "Keterangan"]), width="stretch", hide_index=True)
