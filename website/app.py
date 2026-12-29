import base64
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

st.set_page_config(
    page_title="Prediksi Retensi Talenta Data Science",
    layout="wide",
    initial_sidebar_state="collapsed",
)

STYLES = """
<style>
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "Segoe UI", sans-serif;
        color: #1D1D1F;
        background-color: #FBFBFD;
    }
    header[data-testid="stHeader"] {
        background-color: rgba(251, 251, 253, 0.88);
        backdrop-filter: blur(12px);
    }
    .block-container {
        padding: 2.6rem 2rem 2.4rem 2rem;
        max-width: 1560px;
    }
    @media (max-width: 768px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
    }
    .brand-bar {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        padding-bottom: 0.7rem;
        margin-bottom: 0.85rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .brand-logos { display: flex; align-items: center; gap: 0.8rem; }
    .brand-sep { width: 1px; height: 28px; background-color: #CBD5E1; }
    .brand-tag {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #0052CC;
        margin-left: 0.25rem;
    }
    .top-header { margin-bottom: 0.85rem; }
    .hero-title {
        font-size: 1.82rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.15;
        color: #0F172A;
        margin: 0;
    }
    .hero-subtitle { font-size: 0.93rem; color: #475569; margin: 0.28rem 0 0 0; }
    .student-pill {
        display: inline-block;
        background-color: #F1F5F9;
        color: #0F172A;
        border: 1px solid #E2E8F0;
        padding: 0.42rem 0.95rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .empty-state-card {
        background-color: #FFFFFF;
        border: 1px dashed #CBD5E1;
        border-radius: 14px;
        padding: 1.35rem 1.4rem;
        margin-bottom: 0.95rem;
    }
    .preset-notice {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        color: #1E40AF;
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        font-size: 0.84rem;
        font-weight: 600;
        margin-bottom: 0.85rem;
    }
    .mini-kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.65rem; margin-top: 0.55rem; }
    .mini-kpi { background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 0.65rem 0.8rem; }
    .mini-kpi-lbl { font-size: 0.72rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }
    .mini-kpi-val { font-size: 1.25rem; font-weight: 700; color: #0F172A; margin-top: 0.1rem; }
    .apple-card {
        background-color: #F4F6F9;
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 0.95rem;
        border: 1px solid #E2E8F0;
    }
    .white-card {
        background-color: #FFFFFF;
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 0.95rem;
        border: 1px solid #E2E8F0;
    }
    .card-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #475569;
        margin-bottom: 0.25rem;
    }
    .card-value { font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; color: #0F172A; }
    .card-sub { font-size: 0.82rem; color: #64748B; margin-top: 0.18rem; }
    .section-label {
        font-size: 0.88rem;
        font-weight: 700;
        color: #0F172A;
        padding-bottom: 0.35rem;
        margin: 0.35rem 0 0.65rem 0;
        border-bottom: 1px solid #E2E8F0;
    }
    .result-stay {
        background-color: #ECFDF5;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        border: 1px solid #A7F3D0;
        margin-bottom: 0.95rem;
    }
    .result-leave {
        background-color: #FEF2F2;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        border: 1px solid #FECACA;
        margin-bottom: 0.95rem;
    }
    .result-head { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.35rem; }
    .risk-badge {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .risk-high { background-color: #DC2626; color: #FFFFFF; }
    .risk-med  { background-color: #D97706; color: #FFFFFF; }
    .risk-low  { background-color: #15803D; color: #FFFFFF; }
    .result-title-stay  { font-size: 1.32rem; font-weight: 700; color: #15803D; line-height: 1.25; margin-bottom: 0.55rem; }
    .result-title-leave { font-size: 1.32rem; font-weight: 700; color: #B91C1C; line-height: 1.25; margin-bottom: 0.55rem; }
    .prob-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin: 0.65rem 0 0.85rem 0; }
    .prob-box {
        background-color: rgba(255, 255, 255, 0.85);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
    }
    .prob-box-label { font-size: 0.75rem; color: #475569; font-weight: 600; }
    .prob-box-val { font-size: 1.4rem; font-weight: 700; line-height: 1.2; margin-top: 0.1rem; }
    .bar-row { margin-top: 0.5rem; }
    .bar-meta { display: flex; justify-content: space-between; font-size: 0.83rem; color: #1E293B; margin-bottom: 0.25rem; }
    .bar-track { width: 100%; height: 9px; background-color: rgba(15, 23, 42, 0.10); border-radius: 999px; overflow: hidden; }
    .bar-fill-stay  { height: 100%; background-color: #16A34A; border-radius: 999px; }
    .bar-fill-leave { height: 100%; background-color: #DC2626; border-radius: 999px; }
    .factor-row { padding: 0.55rem 0; border-bottom: 1px solid #F1F5F9; }
    .factor-row:last-child { border-bottom: none; padding-bottom: 0; }
    .factor-top { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.25rem; }
    .factor-name { font-size: 0.86rem; font-weight: 600; color: #0F172A; }
    .factor-val { font-weight: 400; color: #475569; }
    .delta-pill { font-size: 0.75rem; font-weight: 700; padding: 0.14rem 0.52rem; border-radius: 6px; white-space: nowrap; }
    .delta-up   { background-color: #FEE2E2; color: #B91C1C; }
    .delta-down { background-color: #DCFCE7; color: #15803D; }
    .delta-flat { background-color: #F1F5F9; color: #475569; }
    .factor-track { width: 100%; height: 6px; background-color: #F1F5F9; border-radius: 999px; overflow: hidden; }
    .signal-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; margin-top: 0.5rem; }
    .signal-item { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 0.58rem 0.78rem; }
    .signal-lbl { font-size: 0.73rem; color: #64748B; font-weight: 600; }
    .signal-val { font-size: 0.9rem; font-weight: 700; color: #0F172A; margin-top: 0.1rem; }
    .sig-tag-ok   { color: #15803D; font-size: 0.74rem; font-weight: 600; }
    .sig-tag-warn { color: #B45309; font-size: 0.74rem; font-weight: 600; }
    .sig-tag-risk { color: #B91C1C; font-size: 0.74rem; font-weight: 600; }
    .whatif-box {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 10px;
        padding: 0.72rem 0.9rem;
        margin-top: 0.75rem;
        font-size: 0.84rem;
        color: #1E3A8A;
        line-height: 1.45;
    }
    .hr-list { margin: 0.35rem 0 0 0; padding-left: 1.1rem; color: #334155; font-size: 0.86rem; line-height: 1.5; }
    .hr-list li { margin-bottom: 0.25rem; }
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 10px;
        font-weight: 600;
        box-shadow: none;
        transition: background-color 0.2s ease;
    }
    .stFormSubmitButton > button[kind="primary"] {
        background-color: #0052CC;
        color: #FFFFFF;
        border: none;
        padding: 0.62rem 1.2rem;
    }
    .stFormSubmitButton > button[kind="primary"]:hover { background-color: #003D99; color: #FFFFFF; }
    .stButton > button[kind="secondary"] { background-color: #F1F5F9; color: #0F172A; border: 1px solid #E2E8F0; }
    .stButton > button[kind="secondary"]:hover { background-color: #E2E8F0; color: #0F172A; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #E2E8F0; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; padding: 0.5rem 1.05rem; font-weight: 600; color: #64748B; }
    .stTabs [aria-selected="true"] { color: #0052CC; border-bottom-color: #0052CC; }
</style>
"""

PRESETS = {
    "default": {
        "jenis_kelamin": "Laki-laki",
        "pendidikan": "S1",
        "jurusan": "STEM",
        "status_kuliah": "Tidak kuliah",
        "indeks_pembangunan_kota": 0.85,
        "pengalaman_relevan": "Ada",
        "lama_pengalaman_thn": 5.0,
        "jeda_pindah_kerja_thn": 1.0,
        "ukuran_perusahaan": "50-99",
        "tipe_perusahaan": "Swasta (PT)",
        "jam_pelatihan": 50.0,
        "skor_tes_awal": 68.0,
        "jumlah_modul_selesai": 8,
        "sertifikasi_it": "Data Science Bootcamp",
        "skor_kepuasan_kerja": 70.0,
        "persentase_kenaikan_gaji": 10.0,
        "estimasi_gaji_bulanan_juta": 18.0,
        "jarak_rumah_ke_kantor_km": 15.0,
        "akses_lamaran_linkedin": "Tidak Pernah",
    },
    "high_risk": {
        "jenis_kelamin": "Laki-laki",
        "pendidikan": "S1",
        "jurusan": "STEM",
        "status_kuliah": "Tidak kuliah",
        "indeks_pembangunan_kota": 0.62,
        "pengalaman_relevan": "Tidak ada",
        "lama_pengalaman_thn": 2.0,
        "jeda_pindah_kerja_thn": 1.0,
        "ukuran_perusahaan": "Tidak Diketahui",
        "tipe_perusahaan": "Tidak Diketahui",
        "jam_pelatihan": 36.0,
        "skor_tes_awal": 74.0,
        "jumlah_modul_selesai": 6,
        "sertifikasi_it": "Data Science Bootcamp",
        "skor_kepuasan_kerja": 38.0,
        "persentase_kenaikan_gaji": 2.5,
        "estimasi_gaji_bulanan_juta": 7.5,
        "jarak_rumah_ke_kantor_km": 42.0,
        "akses_lamaran_linkedin": "Sering",
    },
    "low_risk": {
        "jenis_kelamin": "Perempuan",
        "pendidikan": "S2",
        "jurusan": "STEM",
        "status_kuliah": "Tidak kuliah",
        "indeks_pembangunan_kota": 0.92,
        "pengalaman_relevan": "Ada",
        "lama_pengalaman_thn": 9.0,
        "jeda_pindah_kerja_thn": 4.0,
        "ukuran_perusahaan": "1000-4999",
        "tipe_perusahaan": "Swasta (PT)",
        "jam_pelatihan": 84.0,
        "skor_tes_awal": 82.0,
        "jumlah_modul_selesai": 12,
        "sertifikasi_it": "Tidak Ada",
        "skor_kepuasan_kerja": 85.0,
        "persentase_kenaikan_gaji": 16.5,
        "estimasi_gaji_bulanan_juta": 29.0,
        "jarak_rumah_ke_kantor_km": 8.0,
        "akses_lamaran_linkedin": "Tidak Pernah",
    },
}

PRESET_NOTICES = {
    "high_risk": "Profil Simulasi Risiko Pindah sudah diisikan ke form. Klik Jalankan Prediksi untuk melihat hasil.",
    "low_risk": "Profil Simulasi Cenderung Bertahan sudah diisikan ke form. Klik Jalankan Prediksi untuk melihat hasil.",
}

NEUTRAL_REFERENCE = {
    "akses_lamaran_linkedin": "Kadang",
    "skor_kepuasan_kerja": 68.0,
    "indeks_pembangunan_kota": 0.85,
    "persentase_kenaikan_gaji": 10.0,
    "ukuran_perusahaan": "50-99",
    "tipe_perusahaan": "Swasta (PT)",
    "lama_pengalaman_thn": 8.0,
    "estimasi_gaji_bulanan_juta": 18.0,
    "jarak_rumah_ke_kantor_km": 15.0,
}

FACTOR_FORMATTERS = {
    "akses_lamaran_linkedin": ("Akses Lowongan LinkedIn", str),
    "skor_kepuasan_kerja": ("Skor Kepuasan Kerja", lambda v: f"{float(v):.1f} / 100"),
    "indeks_pembangunan_kota": ("Indeks Pembangunan Kota", lambda v: f"{float(v):.2f}"),
    "persentase_kenaikan_gaji": ("Kenaikan Gaji Terakhir", lambda v: f"{float(v):.1f}%"),
    "ukuran_perusahaan": ("Ukuran Perusahaan", str),
    "tipe_perusahaan": ("Tipe Perusahaan", str),
    "lama_pengalaman_thn": ("Lama Pengalaman Kerja", lambda v: f"{float(v):.1f} thn"),
    "estimasi_gaji_bulanan_juta": ("Estimasi Gaji Bulanan", lambda v: f"Rp {float(v):.1f} jt"),
    "jarak_rumah_ke_kantor_km": ("Jarak Rumah ke Kantor", lambda v: f"{float(v):.0f} km"),
}

GLOBAL_TOP_FACTORS = [
    ("Aktivitas Lowongan LinkedIn", "Tidak Pernah &amp; Sering", "27.08%", 100.0),
    ("Skor Kepuasan Kerja", "", "12.78%", 47.2),
    ("Indeks Pembangunan Kota", "", "12.12%", 44.8),
    ("Status Perusahaan Tidak Diketahui", "Ukuran &amp; Tipe", "8.81%", 32.5),
]

FEATURE_SPECS = [
    ("skor_kepuasan_kerja", "Numerik (20 - 100)", "Tingkat kepuasan kerja di tempat kerja saat ini."),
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
    ("jenis_kelamin", "Kategorikal", "Identitas jenis kelamin peserta."),
]


@dataclass(frozen=True)
class FactorImpact:
    label: str
    value_str: str
    delta: float


@dataclass(frozen=True)
class PredictionAnalysis:
    label: int
    prob_stay: float
    prob_leave: float
    top_factors: list[FactorImpact]
    prob_if_improve: float
    prob_if_risk: float


@st.cache_resource
def load_artifacts():
    model_path = MODELS_DIR / "best_model_pipeline.joblib"
    meta_path = MODELS_DIR / "model_metadata.joblib"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Artefak model tidak ditemukan di {MODELS_DIR}.")
    return joblib.load(model_path), joblib.load(meta_path)


@st.cache_data
def load_logo_b64(filename: str) -> str:
    path = ASSETS_DIR / filename
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def init_session_state() -> None:
    for key, value in PRESETS["default"].items():
        st.session_state.setdefault(f"input_{key}", value)
    st.session_state.setdefault("predicted_profile", None)
    st.session_state.setdefault("preset_notice", None)


def apply_preset(preset_key: str) -> None:
    for key, value in PRESETS[preset_key].items():
        st.session_state[f"input_{key}"] = value
    st.session_state["predicted_profile"] = None
    st.session_state["preset_notice"] = PRESET_NOTICES.get(preset_key)


def analyze_participant(pipeline, profile: dict) -> PredictionAnalysis:
    evaluated_features = list(NEUTRAL_REFERENCE.keys())
    rows = [profile]

    for feature in evaluated_features:
        modified = dict(profile)
        modified[feature] = NEUTRAL_REFERENCE[feature]
        rows.append(modified)

    whatif_improve = dict(profile)
    whatif_improve["skor_kepuasan_kerja"] = max(float(profile["skor_kepuasan_kerja"]), 82.0)
    whatif_improve["persentase_kenaikan_gaji"] = max(float(profile["persentase_kenaikan_gaji"]), 15.0)
    whatif_improve["akses_lamaran_linkedin"] = "Tidak Pernah"
    rows.append(whatif_improve)

    whatif_risk = dict(profile)
    whatif_risk["akses_lamaran_linkedin"] = "Sering"
    whatif_risk["skor_kepuasan_kerja"] = min(float(profile["skor_kepuasan_kerja"]), 45.0)
    rows.append(whatif_risk)

    probs = pipeline.predict_proba(pd.DataFrame(rows))
    prob_stay = float(probs[0, 0]) * 100.0
    prob_leave = float(probs[0, 1]) * 100.0

    impacts = []
    for idx, feature in enumerate(evaluated_features, start=1):
        delta = prob_leave - float(probs[idx, 1]) * 100.0
        label, fmt = FACTOR_FORMATTERS[feature]
        impacts.append(FactorImpact(label=label, value_str=fmt(profile[feature]), delta=delta))

    impacts.sort(key=lambda item: abs(item.delta), reverse=True)
    return PredictionAnalysis(
        label=1 if prob_leave >= 50.0 else 0,
        prob_stay=prob_stay,
        prob_leave=prob_leave,
        top_factors=impacts[:5],
        prob_if_improve=float(probs[-2, 1]) * 100.0,
        prob_if_risk=float(probs[-1, 1]) * 100.0,
    )


def classify_risk_tier(prob_leave: float) -> tuple[str, str]:
    if prob_leave >= 70.0:
        return "risk-high", "Risiko Pindah Tinggi"
    if prob_leave >= 40.0:
        return "risk-med", "Risiko Pindah Sedang"
    return "risk-low", "Risiko Pindah Rendah"


def build_profile_signals(profile: dict) -> list[tuple[str, str, str, str]]:
    linkedin = profile["akses_lamaran_linkedin"]
    kepuasan = float(profile["skor_kepuasan_kerja"])
    gaji = float(profile["persentase_kenaikan_gaji"])
    ukuran = profile["ukuran_perusahaan"]
    tipe = profile["tipe_perusahaan"]

    li_status = {
        "Sering": ("sig-tag-risk", "Aktif cari kerja"),
        "Kadang": ("sig-tag-warn", "Mulai memantau"),
    }.get(linkedin, ("sig-tag-ok", "Stabil"))

    if kepuasan < 55:
        kep_status = ("sig-tag-risk", "Kepuasan rendah")
    elif kepuasan < 72:
        kep_status = ("sig-tag-warn", "Perlu perhatian")
    else:
        kep_status = ("sig-tag-ok", "Cukup puas")

    if gaji < 6:
        gaji_status = ("sig-tag-risk", "Kenaikan minim")
    elif gaji < 12:
        gaji_status = ("sig-tag-warn", "Standar")
    else:
        gaji_status = ("sig-tag-ok", "Kompetitif")

    company_unknown = ukuran == "Tidak Diketahui" or tipe == "Tidak Diketahui"
    comp_val = "Tidak Diketahui" if company_unknown else str(ukuran)
    comp_status = ("sig-tag-risk", "2x lebih berpeluang pindah") if company_unknown else ("sig-tag-ok", "Terdata bekerja")

    return [
        ("Aktivitas LinkedIn", linkedin, li_status[0], li_status[1]),
        ("Skor Kepuasan Kerja", f"{kepuasan:.1f} / 100", kep_status[0], kep_status[1]),
        ("Kenaikan Gaji Terakhir", f"{gaji:.1f}%", gaji_status[0], gaji_status[1]),
        ("Status Perusahaan", comp_val, comp_status[0], comp_status[1]),
    ]


def render_header() -> None:
    udinus_b64 = load_logo_b64("logo_udinus.png")
    bk_b64 = load_logo_b64("logo_bengkel_koding.png")

    logo_parts = []
    if udinus_b64:
        logo_parts.append(f'<img src="data:image/png;base64,{udinus_b64}" alt="Logo UDINUS" style="height: 40px; width: auto; display: block;" />')
    if udinus_b64 and bk_b64:
        logo_parts.append('<div class="brand-sep"></div>')
    if bk_b64:
        logo_parts.append(f'<img src="data:image/png;base64,{bk_b64}" alt="Logo Bengkel Koding" style="height: 34px; width: auto; display: block;" />')

    st.markdown(
        f'<div class="brand-bar">'
        f'<div class="brand-logos">{"".join(logo_parts)}<span class="brand-tag">UAS Data Science | UDINUS</span></div>'
        f'<div class="student-pill">Alfaturachman Maulana Pahlevi | A11.2025.16609</div>'
        f'</div>'
        f'<div class="top-header">'
        f'<h1 class="hero-title">Prediksi Keinginan Pindah Kerja Peserta Pelatihan</h1>'
        f'<p class="hero-subtitle">Pendukung keputusan rekrutmen berbasis Tuned Random Forest (F1-Score 71.14%, Akurasi 85.31%) bebas data leakage.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_waiting_panel(metrics: dict, preset_notice: str | None) -> None:
    notice_html = f'<div class="preset-notice">{preset_notice}</div>' if preset_notice else ""
    global_rows = []
    for name, sub, pct, width in GLOBAL_TOP_FACTORS:
        sub_html = f' <span class="factor-val">({sub})</span>' if sub else ""
        global_rows.append(
            f'<div class="factor-row">'
            f'<div class="factor-top">'
            f'<div class="factor-name">{name}{sub_html}</div>'
            f'<span class="delta-pill delta-flat">{pct}</span>'
            f'</div>'
            f'<div class="factor-track"><div style="width: {width}%; height: 100%; background-color: #0052CC; border-radius: 999px;"></div></div>'
            f'</div>'
        )
    global_rows_html = "".join(global_rows)

    st.markdown(
        f'{notice_html}'
        f'<div class="empty-state-card">'
        f'<div class="card-kicker" style="color: #0052CC;">STATUS PREDIKSI</div>'
        f'<div style="font-size: 1.25rem; font-weight: 700; color: #0F172A; margin-bottom: 0.45rem;">Menunggu Input &amp; Konfirmasi Prediksi</div>'
        f'<p style="font-size: 0.87rem; color: #475569; margin: 0 0 0.75rem 0; line-height: 1.5;">'
        f'Lengkapi profil peserta di kolom kiri atau pilih salah satu tombol simulasi cepat, lalu klik tombol <strong>Jalankan Prediksi</strong>.'
        f'</p>'
        f'<div style="font-weight: 700; color: #0F172A; font-size: 0.84rem; margin-bottom: 0.25rem;">Alur Pengujian</div>'
        f'<ul class="hr-list">'
        f'<li>Isi 19 fitur profil peserta atau klik <strong>Simulasi Risiko Pindah</strong> / <strong>Simulasi Cenderung Bertahan</strong>.</li>'
        f'<li>Klik tombol biru <strong>Jalankan Prediksi</strong> untuk menampilkan peluang pindah kerja, faktor paling berpengaruh, simulasi what-if, dan rekomendasi HRD.</li>'
        f'<li>Klik <strong>Reset Default</strong> untuk mengembalikan form dan tampilan ke kondisi awal.</li>'
        f'</ul>'
        f'</div>'
        f'<div class="apple-card">'
        f'<div class="card-kicker">MODEL AKTIF (TUNED RANDOM FOREST)</div>'
        f'<p style="font-size: 0.82rem; color: #64748B; margin: 0;">Dievaluasi pada 3.832 data test bersih bebas duplikat dan data leakage.</p>'
        f'<div class="mini-kpi-grid">'
        f'<div class="mini-kpi"><div class="mini-kpi-lbl">Accuracy</div><div class="mini-kpi-val">{metrics["accuracy"] * 100:.2f}%</div></div>'
        f'<div class="mini-kpi"><div class="mini-kpi-lbl">F1-Score</div><div class="mini-kpi-val" style="color:#0052CC;">{metrics["f1"] * 100:.2f}%</div></div>'
        f'<div class="mini-kpi"><div class="mini-kpi-lbl">Recall (Pindah)</div><div class="mini-kpi-val">{metrics["recall"] * 100:.2f}%</div></div>'
        f'<div class="mini-kpi"><div class="mini-kpi-lbl">Precision (Pindah)</div><div class="mini-kpi-val">{metrics["precision"] * 100:.2f}%</div></div>'
        f'</div>'
        f'</div>'
        f'<div class="white-card">'
        f'<div class="card-kicker">4 FAKTOR PALING BERPENGARUH SECARA GLOBAL</div>'
        f'<p style="font-size: 0.81rem; color: #64748B; margin: 0 0 0.55rem 0;">Bobot fitur tertinggi dari model Tuned Random Forest sebelum prediksi individual dijalankan.</p>'
        f'{global_rows_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_prediction_panel(pipeline, profile: dict) -> None:
    analysis = analyze_participant(pipeline, profile)
    risk_cls, risk_txt = classify_risk_tier(analysis.prob_leave)

    if analysis.label == 1:
        banner_cls, kicker_col, title_cls = "result-leave", "#991B1B", "result-title-leave"
        title_txt = "Berpotensi Ingin Pindah Kerja (Kelas 1)"
        summary_txt = f"Model memprediksi peserta cenderung mencari pekerjaan baru dengan tingkat keyakinan <strong>{analysis.prob_leave:.2f}%</strong>."
        whatif_html = (
            f"<strong>Simulasi Retensi (What-If):</strong> Jika kepuasan kerja ditingkatkan ke <strong>82</strong>, "
            f"kenaikan gaji ke <strong>15%</strong>, dan aktivitas LinkedIn turun ke <strong>Tidak Pernah</strong>, "
            f"peluang pindah turun dari <strong>{analysis.prob_leave:.1f}%</strong> menjadi <strong>{analysis.prob_if_improve:.1f}%</strong>."
        )
        hr_actions = [
            "Prioritaskan wawancara cepat jika skor tes awal dan penyelesaian modul memenuhi standar rekrutmen.",
            "Fokuskan tawaran kerja pada kejelasan jalur karir, lingkungan kerja, dan paket kompensasi kompetitif.",
            "Pantau progres pelatihan secara rutin agar biaya pelatihan terkonversi menjadi kandidat siap rekrut.",
        ]
    else:
        banner_cls, kicker_col, title_cls = "result-stay", "#166534", "result-title-stay"
        title_txt = "Cenderung Bertahan / Tidak Pindah (Kelas 0)"
        summary_txt = f"Model memprediksi peserta cenderung bertahan di pekerjaannya sekarang dengan keyakinan <strong>{analysis.prob_stay:.2f}%</strong>."
        whatif_html = (
            f"<strong>Simulasi Sensitivitas (What-If):</strong> Jika kepuasan kerja peserta turun ke <strong>45</strong> "
            f"dan mulai <strong>Sering</strong> membuka LinkedIn, peluang pindah kerja akan naik dari "
            f"<strong>{analysis.prob_leave:.1f}%</strong> menjadi <strong>{analysis.prob_if_risk:.1f}%</strong>."
        )
        hr_actions = [
            "Peserta cenderung stabil di perusahaan asalnya sehingga risiko pindah dalam waktu dekat rendah.",
            "Cocok diarahkan ke jalur pengembangan kompetensi atau proyek kolaborasi jangka menengah.",
            "Jika ingin direkrut, tawarkan nilai tambah peran atau tantangan proyek yang lebih tinggi dari posisi saat ini.",
        ]

    stay_bar_w = min(max(analysis.prob_stay, 1.0), 100.0)
    leave_bar_w = min(max(analysis.prob_leave, 1.0), 100.0)
    st.markdown(
        f'<div class="{banner_cls}">'
        f'<div class="result-head">'
        f'<div class="card-kicker" style="color: {kicker_col}; margin-bottom: 0;">HASIL PREDIKSI MODEL</div>'
        f'<span class="risk-badge {risk_cls}">{risk_txt}</span>'
        f'</div>'
        f'<div class="{title_cls}">{title_txt}</div>'
        f'<p style="margin: 0 0 0.5rem 0; color: #1E293B; font-size: 0.88rem; line-height: 1.45;">{summary_txt}</p>'
        f'<div class="prob-grid">'
        f'<div class="prob-box"><div class="prob-box-label">Peluang Bertahan (Kelas 0)</div><div class="prob-box-val" style="color: #15803D;">{analysis.prob_stay:.2f}%</div></div>'
        f'<div class="prob-box"><div class="prob-box-label">Peluang Pindah Kerja (Kelas 1)</div><div class="prob-box-val" style="color: #B91C1C;">{analysis.prob_leave:.2f}%</div></div>'
        f'</div>'
        f'<div class="bar-row"><div class="bar-meta"><span>Bertahan (Kelas 0)</span><strong>{analysis.prob_stay:.2f}%</strong></div><div class="bar-track"><div class="bar-fill-stay" style="width: {stay_bar_w:.1f}%;"></div></div></div>'
        f'<div class="bar-row"><div class="bar-meta"><span>Ingin Pindah Kerja (Kelas 1)</span><strong>{analysis.prob_leave:.2f}%</strong></div><div class="bar-track"><div class="bar-fill-leave" style="width: {leave_bar_w:.1f}%;"></div></div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    max_abs_delta = max([abs(item.delta) for item in analysis.top_factors] + [1.0])
    factor_rows = []
    for item in analysis.top_factors:
        bar_w = min(max((abs(item.delta) / max_abs_delta) * 100.0, 6.0), 100.0)
        if item.delta >= 1.0:
            pill_cls, pill_txt, fill_col = "delta-up", f"+{item.delta:.1f}% dorong pindah", "#DC2626"
        elif item.delta <= -1.0:
            pill_cls, pill_txt, fill_col = "delta-down", f"{item.delta:.1f}% tahan bertahan", "#16A34A"
        else:
            pill_cls, pill_txt, fill_col = "delta-flat", f"{item.delta:+.1f}% netral", "#94A3B8"

        factor_rows.append(
            f'<div class="factor-row">'
            f'<div class="factor-top">'
            f'<div class="factor-name">{item.label} <span class="factor-val">({item.value_str})</span></div>'
            f'<span class="delta-pill {pill_cls}">{pill_txt}</span>'
            f'</div>'
            f'<div class="factor-track"><div style="width: {bar_w:.1f}%; height: 100%; background-color: {fill_col}; border-radius: 999px;"></div></div>'
            f'</div>'
        )

    st.markdown(
        f'<div class="white-card">'
        f'<div class="card-kicker">FAKTOR PALING BERPENGARUH PADA PESERTA INI</div>'
        f'<p style="font-size: 0.81rem; color: #64748B; margin: 0 0 0.55rem 0;">Pengaruh nyata tiap input terhadap peluang pindah kerja dibandingkan kondisi rata-rata peserta.</p>'
        f'{"".join(factor_rows)}'
        f'</div>',
        unsafe_allow_html=True,
    )

    signal_cards = "".join(
        f'<div class="signal-item"><div class="signal-lbl">{lbl}</div><div class="signal-val">{val}</div><div class="{cls}">{tag}</div></div>'
        for lbl, val, cls, tag in build_profile_signals(profile)
    )
    hr_items = "".join(f"<li>{action}</li>" for action in hr_actions)
    st.markdown(
        f'<div class="apple-card">'
        f'<div class="card-kicker">RINGKASAN SINYAL PROFIL &amp; REKOMENDASI HRD</div>'
        f'<div class="signal-grid">{signal_cards}</div>'
        f'<div class="whatif-box">{whatif_html}</div>'
        f'<div style="font-weight: 700; color: #0F172A; font-size: 0.85rem; margin-top: 0.8rem;">Rekomendasi Tindakan HRD</div>'
        f'<ul class="hr-list">{hr_items}</ul>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_prediction_tab(pipeline, metadata: dict) -> None:
    choices = metadata["cat_choices"]
    opsi_gender = choices["jenis_kelamin"] + ["Tidak Diketahui"]
    opsi_jurusan = choices["jurusan"] + ["Tidak Diketahui"]
    opsi_ukuran = ["Tidak Diketahui"] + choices["ukuran_perusahaan"]
    opsi_tipe = ["Tidak Diketahui"] + choices["tipe_perusahaan"]

    col_form, col_result = st.columns([1.22, 1.0], gap="large")

    with col_form:
        p1, p2, p3 = st.columns([1.15, 1.25, 0.85], gap="small")
        with p1:
            st.button("Simulasi Risiko Pindah", on_click=apply_preset, args=("high_risk",), width="stretch")
        with p2:
            st.button("Simulasi Cenderung Bertahan", on_click=apply_preset, args=("low_risk",), width="stretch")
        with p3:
            st.button("Reset Default", on_click=apply_preset, args=("default",), width="stretch")

        with st.form("form_prediksi_peserta"):
            st.markdown('<div class="section-label">1. Profil &amp; Latar Belakang</div>', unsafe_allow_html=True)
            f1a, f1b = st.columns(2, gap="medium")
            with f1a:
                jenis_kelamin = st.selectbox("Jenis Kelamin", opsi_gender, key="input_jenis_kelamin")
                jurusan = st.selectbox("Bidang Jurusan", opsi_jurusan, key="input_jurusan")
                indeks_pembangunan_kota = st.slider(
                    "Indeks Pembangunan Kota (0.40 - 1.00)",
                    min_value=0.40, max_value=1.00, step=0.01,
                    key="input_indeks_pembangunan_kota",
                    help="Skala tingkat kemajuan ekonomi wilayah asal peserta.",
                )
            with f1b:
                pendidikan = st.selectbox("Pendidikan Terakhir", choices["pendidikan"], key="input_pendidikan")
                status_kuliah = st.selectbox("Status Perkuliahan", choices["status_kuliah"], key="input_status_kuliah")
                sertifikasi_it = st.selectbox("Sertifikasi IT yang Dimiliki", choices["sertifikasi_it"], key="input_sertifikasi_it")

            st.markdown('<div class="section-label">2. Pengalaman &amp; Kondisi Perusahaan</div>', unsafe_allow_html=True)
            f2a, f2b = st.columns(2, gap="medium")
            with f2a:
                pengalaman_relevan = st.selectbox("Pengalaman Kerja Relevan", choices["pengalaman_relevan"], key="input_pengalaman_relevan")
                lama_pengalaman_thn = st.number_input(
                    "Lama Pengalaman Kerja (Tahun)",
                    min_value=0.0, max_value=25.0, step=0.5,
                    key="input_lama_pengalaman_thn",
                    help="Isi 0.5 untuk < 1 tahun, atau 21 untuk > 20 tahun.",
                )
                ukuran_perusahaan = st.selectbox(
                    "Ukuran Perusahaan Saat Ini",
                    opsi_ukuran,
                    key="input_ukuran_perusahaan",
                    help="Pilih 'Tidak Diketahui' jika peserta belum bekerja atau fresh graduate.",
                )
            with f2b:
                jeda_pindah_kerja_thn = st.number_input(
                    "Jeda Pindah Kerja Terakhir (Tahun)",
                    min_value=0.0, max_value=5.0, step=1.0,
                    key="input_jeda_pindah_kerja_thn",
                    help="0 = Belum pernah pindah kerja, 5 = Lebih dari 4 tahun.",
                )
                tipe_perusahaan = st.selectbox("Tipe Perusahaan Saat Ini", opsi_tipe, key="input_tipe_perusahaan")
                jarak_rumah_ke_kantor_km = st.number_input(
                    "Jarak Rumah ke Kantor (km)",
                    min_value=0.0, max_value=100.0, step=1.0,
                    key="input_jarak_rumah_ke_kantor_km",
                )

            st.markdown('<div class="section-label">3. Pelatihan, Kepuasan, &amp; Kompensasi</div>', unsafe_allow_html=True)
            f3a, f3b = st.columns(2, gap="medium")
            with f3a:
                skor_kepuasan_kerja = st.slider(
                    "Skor Kepuasan Kerja (20 - 100)",
                    min_value=20.0, max_value=100.0, step=0.5,
                    key="input_skor_kepuasan_kerja",
                )
                persentase_kenaikan_gaji = st.number_input(
                    "Persentase Kenaikan Gaji (%)",
                    min_value=0.0, max_value=30.0, step=0.5,
                    key="input_persentase_kenaikan_gaji",
                )
                jam_pelatihan = st.number_input(
                    "Total Jam Pelatihan",
                    min_value=1.0, max_value=500.0, step=1.0,
                    key="input_jam_pelatihan",
                )
                skor_tes_awal = st.number_input(
                    "Skor Tes Awal (0 - 100)",
                    min_value=0.0, max_value=100.0, step=1.0,
                    key="input_skor_tes_awal",
                )
            with f3b:
                akses_lamaran_linkedin = st.selectbox(
                    "Frekuensi Akses Lowongan LinkedIn",
                    choices["akses_lamaran_linkedin"],
                    key="input_akses_lamaran_linkedin",
                )
                estimasi_gaji_bulanan_juta = st.number_input(
                    "Estimasi Gaji Bulanan (Juta Rp)",
                    min_value=0.0, max_value=60.0, step=0.5,
                    key="input_estimasi_gaji_bulanan_juta",
                )
                jumlah_modul_selesai = st.number_input(
                    "Jumlah Modul Selesai",
                    min_value=0, max_value=50, step=1,
                    key="input_jumlah_modul_selesai",
                )

            submitted = st.form_submit_button("Jalankan Prediksi", type="primary", width="stretch")

    if submitted:
        st.session_state["predicted_profile"] = {
            "indeks_pembangunan_kota": indeks_pembangunan_kota,
            "lama_pengalaman_thn": lama_pengalaman_thn,
            "jeda_pindah_kerja_thn": jeda_pindah_kerja_thn,
            "jam_pelatihan": jam_pelatihan,
            "skor_tes_awal": skor_tes_awal,
            "jumlah_modul_selesai": jumlah_modul_selesai,
            "skor_kepuasan_kerja": skor_kepuasan_kerja,
            "persentase_kenaikan_gaji": persentase_kenaikan_gaji,
            "jarak_rumah_ke_kantor_km": jarak_rumah_ke_kantor_km,
            "estimasi_gaji_bulanan_juta": estimasi_gaji_bulanan_juta,
            "jenis_kelamin": jenis_kelamin,
            "pengalaman_relevan": pengalaman_relevan,
            "status_kuliah": status_kuliah,
            "pendidikan": pendidikan,
            "jurusan": jurusan,
            "ukuran_perusahaan": ukuran_perusahaan,
            "tipe_perusahaan": tipe_perusahaan,
            "akses_lamaran_linkedin": akses_lamaran_linkedin,
            "sertifikasi_it": sertifikasi_it,
        }
        st.session_state["preset_notice"] = None

    with col_result:
        if st.session_state["predicted_profile"] is None:
            render_waiting_panel(metadata["best_model_metrics"], st.session_state["preset_notice"])
        else:
            render_prediction_panel(pipeline, st.session_state["predicted_profile"])


def render_evaluation_tab(metadata: dict) -> None:
    metrics = metadata["best_model_metrics"]
    kpis = [
        ("AKURASI DATA TEST", f"{metrics['accuracy'] * 100:.2f}%", "Dari 3.832 data test bebas duplikat"),
        ("PRECISION (PINDAH)", f"{metrics['precision'] * 100:.2f}%", "Ketepatan tebakan peserta pindah"),
        ("RECALL (PINDAH)", f"{metrics['recall'] * 100:.2f}%", "Cakupan deteksi peserta pindah"),
        ("F1-SCORE HARMONIK", f"{metrics['f1'] * 100:.2f}%", "Metrik utama penyeimbang kelas"),
    ]
    for col_box, (kicker, val, sub) in zip(st.columns(4), kpis):
        with col_box:
            st.markdown(
                f'<div class="apple-card">'
                f'<div class="card-kicker">{kicker}</div>'
                f'<div class="card-value">{val}</div>'
                f'<div class="card-sub">{sub}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Matriks Perbandingan 9 Model (3 Kategori x 3 Skenario)")
    df_eval = pd.DataFrame(metadata["eval_9_models"])
    st.dataframe(
        df_eval.style.format({"Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}", "F1-Score": "{:.2%}"}),
        width="stretch",
        hide_index=True,
    )

    col_chart, col_notes = st.columns([1.35, 1.0], gap="large")
    with col_chart:
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        fig.patch.set_facecolor("#FBFBFD")
        ax.set_facecolor("#FBFBFD")

        scenarios = df_eval["Skenario"].unique()
        categories = df_eval["Kategori Model"].unique()
        x_pos = np.arange(len(categories))
        bar_width = 0.25
        colors = ["#F59E0B", "#16A34A", "#0052CC"]

        for idx, scenario in enumerate(scenarios):
            sub_df = df_eval[df_eval["Skenario"] == scenario]
            vals = [sub_df[sub_df["Kategori Model"] == cat]["F1-Score"].values[0] * 100 for cat in categories]
            bars = ax.bar(x_pos + (idx - 1) * bar_width, vals, bar_width, label=scenario, color=colors[idx], edgecolor="#FFFFFF", linewidth=0.6)
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, height + 1.4, f"{height:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(["Konvensional\n(LogReg)", "Bagging\n(Random Forest)", "Voting\n(LR + KNN + DT)"], fontsize=9.5)
        ax.set_ylim(0.0, 105.0)
        ax.set_ylabel("F1-Score (%)", fontweight="bold")
        ax.set_title("Perbandingan F1-Score Antar 9 Model", fontweight="bold", pad=12, color="#0F172A")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right", fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_notes:
        st.markdown(
            '<div class="apple-card">'
            '<div class="card-kicker" style="margin-bottom: 0.7rem;">ANALISIS PEMILIHAN MODEL TERBAIK</div>'
            '<div style="font-weight: 700; font-size: 0.9rem; color: #0F172A; margin-bottom: 0.2rem;">1. Mengapa Direct Modeling Random Forest Tinggi (F1 88.90%)</div>'
            '<p style="font-size: 0.88rem; line-height: 1.5; color: #475569; margin-bottom: 0.8rem;">Data mentah masih menyimpan 5.842 baris duplikat (hanya dibedakan oleh <code>id_peserta</code>) yang terbelah ke train sekaligus test, serta kolom bocoran <code>sudah_ajukan_resign</code>.</p>'
            '<div style="font-weight: 700; font-size: 0.9rem; color: #0F172A; margin-bottom: 0.2rem;">2. Dampak Pembersihan Data &amp; SMOTE Khusus Train</div>'
            '<p style="font-size: 0.88rem; line-height: 1.5; color: #475569; margin-bottom: 0.8rem;">Setelah 5.842 duplikat dan 7 kolom bermasalah dihapus (tersisa 19.158 peserta unik), evaluasi menjadi objektif. SMOTE pada data train menaikkan Recall Logistic Regression dari 36.87% ke 78.53%.</p>'
            '<div style="font-weight: 700; font-size: 0.9rem; color: #0F172A; margin-bottom: 0.2rem;">3. Model Terbaik (Tuned Random Forest)</div>'
            '<p style="font-size: 0.88rem; line-height: 1.5; color: #475569; margin-bottom: 0;">Meraih Accuracy <strong>85.31%</strong>, Precision <strong>69.68%</strong>, Recall <strong>72.67%</strong>, dan F1-Score tertinggi <strong>71.14%</strong> pada data bersih bebas kebocoran.</p>'
            '</div>',
            unsafe_allow_html=True,
        )


def render_feature_tab(metadata: dict) -> None:
    col_imp, col_desc = st.columns([1.25, 1.0], gap="large")

    with col_imp:
        st.markdown("### Top 10 Faktor Penentu Keinginan Pindah Kerja")
        df_imp = pd.DataFrame(metadata["top10_importance"]).sort_values(by="Tingkat Kepentingan", ascending=True)

        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        fig.patch.set_facecolor("#FBFBFD")
        ax.set_facecolor("#FBFBFD")

        bars = ax.barh(df_imp["Fitur"], df_imp["Tingkat Kepentingan"] * 100, color="#0052CC", height=0.62)
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.25, bar.get_y() + bar.get_height() / 2, f"{width:.2f}%", va="center", fontsize=9, fontweight="bold", color="#0F172A")

        ax.set_xlabel("Kontribusi Keputusan Model (%)", fontweight="bold")
        ax.set_xlim(0, df_imp["Tingkat Kepentingan"].max() * 100 + 2.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", color="#E2E8F0", linewidth=0.7)
        ax.set_axisbelow(True)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_desc:
        st.markdown("### Ringkasan Pembersihan Data (Preprocessing)")
        st.markdown(
            '<div class="apple-card">'
            '<div class="card-kicker" style="margin-bottom: 0.7rem;">PENANGANAN ANOMALI DATASET</div>'
            '<div style="font-weight: 700; font-size: 0.9rem; color: #0F172A; margin-bottom: 0.2rem;">Penghapusan 5.842 Duplikat &amp; 7 Kolom</div>'
            '<p style="font-size: 0.88rem; line-height: 1.5; color: #475569; margin-bottom: 0.8rem;">Baris duplikat tersembunyi di balik nomor <code>id_peserta</code> dihapus (tersisa 19.158 peserta unik) bersama 7 kolom ID, noise, dan kebocoran <code>sudah_ajukan_resign</code>.</p>'
            '<div style="font-weight: 700; font-size: 0.9rem; color: #0F172A; margin-bottom: 0.2rem;">Standarisasi Format Teks &amp; Nilai Error</div>'
            '<p style="font-size: 0.88rem; line-height: 1.5; color: #475569; margin-bottom: 0.8rem;">Nilai <code>Oct-49</code> (1.935 baris) dikembalikan menjadi <code>10-49</code>, kapitalisasi diseragamkan, dan 263 angka error diubah ke NaN sebelum imputasi.</p>'
            '<div style="font-weight: 700; font-size: 0.9rem; color: #0F172A; margin-bottom: 0.2rem;">Penanganan Nilai Kosong</div>'
            '<p style="font-size: 0.88rem; line-height: 1.5; color: #475569; margin-bottom: 0;">Kolom kategorikal kosong diisi label <code>Tidak Diketahui</code> agar sinyal pelamar belum bekerja (~41% pindah) tetap terbaca, sedangkan kolom numerik kosong diisi median data train.</p>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Spesifikasi 19 Fitur Input Aktif Model")
    st.dataframe(pd.DataFrame(FEATURE_SPECS, columns=["Nama Fitur", "Tipe & Rentang", "Keterangan"]), width="stretch", hide_index=True)


def main() -> None:
    st.markdown(STYLES, unsafe_allow_html=True)
    try:
        model_pipeline, metadata = load_artifacts()
    except Exception as exc:
        st.error(f"Gagal memuat model: {exc}")
        st.stop()

    init_session_state()
    render_header()

    tab_prediksi, tab_evaluasi, tab_fitur = st.tabs([
        "Prediksi Peserta",
        "Evaluasi 9 Model",
        "Faktor Penentu & Informasi Fitur",
    ])
    with tab_prediksi:
        render_prediction_tab(model_pipeline, metadata)
    with tab_evaluasi:
        render_evaluation_tab(metadata)
    with tab_fitur:
        render_feature_tab(metadata)


if __name__ == "__main__":
    main()
