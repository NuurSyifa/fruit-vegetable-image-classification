from pathlib import Path
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

# ------------------------- CONFIG -------------------------
st.set_page_config(
    page_title="FreshCheck | Produce Intelligence",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
ARTIFACT_DIR = BASE_DIR / "artifacts"

CNN_PATH = MODEL_DIR / "cnn_model.keras"
MOBILE_PATH = MODEL_DIR / "mobilenetv2_model.keras"
CLASS_PATHS = [
    ARTIFACT_DIR / "class_names.json",
    MODEL_DIR / "class_names.json",
]
METRIC_PATHS = [
    ARTIFACT_DIR / "model_comparison.csv",
    MODEL_DIR / "model_comparison.csv",
]
IMAGE_SIZE = (128, 128)

CHART_COLORS = ["#c9f36a", "#58a67c", "#e9a45c", "#89c2d9", "#d9829b"]

# ------------------------- STYLE -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#10231c; --muted:#9eafa4; --lime:#c9f36a; --line:rgba(224,241,229,.12); }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(circle at 82% 2%, #1d3f2f 0, #0d1e17 34%, #09130f 74%); color:#eef5ed; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0d1d16 0%,#08120e 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] * { color:#eaf3e9; }
.block-container { padding-top:1.9rem; padding-bottom:3.2rem; max-width:1480px; }
h1,h2,h3 { font-family:'Manrope',sans-serif; letter-spacing:-.035em; }

.hero {
  padding:30px 34px;
  border:1px solid rgba(201,243,106,.22);
  border-radius:26px;
  background:linear-gradient(120deg,rgba(37,82,56,.94),rgba(16,41,29,.88));
  position:relative;
  overflow:hidden;
  box-shadow:0 20px 50px rgba(0,0,0,.28);
}
.hero:after {
  content:'✳';
  position:absolute;
  right:32px;
  top:-50px;
  font-size:200px;
  color:rgba(201,243,106,.07);
  pointer-events:none;
}
.eyebrow { color:var(--lime); text-transform:uppercase; letter-spacing:.18em; font-size:11px; font-weight:700; }
.hero h1 { font-size:clamp(32px,4vw,54px); line-height:1.05; margin:12px 0; color:#f4f8ef; }
.hero p { color:#c5d6c8; max-width:660px; font-size:15.5px; line-height:1.6; margin:0; }

.metric-card {
  background:linear-gradient(150deg,rgba(25,52,39,.92),rgba(15,32,24,.92));
  border:1px solid var(--line);
  border-radius:20px;
  padding:20px 22px;
  min-height:122px;
  transition:transform .18s ease, border-color .18s ease;
}
.metric-card:hover { transform:translateY(-2px); border-color:rgba(201,243,106,.35); }
.metric-label { color:#9eafa4; font-size:11.5px; text-transform:uppercase; letter-spacing:.12em; font-weight:600; }
.metric-value { color:#f4f8ef; font-family:'Manrope',sans-serif; font-size:32px; font-weight:800; margin-top:6px; line-height:1.1; }
.metric-note { color:#b2cf84; font-size:12px; margin-top:6px; }

.section-kicker { color:var(--lime); font-size:11px; letter-spacing:.17em; font-weight:700; text-transform:uppercase; margin-bottom:4px; }
.panel {
  background:rgba(18,40,29,.82);
  border:1px solid var(--line);
  border-radius:20px;
  padding:22px;
  box-shadow:0 10px 28px rgba(0,0,0,.18);
}
.panel h3 { margin:6px 0 6px; font-size:20px; }

.result-fresh {
  border-left:4px solid #c9f36a;
  background:linear-gradient(90deg,rgba(201,243,106,.14),rgba(18,40,29,.65));
  padding:16px 20px;
  border-radius:14px;
  border-top:1px solid rgba(201,243,106,.18);
  border-right:1px solid rgba(201,243,106,.12);
  border-bottom:1px solid rgba(201,243,106,.12);
}
.result-stale {
  border-left:4px solid #e9a45c;
  background:linear-gradient(90deg,rgba(233,164,92,.16),rgba(18,40,29,.65));
  padding:16px 20px;
  border-radius:14px;
  border-top:1px solid rgba(233,164,92,.22);
  border-right:1px solid rgba(233,164,92,.12);
  border-bottom:1px solid rgba(233,164,92,.12);
}
.meta-pill {
  display:inline-block;
  margin-top:8px;
  padding:3px 10px;
  border-radius:999px;
  background:rgba(244,248,239,.08);
  color:#d3e2d6;
  font-size:11.5px;
}
.small-muted { color:#9eafa4; font-size:12.5px; line-height:1.55; margin:0; }

div[data-testid="stMetric"] {
  background:linear-gradient(150deg,#162e22,#102119);
  border:1px solid var(--line);
  padding:14px 18px;
  border-radius:16px;
}
div[data-testid="stMetricLabel"] { color:#a9b9ad; }
div[data-testid="stMetricValue"] { color:#f3f7ed; }

.stButton button, .stDownloadButton button {
  border-radius:12px;
  border:1px solid rgba(201,243,106,.4);
  background:#c9f36a;
  color:#112016;
  font-weight:700;
  padding:.58rem 1rem;
}
.stButton button:hover, .stDownloadButton button:hover {
  background:#dcff8b;
  color:#112016;
  border-color:#dcff8b;
}
[data-testid="stFileUploader"] {
  border:1.5px dashed rgba(201,243,106,.42);
  border-radius:18px;
  background:rgba(15,34,24,.68);
  padding:14px;
}
hr { border-color:var(--line); }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# ------------------------- DATA / MODEL HELPERS -------------------------
def first_existing(paths):
    return next((p for p in paths if p.exists()), None)


@st.cache_data
def load_class_names():
    path = first_existing(CLASS_PATHS)
    if not path:
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if "class_names" in data:
                data = data["class_names"]
            else:
                data = [v for _, v in sorted(data.items(), key=lambda x: str(x[0]))]
        return [str(x) for x in data]
    except Exception:
        return []


@st.cache_data
def load_metrics():
    path = first_existing(METRIC_PATHS)
    if not path:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


@st.cache_resource(show_spinner="Memuat model deep learning...")
def load_model(path_string):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow belum terpasang di environment ini. "
            "Gunakan Python 3.11 atau 3.12 dan pastikan requirements.txt terinstall."
        ) from exc
    return tf.keras.models.load_model(path_string, compile=False)


def predict_one(model, image):
    img = image.convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    pred = np.asarray(model.predict(arr, verbose=0))[0]
    return pred


def pretty_label(label):
    return str(label).replace("_", " ").replace("-", " ").title()


def is_stale_label(label):
    low = str(label).lower()
    return any(k in low for k in ["stale", "rotten", "spoiled", "decay", "busuk", "tidak segar", "not fresh"])


def model_available(path):
    return path.exists()


def metric_column(df, options):
    lower = {str(c).lower(): c for c in df.columns}
    for option in options:
        if option.lower() in lower:
            return lower[option.lower()]
    for c in df.columns:
        if any(o.lower() in str(c).lower() for o in options):
            return c
    return None


def style_plotly(fig, height=340, x_range=None, y_range=None, showlegend=True):
    fig.update_layout(
        height=height,
        showlegend=showlegend,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(12,26,19,.45)",
        font=dict(family="DM Sans, sans-serif", color="#e4efe7"),
        margin=dict(l=12, r=14, t=48, b=12),
    )
    fig.update_xaxes(gridcolor="rgba(224,241,229,.09)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(224,241,229,.09)", zeroline=False)
    if x_range is not None:
        fig.update_xaxes(range=x_range)
    if y_range is not None:
        fig.update_yaxes(range=y_range)
    return fig


def show_metric_cards(metrics):
    if metrics.empty:
        st.info("File model_comparison.csv belum ditemukan. Salin file hasil evaluasi dari folder artifacts.")
        return

    model_col = metric_column(metrics, ["model", "nama_model"])
    acc_col = metric_column(metrics, ["accuracy", "test_accuracy"])
    f1_col = metric_column(metrics, ["macro_f1", "f1_macro", "f1"])
    p_col = metric_column(metrics, ["macro_precision", "precision_macro"])
    r_col = metric_column(metrics, ["macro_recall", "recall_macro"])

    st.dataframe(metrics, use_container_width=True, hide_index=True)

    if model_col is None:
        return

    chart_cols = st.columns(2 if (acc_col and any([p_col, r_col, f1_col])) else 1, gap="large")

    if acc_col:
        chart = metrics[[model_col, acc_col]].copy()
        chart[acc_col] = pd.to_numeric(chart[acc_col], errors="coerce")
        chart = chart.dropna()
        if not chart.empty:
            with chart_cols[0]:
                fig = px.bar(
                    chart,
                    x=model_col,
                    y=acc_col,
                    color=model_col,
                    text_auto=".3f",
                    title="Akurasi pada data test",
                    template="plotly_dark",
                    color_discrete_sequence=CHART_COLORS,
                )
                style_plotly(fig, height=330, y_range=[0, 1.08], showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

    selected = [c for c in [p_col, r_col, f1_col] if c]
    if selected:
        plot_df = metrics[[model_col] + selected].copy()
        for c in selected:
            plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")
        long_df = plot_df.melt(id_vars=model_col, var_name="Metrik", value_name="Skor").dropna()
        if not long_df.empty:
            target_col = chart_cols[1] if (acc_col and len(chart_cols) > 1) else chart_cols[0]
            with target_col:
                fig = px.bar(
                    long_df,
                    x="Metrik",
                    y="Skor",
                    color=model_col,
                    barmode="group",
                    text_auto=".3f",
                    title="Perbandingan metrik evaluasi",
                    template="plotly_dark",
                    color_discrete_sequence=CHART_COLORS,
                )
                style_plotly(fig, height=330, y_range=[0, 1.08], showlegend=True)
                st.plotly_chart(fig, use_container_width=True)


# ------------------------- SIDEBAR -------------------------
class_names = load_class_names()
metrics = load_metrics()

with st.sidebar:
    st.markdown("## 🍃 FreshCheck")
    st.caption("PRODUCE INTELLIGENCE / DEEP LEARNING")
    page = st.radio(
        "NAVIGASI",
        ["Beranda", "Klasifikasi gambar", "Perbandingan model", "Dataset Explorer", "Tentang proyek"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**STATUS MODEL**")
    cnn_ok = model_available(CNN_PATH)
    mob_ok = model_available(MOBILE_PATH)
    st.markdown(f"{'🟢' if cnn_ok else '🟡'} CNN · {'Siap' if cnn_ok else 'Belum ada file'}")
    st.markdown(f"{'🟢' if mob_ok else '🟡'} MobileNetV2 · {'Siap' if mob_ok else 'Belum ada file'}")
    st.markdown("---")
    st.caption("Alat klasifikasi untuk penelitian dan edukasi. Bukan pengganti pemeriksaan ahli pangan.")


# ------------------------- PAGE: HOME -------------------------
if page == "Beranda":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">AI-powered food quality screening</div>
      <h1>Know your produce.<br><span style="color:#c9f36a">Choose with confidence.</span></h1>
      <p>FreshCheck membandingkan model CNN dan MobileNetV2 untuk mengklasifikasikan citra buah dan sayuran ke dalam kategori segar dan tidak segar.</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    total_models = int(CNN_PATH.exists()) + int(MOBILE_PATH.exists())
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Model tersedia</div><div class="metric-value">{total_models}/2</div><div class="metric-note">CNN & MobileNetV2</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Jumlah kelas</div><div class="metric-value">{len(class_names) if class_names else "—"}</div><div class="metric-note">Diambil dari class_names.json</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Metrik evaluasi</div><div class="metric-value">{len(metrics.columns) if not metrics.empty else "—"}</div><div class="metric-note">Kolom pada hasil evaluasi</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="section-kicker">START HERE</div>', unsafe_allow_html=True)
    st.subheader("Dari foto menjadi insight.")
    a, b, c = st.columns(3, gap="medium")
    with a:
        st.markdown('<div class="panel"><div class="eyebrow">01 / UPLOAD</div><h3>Tambahkan foto</h3><p class="small-muted">Unggah citra buah atau sayuran dalam format JPG, JPEG, PNG, atau WEBP.</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel"><div class="eyebrow">02 / ANALYZE</div><h3>Jalankan model</h3><p class="small-muted">Bandingkan hasil CNN dan MobileNetV2 pada gambar yang sama.</p></div>', unsafe_allow_html=True)
    with c:
        st.markdown('<div class="panel"><div class="eyebrow">03 / REVIEW</div><h3>Baca hasilnya</h3><p class="small-muted">Lihat kelas prediksi, skor keyakinan, dan distribusi skor tiap kelas.</p></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("### Performa model pada data test")
    show_metric_cards(metrics)


# ------------------------- PAGE: CLASSIFY -------------------------
elif page == "Klasifikasi gambar":
    st.markdown('<div class="section-kicker">SMART SCAN / 01</div>', unsafe_allow_html=True)
    st.title("Freshness scanner")
    st.caption("Unggah satu gambar untuk memperoleh prediksi dari model yang sudah dilatih.")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        uploaded = st.file_uploader("Pilih gambar buah atau sayuran", type=["jpg", "jpeg", "png", "webp"])
        selected_models = st.multiselect(
            "Model yang digunakan",
            ["CNN", "MobileNetV2"],
            default=["CNN", "MobileNetV2"],
        )
        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption=f"Preview · {uploaded.name}", use_container_width=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Scan settings")
        st.markdown(f"**Resolusi input model**  \n{IMAGE_SIZE[0]} × {IMAGE_SIZE[1]} px")
        st.markdown(f"**Kelas terdeteksi**  \n{', '.join(pretty_label(x) for x in class_names) if class_names else 'Belum tersedia'}")
        st.markdown("**Output**  \nPrediksi kelas, skor keyakinan, dan grafik distribusi")
        st.markdown('</div>', unsafe_allow_html=True)
        st.write("")
        run = st.button(
            "✦  Analisis gambar",
            type="primary",
            use_container_width=True,
            disabled=not (uploaded and selected_models),
        )

    if uploaded and run:
        if not class_names:
            st.error("class_names.json belum ditemukan. Letakkan file tersebut di folder artifacts atau models.")
        else:
            image = Image.open(uploaded).convert("RGB")
            results = []
            for model_name in selected_models:
                path = CNN_PATH if model_name == "CNN" else MOBILE_PATH
                if not path.exists():
                    st.warning(f"File model {model_name} tidak ditemukan: {path}")
                    continue
                try:
                    t0 = time.perf_counter()
                    model = load_model(str(path))
                    scores = predict_one(model, image)
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    if len(scores) != len(class_names):
                        st.error(
                            f"Jumlah output {model_name} ({len(scores)}) tidak sama dengan jumlah kelas ({len(class_names)}). Periksa class_names.json."
                        )
                        continue
                    idx = int(np.argmax(scores))
                    results.append((model_name, idx, scores, elapsed_ms))
                except Exception as exc:
                    st.error(f"Gagal menjalankan {model_name}: {exc}")

            if results:
                st.markdown("---")
                st.markdown('<div class="section-kicker">SCAN RESULTS / 02</div>', unsafe_allow_html=True)
                cols = st.columns(len(results), gap="large")
                for col, (model_name, idx, scores, elapsed_ms) in zip(cols, results):
                    raw_label = class_names[idx]
                    label = pretty_label(raw_label)
                    confidence = float(scores[idx]) * 100
                    box_class = "result-stale" if is_stale_label(raw_label) else "result-fresh"
                    with col:
                        st.markdown(f"### {model_name}")
                        st.markdown(
                            f'<div class="{box_class}">'
                            f'<div class="small-muted">PREDIKSI TERATAS</div>'
                            f'<h2 style="margin:4px 0">{label}</h2>'
                            f'<b>{confidence:.2f}%</b> skor model<br>'
                            f'<span class="meta-pill">Inferensi {elapsed_ms:.0f} ms</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        chart_df = pd.DataFrame({
                            "Kelas": [pretty_label(x) for x in class_names],
                            "Skor": scores,
                        }).sort_values("Skor", ascending=True)
                        fig = px.bar(
                            chart_df,
                            x="Skor",
                            y="Kelas",
                            orientation="h",
                            text_auto=".1%",
                            title="Distribusi skor",
                            template="plotly_dark",
                            color="Skor",
                            color_continuous_scale=["#3b6e52", "#c9f36a"],
                        )
                        style_plotly(fig, height=290, x_range=[0, 1.05], showlegend=False)
                        fig.update_coloraxes(showscale=False)
                        st.plotly_chart(fig, use_container_width=True)

                record = {
                    "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "File": uploaded.name,
                }
                for name, idx, scores, elapsed_ms in results:
                    record[name] = pretty_label(class_names[idx])
                    record[f"{name} confidence"] = round(float(scores[idx]) * 100, 2)
                    record[f"{name} ms"] = round(elapsed_ms, 1)
                st.session_state.setdefault("history", []).append(record)
                st.caption(
                    "Catatan: skor model bukan jaminan kondisi sebenarnya. Hasil dipengaruhi kualitas foto, pencahayaan, dan kemiripan data dengan dataset pelatihan."
                )

    if st.session_state.get("history"):
        st.markdown("---")
        st.subheader("Riwayat prediksi sesi ini")
        hist = pd.DataFrame(st.session_state["history"])
        st.dataframe(hist, use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh riwayat CSV",
            hist.to_csv(index=False).encode("utf-8-sig"),
            "freshcheck_prediction_history.csv",
            "text/csv",
        )


# ------------------------- PAGE: COMPARE -------------------------
elif page == "Perbandingan model":
    st.markdown('<div class="section-kicker">MODEL ARENA / 02</div>', unsafe_allow_html=True)
    st.title("Dua arsitektur. Satu benchmark.")
    st.caption("Perbandingan menggunakan metrik evaluasi yang tersimpan dari notebook.")
    show_metric_cards(metrics)
    if metrics.empty:
        st.info("Belum ada hasil evaluasi. Pastikan model_comparison.csv sudah disalin ke folder artifacts.")
    st.markdown("---")
    st.subheader("Tentang metrik")
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        st.markdown('<div class="panel"><b>Accuracy</b><p class="small-muted">Proporsi seluruh prediksi yang benar.</p></div>', unsafe_allow_html=True)
    with m2:
        st.markdown('<div class="panel"><b>Macro Precision / Recall</b><p class="small-muted">Rata-rata performa tiap kelas dengan bobot yang sama.</p></div>', unsafe_allow_html=True)
    with m3:
        st.markdown('<div class="panel"><b>Macro F1</b><p class="small-muted">Rata-rata harmonik precision dan recall tiap kelas.</p></div>', unsafe_allow_html=True)


# ------------------------- PAGE: DATASET -------------------------
elif page == "Dataset Explorer":
    st.markdown('<div class="section-kicker">DATA INTELLIGENCE / 03</div>', unsafe_allow_html=True)
    st.title("Dataset explorer")
    st.caption("Ringkasan distribusi kelas berdasarkan file split hasil preprocessing.")
    split_files = ["train.csv", "val.csv", "test.csv"]
    frames = []
    for filename in split_files:
        p = ARTIFACT_DIR / filename
        if p.exists():
            try:
                df = pd.read_csv(p)
                df["split"] = filename.replace(".csv", "")
                frames.append(df)
            except Exception:
                pass
    if frames:
        all_df = pd.concat(frames, ignore_index=True)
        st.metric("Total gambar tercatat", f"{len(all_df):,}")
        possible_label = metric_column(all_df, ["label", "class", "class_name", "category"])
        if possible_label:
            counts = all_df[possible_label].astype(str).value_counts().rename_axis("Kelas").reset_index(name="Jumlah")
            fig = px.bar(
                counts,
                x="Kelas",
                y="Jumlah",
                color="Kelas",
                text="Jumlah",
                title="Distribusi gambar per kelas",
                template="plotly_dark",
                color_discrete_sequence=CHART_COLORS,
            )
            style_plotly(fig, height=360, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(counts, use_container_width=True, hide_index=True)
        else:
            st.dataframe(all_df.head(100), use_container_width=True)
    else:
        st.info("File train.csv, val.csv, dan test.csv belum ditemukan di folder artifacts. Halaman ini akan aktif setelah file split disalin.")
    st.markdown("---")
    st.subheader("Struktur data yang dibutuhkan")
    st.code(
        "artifacts/\n├── class_names.json\n├── model_comparison.csv\n├── train.csv        (opsional)\n├── val.csv          (opsional)\n└── test.csv         (opsional)",
        language="text",
    )


# ------------------------- PAGE: ABOUT -------------------------
else:
    st.markdown('<div class="section-kicker">PROJECT NOTES / 04</div>', unsafe_allow_html=True)
    st.title("Tentang FreshCheck")
    st.markdown("""
    FreshCheck merupakan aplikasi klasifikasi citra buah dan sayuran untuk memperkirakan kategori **segar** dan **tidak segar** menggunakan pendekatan deep learning.

    ### Tujuan
- Membangun model klasifikasi citra berbasis CNN.
- Menerapkan transfer learning menggunakan MobileNetV2.
- Membandingkan performa kedua model pada data uji yang sama.
- Menyajikan hasil eksperimen melalui antarmuka web interaktif.

    ### Teknologi
- Python dan TensorFlow / Keras
- Streamlit untuk aplikasi web
- Plotly untuk visualisasi metrik
- Pillow dan NumPy untuk pemrosesan citra

    ### Catatan penggunaan
    Aplikasi ini dibuat untuk keperluan penelitian dan edukasi. Prediksi model tidak menggantikan pemeriksaan langsung atau penilaian ahli. Foto yang buram, pencahayaan ekstrem, latar yang ramai, atau objek di luar cakupan dataset dapat menurunkan keandalan hasil.
    """)
    st.markdown("---")
    st.caption("FRESHCHECK · Deep Learning Final Project")
