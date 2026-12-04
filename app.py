"""
Animal Detection & Counting System
Sistem Deteksi dan Penghitung Hewan Menggunakan YOLO
UAS Praktikum Visi Komputer — Kelompok 4
"""

import io
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Animal Detection & Counting System",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
CUSTOM_MODEL_PATH = BASE_DIR / "models" / "best_animal_detector.pt"
COCO_MODEL_PATH = BASE_DIR / "yolo11n.pt"
DEMO_DIR = BASE_DIR / "demo_images"

# ─── COCO Animal Class IDs ──────────────────────────────────────────────────
COCO_ANIMAL_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
COCO_ANIMAL_NAMES = {
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}

PAGES = ["Beranda", "Deteksi Hewan", "Hasil Deteksi", "Tentang"]

if "page" not in st.session_state:
    st.session_state["page"] = "Beranda"

# ─── Custom CSS (Wildlife / Savanna Reserve Theme & Top Navbar) ─────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Lora:wght@600;700&display=swap');

/* Hide sidebar completely for clean top-navbar layout */
section[data-testid="stSidebar"],
[data-testid="collapsedControl"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background-color: transparent !important;
}

html, body {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #1c241e;
}

.stApp {
    background-color: #f5f2eb;
    color: #1c241e;
}

.block-container {
    padding-top: 4rem !important;
    padding-bottom: 6.5rem !important;
    max-width: 1160px;
}

/* ── Top Navbar ── */
.brand-title {
    font-family: 'Lora', Georgia, serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: #1b4332;
    line-height: 1.2;
    margin: 0;
}
.brand-sub {
    font-size: 0.78rem;
    color: #5e6960;
    margin: 0.1rem 0 0 0;
}
.nav-divider {
    border: none;
    border-top: 1px solid #dfd9cb;
    margin: 0.75rem 0 1.5rem 0;
}

/* Secondary (inactive nav) */
button[kind="secondary"] {
    background-color: #ffffff !important;
    color: #2f3b31 !important;
    border: 1px solid #ddd6c7 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}
button[kind="secondary"] p,
button[kind="secondary"] span {
    color: #2f3b31 !important;
}
button[kind="secondary"]:hover {
    background-color: #eaf2ec !important;
    color: #1b4332 !important;
    border-color: #9dc0a8 !important;
}
button[kind="secondary"]:hover p,
button[kind="secondary"]:hover span {
    color: #1b4332 !important;
}

/* Primary (active nav & main CTA) */
button[kind="primary"] {
    background-color: #1b4332 !important;
    color: #ffffff !important;
    border: 1px solid #1b4332 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 6px rgba(27, 67, 50, 0.2) !important;
}
button[kind="primary"] p,
button[kind="primary"] span {
    color: #ffffff !important;
}
button[kind="primary"]:hover {
    background-color: #143326 !important;
    border-color: #143326 !important;
}

/* ── Inputs & Widgets (ensure readable light surfaces) ── */
[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #1c241e !important;
    border: 1px solid #d5cebe !important;
    border-radius: 9px !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] div {
    color: #1c241e !important;
}

[data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff !important;
    border: 1.5px dashed #b9b19f !important;
    border-radius: 12px !important;
    color: #1c241e !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] div {
    color: #3d483f !important;
}

/* Alert boxes (st.info, st.warning, st.success) */
[data-testid="stAlert"] {
    border-radius: 10px !important;
}
[data-testid="stAlert"] p {
    color: #1c241e !important;
}

/* ── Editorial Hero / Page Title ── */
.hero-box {
    background: linear-gradient(120deg, #1b4332 0%, #26543f 65%, #345e3d 100%);
    border-radius: 16px;
    padding: 2.1rem 2.25rem;
    margin-bottom: 1.75rem;
    color: #f8f7f3;
    position: relative;
    overflow: hidden;
    border: 1px solid #163829;
}
.hero-box::after {
    content: "";
    position: absolute;
    right: -40px;
    bottom: -40px;
    width: 220px;
    height: 220px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(217, 155, 56, 0.22) 0%, rgba(217, 155, 56, 0) 70%);
    pointer-events: none;
}
.hero-kicker {
    display: inline-block;
    background: rgba(217, 155, 56, 0.2);
    color: #f6cf86;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.22rem 0.7rem;
    border-radius: 999px;
    margin-bottom: 0.7rem;
    letter-spacing: 0.4px;
}
.hero-box h1 {
    font-family: 'Lora', Georgia, serif;
    font-size: 2rem;
    font-weight: 700;
    margin: 0 0 0.45rem 0;
    color: #ffffff;
    letter-spacing: -0.3px;
}
.hero-box p {
    color: #dbe6df;
    font-size: 0.96rem;
    margin: 0;
    max-width: 680px;
    line-height: 1.55;
}

.page-title-bar {
    border-bottom: 1px solid #dfd9cb;
    padding-bottom: 0.9rem;
    margin-bottom: 1.5rem;
}
.page-title-bar h1 {
    font-family: 'Lora', Georgia, serif;
    font-size: 1.7rem;
    font-weight: 700;
    color: #1b4332;
    margin: 0 0 0.25rem 0;
}
.page-title-bar p {
    color: #5e6960;
    font-size: 0.93rem;
    margin: 0;
}

/* ── Stat Cards ── */
.metric-card {
    background: #ffffff;
    border: 1px solid #e3ddd0;
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 1px 4px rgba(28, 36, 30, 0.03);
}
.metric-label {
    color: #667168;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    margin-bottom: 0.35rem;
}
.metric-value {
    font-family: 'Lora', Georgia, serif;
    color: #1b4332;
    font-size: 1.75rem;
    font-weight: 700;
    line-height: 1.15;
}
.metric-accent {
    color: #b4690e;
    font-size: 0.8rem;
    font-weight: 500;
    margin-top: 0.25rem;
}

/* ── Surface Cards ── */
.surface-card {
    background: #ffffff;
    border: 1px solid #e3ddd0;
    border-radius: 12px;
    padding: 1.4rem 1.5rem;
    margin-bottom: 1rem;
}
.surface-card h3 {
    font-family: 'Lora', Georgia, serif;
    color: #1b4332;
    font-size: 1.08rem;
    font-weight: 700;
    margin: 0 0 0.5rem 0;
}
.surface-card p, .surface-card li {
    color: #49544b;
    font-size: 0.92rem;
    line-height: 1.65;
}

/* ── Section Heading ── */
.sec-head {
    font-family: 'Lora', Georgia, serif;
    color: #1c241e;
    font-size: 1.15rem;
    font-weight: 700;
    margin: 1.5rem 0 0.85rem 0;
}

/* ── Species Pill ── */
.species-badge {
    background: #ffffff;
    border: 1px solid #d9d2c3;
    border-left: 4px solid #b4690e;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.5rem;
}
.species-badge .sp-name {
    color: #1c241e;
    font-weight: 600;
    font-size: 0.93rem;
}
.species-badge .sp-count {
    background: #eaf2ec;
    color: #1b4332;
    font-weight: 700;
    font-size: 0.92rem;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
}

/* ── Download Buttons ── */
.stDownloadButton > button {
    background-color: #ffffff !important;
    color: #1b4332 !important;
    border: 1px solid #1b4332 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}
.stDownloadButton > button:hover {
    background-color: #eaf2ec !important;
}

/* ── Images & Tables ── */
[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid #e3ddd0;
}
[data-testid="stDataFrame"] {
    border-radius: 10px;
    border: 1px solid #e3ddd0;
    overflow: hidden;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1px solid #dfd9cb;
}
.stTabs [data-baseweb="tab"] {
    color: #5e6960;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    color: #1b4332 !important;
    border-bottom-color: #1b4332 !important;
}

/* ── Footer & Bottom Grass Border ── */
.site-footer {
    text-align: center;
    color: #5e6960;
    font-size: 0.8rem;
    padding: 1.5rem 0 1.2rem 0;
    border-top: 1px solid #dfd9cb;
    margin-top: 2.5rem;
}

.grass-footer-strip {
    position: fixed;
    left: 0;
    bottom: 0;
    width: 100%;
    height: 68px;
    pointer-events: none;
    z-index: 99;
    background-repeat: repeat-x;
    background-position: bottom left;
    background-size: 280px 68px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 280 68' preserveAspectRatio='none'%3E%3Cpath d='M0,68 L0,46 Q8,22 18,46 Q24,14 34,44 Q42,20 50,48 Q58,10 68,46 Q78,24 88,48 Q98,12 108,45 Q118,22 128,48 Q138,14 148,46 Q158,20 168,48 Q178,10 188,45 Q198,22 208,47 Q218,14 228,46 Q238,22 248,47 Q258,12 268,46 Q274,26 280,46 L280,68 Z' fill='%2352b788' opacity='0.85'/%3E%3Cpath d='M0,68 L0,52 Q12,24 22,52 Q30,18 42,50 Q52,26 62,52 Q74,16 84,50 Q94,28 104,52 Q116,18 126,50 Q136,26 146,52 Q158,14 170,50 Q180,26 190,52 Q202,16 214,50 Q224,26 234,52 Q246,18 258,50 Q268,26 280,52 L280,68 Z' fill='%2340916c' opacity='0.92'/%3E%3Cpath d='M0,68 L0,56 Q6,36 14,56 Q22,30 30,56 Q38,38 46,56 Q56,28 66,56 Q74,38 82,56 Q92,30 102,56 Q110,38 118,56 Q128,28 138,56 Q146,38 154,56 Q164,30 174,56 Q182,38 190,56 Q200,28 210,56 Q218,38 226,56 Q236,30 246,56 Q254,38 262,56 Q270,32 280,56 L280,68 Z' fill='%231b4332'/%3E%3C/svg%3E");
}
</style>
""",
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_model(model_choice: str = "custom"):
    """Load YOLO model — Custom Animal Detector or COCO Pretrained."""
    from ultralytics import YOLO

    if model_choice == "custom" and CUSTOM_MODEL_PATH.exists():
        return YOLO(str(CUSTOM_MODEL_PATH)), "custom"

    if model_choice == "coco":
        path = str(COCO_MODEL_PATH) if COCO_MODEL_PATH.exists() else "yolo11n.pt"
        return YOLO(path), "coco"

    if CUSTOM_MODEL_PATH.exists():
        return YOLO(str(CUSTOM_MODEL_PATH)), "custom"
    if COCO_MODEL_PATH.exists():
        return YOLO(str(COCO_MODEL_PATH)), "coco"
    return YOLO("yolo11n.pt"), "coco"


def is_animal_class(cls_id: int, model_type: str) -> bool:
    """Pastikan hanya objek kategori hewan yang dihitung."""
    if model_type == "coco":
        return int(cls_id) in COCO_ANIMAL_IDS
    return True


def run_detection(image_np: np.ndarray, confidence: float, model_choice: str = "custom"):
    """Run YOLO detection and filter animal-only results."""
    model, model_type = load_model(model_choice)

    # Ultralytics mengharapkan format BGR untuk input numpy array
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    results = model.predict(
        source=image_bgr,
        conf=confidence,
        iou=0.55,
        agnostic_nms=False,
        imgsz=1024 if model_type == "custom" else 640,
        verbose=False,
    )
    result = results[0]

    detections = []
    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names.get(cls_id, f"class_{cls_id}")
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            if is_animal_class(cls_id, model_type):
                detections.append(
                    {
                        "class_id": cls_id,
                        "name": cls_name.capitalize(),
                        "confidence": conf,
                        "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                    }
                )

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


def draw_detections(image_np: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Draw wildlife-themed bounding boxes, labels, and confidence on the image."""
    img = image_np.copy()
    h, w = img.shape[:2]

    base = max(w, h)
    thickness = max(2, int(base / 420))
    font_scale = max(0.5, base / 1300)
    padding = max(4, int(base / 260))

    palette = [
        (27, 94, 58),     # deep forest green
        (194, 106, 10),   # savanna amber
        (180, 62, 34),    # terracotta
        (21, 101, 112),   # river teal
        (93, 64, 55),     # earth brown
        (55, 81, 126),    # dusk slate
    ]

    unique_names = list({d["name"] for d in detections})
    color_map = {name: palette[i % len(palette)] for i, name in enumerate(unique_names)}

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = color_map[det["name"]]
        label = f'{det["name"]} {det["confidence"] * 100:.1f}%'

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        if y1 < th + 2 * padding + 4:
            lbl_top = max(0, y1)
            lbl_bot = min(h, lbl_top + th + 2 * padding)
            text_y = lbl_top + th + padding
        else:
            lbl_top = max(0, y1 - th - 2 * padding)
            lbl_bot = y1
            text_y = y1 - padding

        cv2.rectangle(img, (x1, lbl_top), (min(w, x1 + tw + 2 * padding), lbl_bot), color, -1)
        cv2.putText(
            img,
            label,
            (x1 + padding, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return img


def image_to_bytes(image_np: np.ndarray, fmt: str = "PNG") -> bytes:
    """Convert numpy image (RGB) to bytes for download."""
    img_pil = Image.fromarray(image_np)
    buf = io.BytesIO()
    img_pil.save(buf, format=fmt)
    return buf.getvalue()


def render_metric(col, label: str, value, note: str = ""):
    note_html = f'<div class="metric-accent">{note}</div>' if note else ""
    col.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_model_options():
    options = {}
    if CUSTOM_MODEL_PATH.exists():
        options["Custom — African Wildlife (4 Spesies)"] = "custom"
    options["YOLOv11n — COCO Pretrained (10 Spesies)"] = "coco"
    return options


# ═══════════════════════════════════════════════════════════════════════════
# Top Navigation Bar
# ═══════════════════════════════════════════════════════════════════════════

nav_left, nav_right = st.columns([2.2, 3.8], vertical_alignment="center")
with nav_left:
    st.markdown(
        """
        <div>
            <div class="brand-title">Animal Detection &amp; Counting</div>
            <div class="brand-sub">Sistem Pemantauan Satwa Berbasis YOLO</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with nav_right:
    btn_cols = st.columns(len(PAGES))
    for col, p_name in zip(btn_cols, PAGES):
        is_active = st.session_state["page"] == p_name
        if col.button(
            p_name,
            key=f"nav_{p_name}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["page"] = p_name
            st.rerun()

st.markdown('<hr class="nav-divider">', unsafe_allow_html=True)

page = st.session_state["page"]
model_options = get_model_options()
if "selected_model_label" not in st.session_state or st.session_state["selected_model_label"] not in model_options:
    st.session_state["selected_model_label"] = list(model_options.keys())[0]


# ═══════════════════════════════════════════════════════════════════════════
# Page 1: Beranda (Dashboard)
# ═══════════════════════════════════════════════════════════════════════════

if page == "Beranda":
    st.markdown(
        """
        <div class="hero-box">
            <span class="hero-kicker">Computer Vision · Wildlife Monitoring</span>
            <h1>Animal Detection &amp; Counting System</h1>
            <p>
                Deteksi dan hitung populasi satwa dari foto lapangan maupun citra kamera pengawas secara otomatis
                menggunakan arsitektur YOLO (You Only Look Once).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_detected = st.session_state.get("total_detected", 0)
    total_species = st.session_state.get("total_species", 0)
    top_animal = st.session_state.get("top_animal", "—")
    images_processed = st.session_state.get("images_processed", 0)

    c1, c2, c3, c4 = st.columns(4)
    render_metric(c1, "Gambar Diproses", images_processed)
    render_metric(c2, "Total Hewan", total_detected)
    render_metric(c3, "Jenis Terdeteksi", total_species)
    render_metric(c4, "Spesies Dominan", top_animal)

    st.markdown('<div class="sec-head">Lingkup Satwa &amp; Lingkungan</div>', unsafe_allow_html=True)
    col_info, col_cta = st.columns([2.2, 1])
    with col_info:
        st.markdown(
            """
            <div class="surface-card">
                <h3>Dua Mode Model Deteksi</h3>
                <p>
                    Sistem menyediakan model <strong>Custom African Wildlife</strong> yang dilatih khusus untuk satwa sabana
                    (<em>buffalo, elephant, rhino, zebra</em>), serta model <strong>YOLOv11n COCO</strong> untuk hewan umum
                    seperti burung, kucing, anjing, kuda, domba, sapi, beruang, hingga jerapah.
                </p>
                <p style="margin-bottom:0;">
                    Setiap deteksi disaring agar hanya menghitung kategori hewan dan mencegah penghitungan ganda pada objek yang sama.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_cta:
        st.markdown(
            """
            <div class="surface-card">
                <h3>Mulai Pengujian</h3>
                <p>Unggah foto hewan atau gunakan gambar sabana demo untuk melihat hasil bounding box dan statistik.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Buka Halaman Deteksi", type="primary", use_container_width=True):
            st.session_state["page"] = "Deteksi Hewan"
            st.rerun()

    demo_files = sorted(DEMO_DIR.glob("*")) if DEMO_DIR.exists() else []
    if demo_files:
        st.markdown('<div class="sec-head">Sampel Citra Habitat Satwa</div>', unsafe_allow_html=True)
        g_cols = st.columns(min(len(demo_files), 4))
        for i, dfile in enumerate(demo_files[:4]):
            with g_cols[i]:
                st.image(
                    Image.open(dfile).convert("RGB"),
                    caption=dfile.stem.replace("_", " ").title(),
                    use_container_width=True,
                )


# ═══════════════════════════════════════════════════════════════════════════
# Page 2: Deteksi Hewan
# ═══════════════════════════════════════════════════════════════════════════

elif page == "Deteksi Hewan":
    st.markdown(
        """
        <div class="page-title-bar">
            <h1>Deteksi &amp; Penghitungan Hewan</h1>
            <p>Atur model serta confidence threshold, lalu unggah gambar atau pilih sampel demo.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Control bar (pengganti sidebar)
    ctrl1, ctrl2 = st.columns([1.4, 1.6])
    with ctrl1:
        selected_model_label = st.selectbox(
            "Model YOLO",
            list(model_options.keys()),
            index=list(model_options.keys()).index(st.session_state["selected_model_label"]),
            help="Pilih model Custom untuk satwa liar Afrika atau COCO Pretrained untuk hewan umum.",
        )
        st.session_state["selected_model_label"] = selected_model_label
        selected_model_key = model_options[selected_model_label]

    with ctrl2:
        confidence = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.35,
            step=0.05,
            help="Ambang batas minimum tingkat keyakinan deteksi.",
        )

    tab_upload, tab_demo = st.tabs(["Unggah Gambar", "Gambar Demo"])
    input_image = None

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Pilih gambar (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded_file is not None:
            input_image = Image.open(uploaded_file).convert("RGB")
            st.session_state.pop("demo_selected", None)
            st.caption(f"File: {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")

    with tab_demo:
        demo_files = sorted(DEMO_DIR.glob("*")) if DEMO_DIR.exists() else []
        if demo_files:
            demo_cols = st.columns(min(len(demo_files), 4))
            for i, dfile in enumerate(demo_files):
                with demo_cols[i % len(demo_cols)]:
                    demo_img = Image.open(dfile).convert("RGB")
                    st.image(demo_img, caption=dfile.stem.replace("_", " ").title(), use_container_width=True)
                    if st.button("Gunakan", key=f"demo_{i}", use_container_width=True):
                        st.session_state["demo_selected"] = str(dfile)
                        input_image = demo_img

            if input_image is None and "demo_selected" in st.session_state:
                sel_path = Path(st.session_state["demo_selected"])
                if sel_path.exists():
                    input_image = Image.open(sel_path).convert("RGB")
        else:
            st.info("Tidak ada gambar demo yang tersedia.")

    if input_image is not None:
        st.markdown('<div class="sec-head">Preview Gambar</div>', unsafe_allow_html=True)
        prev_col, info_col = st.columns([2, 1])
        with prev_col:
            st.image(input_image, caption="Gambar Input", use_container_width=True)
        with info_col:
            st.markdown(
                f"""
                <div class="surface-card">
                    <h3>Ringkasan Pengaturan</h3>
                    <p><strong>Model:</strong> {selected_model_label}</p>
                    <p><strong>Threshold:</strong> {confidence * 100:.0f}%</p>
                    <p style="margin-bottom:0;"><strong>Dimensi:</strong> {input_image.width} × {input_image.height} px</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            detect_clicked = st.button("Mulai Deteksi Hewan", type="primary", use_container_width=True)

        if detect_clicked:
            image_np = np.array(input_image)
            with st.spinner("Mendeteksi dan menghitung hewan pada gambar..."):
                detections = run_detection(image_np, confidence, selected_model_key)

            if not detections:
                st.warning("Tidak ada hewan yang terdeteksi pada threshold ini. Coba turunkan Confidence Threshold atau ganti model.")
                st.session_state.pop("detections", None)
                st.session_state.pop("result_image", None)
            else:
                result_img = draw_detections(image_np, detections)
                names = [d["name"] for d in detections]
                counter = Counter(names)

                st.session_state["detections"] = detections
                st.session_state["original_image"] = image_np
                st.session_state["result_image"] = result_img
                st.session_state["total_detected"] = len(detections)
                st.session_state["total_species"] = len(counter)
                st.session_state["top_animal"] = counter.most_common(1)[0][0]
                st.session_state["images_processed"] = st.session_state.get("images_processed", 0) + 1

                st.success(f"Berhasil mendeteksi {len(detections)} hewan dari {len(counter)} jenis berbeda.")

                st.markdown('<div class="sec-head">Perbandingan Cepat</div>', unsafe_allow_html=True)
                c_orig, c_res = st.columns(2)
                with c_orig:
                    st.image(image_np, caption="Gambar Asli", use_container_width=True)
                with c_res:
                    st.image(result_img, caption="Hasil Deteksi", use_container_width=True)

                if st.button("Lihat Detail & Tabel di Halaman Hasil", type="primary"):
                    st.session_state["page"] = "Hasil Deteksi"
                    st.rerun()
    else:
        st.info("Silakan unggah gambar (JPG, JPEG, PNG) atau pilih gambar pada tab Gambar Demo terlebih dahulu.")


# ═══════════════════════════════════════════════════════════════════════════
# Page 3: Hasil Deteksi
# ═══════════════════════════════════════════════════════════════════════════

elif page == "Hasil Deteksi":
    st.markdown(
        """
        <div class="page-title-bar">
            <h1>Hasil Deteksi &amp; Statistik</h1>
            <p>Ringkasan jumlah satwa, perbandingan visual, tabel koordinat bounding box, dan unduhan gambar.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    detections = st.session_state.get("detections")
    original_image = st.session_state.get("original_image")
    result_image = st.session_state.get("result_image")

    if not detections or result_image is None:
        st.markdown(
            """
            <div class="surface-card" style="text-align:center; padding:2.2rem;">
                <h3>Belum Ada Data Deteksi</h3>
                <p>Jalankan deteksi gambar terlebih dahulu pada menu <strong>Deteksi Hewan</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Ke Halaman Deteksi Hewan", type="primary"):
            st.session_state["page"] = "Deteksi Hewan"
            st.rerun()
    else:
        names = [d["name"] for d in detections]
        counter = Counter(names)
        top_name, top_count = counter.most_common(1)[0]

        s1, s2, s3, s4 = st.columns(4)
        render_metric(s1, "Total Hewan", len(detections))
        render_metric(s2, "Jenis Berbeda", len(counter))
        render_metric(s3, "Paling Banyak", top_name)
        render_metric(s4, f"Jumlah {top_name}", top_count)

        st.markdown('<div class="sec-head">Jumlah Masing-Masing Jenis Hewan</div>', unsafe_allow_html=True)
        sp_cols = st.columns(min(len(counter), 4))
        for i, (name, count) in enumerate(counter.most_common()):
            with sp_cols[i % len(sp_cols)]:
                st.markdown(
                    f"""
                    <div class="species-badge">
                        <span class="sp-name">{name}</span>
                        <span class="sp-count">{count}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown('<div class="sec-head">Perbandingan Gambar Asli &amp; Hasil</div>', unsafe_allow_html=True)
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(original_image, caption="Gambar Asli", use_container_width=True)
        with img_col2:
            st.image(result_image, caption="Hasil Deteksi (Bounding Box, Label & Confidence)", use_container_width=True)

        st.markdown('<div class="sec-head">Tabel Detail Deteksi</div>', unsafe_allow_html=True)
        table_data = []
        for i, d in enumerate(detections, 1):
            x1, y1, x2, y2 = d["bbox"]
            table_data.append(
                {
                    "No": i,
                    "Nama Hewan": d["name"],
                    "Confidence": f'{d["confidence"] * 100:.1f}%',
                    "X1": x1,
                    "Y1": y1,
                    "X2": x2,
                    "Y2": y2,
                    "Lebar (px)": x2 - x1,
                    "Tinggi (px)": y2 - y1,
                }
            )
        st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

        st.markdown('<div class="sec-head">Unduh Gambar Hasil</div>', unsafe_allow_html=True)
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="Unduh Format PNG",
                data=image_to_bytes(result_image, "PNG"),
                file_name="animal_detection_result.png",
                mime="image/png",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="Unduh Format JPG",
                data=image_to_bytes(result_image, "JPEG"),
                file_name="animal_detection_result.jpg",
                mime="image/jpeg",
                use_container_width=True,
            )


# ═══════════════════════════════════════════════════════════════════════════
# Page 4: Tentang
# ═══════════════════════════════════════════════════════════════════════════

elif page == "Tentang":
    st.markdown(
        """
        <div class="page-title-bar">
            <h1>Tentang Aplikasi &amp; Teknologi</h1>
            <p>Informasi mengenai sistem deteksi satwa, model YOLO, dan tim pengembang.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t1, t2 = st.columns(2)
    with t1:
        st.markdown(
            """
            <div class="surface-card" style="min-height:220px;">
                <h3>Deteksi Satwa dengan YOLO</h3>
                <p>
                    YOLO (You Only Look Once) memproses gambar secara menyeluruh dalam satu tahap inferensi untuk
                    memprediksi posisi bounding box, kategori satwa, dan tingkat keyakinan (confidence).
                    Proses Non-Maximum Suppression (NMS) memastikan satu objek hewan hanya dihitung satu kali.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            """
            <div class="surface-card" style="min-height:220px;">
                <h3>Perangkat &amp; Library</h3>
                <ul style="margin:0; padding-left:1.2rem;">
                    <li><strong>Python &amp; Streamlit</strong> — Antarmuka aplikasi web</li>
                    <li><strong>Ultralytics YOLO</strong> — Model deteksi objek (Custom &amp; COCO)</li>
                    <li><strong>OpenCV &amp; Pillow</strong> — Pemrosesan serta anotasi citra</li>
                    <li><strong>Pandas &amp; NumPy</strong> — Pengolahan data &amp; tabel hasil</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    selected_model_key = model_options[st.session_state["selected_model_label"]]
    st.markdown('<div class="sec-head">Daftar Hewan yang Didukung</div>', unsafe_allow_html=True)
    if selected_model_key == "coco":
        animal_list = list(COCO_ANIMAL_NAMES.values())
    else:
        try:
            model, _ = load_model(selected_model_key)
            animal_list = list(model.names.values()) if hasattr(model, "names") else []
        except Exception:
            animal_list = []

    if animal_list:
        a_cols = st.columns(min(len(animal_list), 5))
        for i, name in enumerate(animal_list):
            with a_cols[i % len(a_cols)]:
                st.markdown(
                    f"""
                    <div class="metric-card" style="margin-bottom:0.6rem; text-align:center;">
                        <div class="metric-value" style="font-size:1.05rem;">{name.capitalize()}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown('<div class="sec-head">Tim Pengembang — Kelompok 4</div>', unsafe_allow_html=True)
    team = [
        ("M. Anis Fathin", "2408107010045"),
        ("Khalish Aufa", "2408107010068"),
        ("Muhammad Al-Hadziq Tarmizi", "2108107010022"),
    ]
    team_cols = st.columns(3)
    for col, (name, nim) in zip(team_cols, team):
        col.markdown(
            f"""
            <div class="surface-card" style="text-align:center;">
                <h3 style="margin-bottom:0.2rem;">{name}</h3>
                <p style="margin:0; color:#b4690e; font-weight:600;">{nim}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="site-footer">
        Animal Detection &amp; Counting System &middot; Kelompok 4 &middot; UAS Praktikum Visi Komputer 2026
    </div>
    <div class="grass-footer-strip"></div>
    """,
    unsafe_allow_html=True,
)
