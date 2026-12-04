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
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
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

# ─── Custom CSS (Minimalist, Clean & Classy Dark Navy) ──────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="st-"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: #070c18;
    color: #e2e8f0;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0b1222;
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}
section[data-testid="stSidebar"] .stRadio > div {
    gap: 0.35rem;
}
section[data-testid="stSidebar"] .stRadio label {
    color: #cbd5e1 !important;
    font-weight: 500;
    font-size: 0.93rem;
    padding: 0.35rem 0.5rem;
    border-radius: 8px;
    transition: background 0.15s ease;
}
section[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(59, 130, 246, 0.08);
}

/* ── Header Banner ── */
.page-header {
    background: linear-gradient(135deg, #0f1b33 0%, #152647 100%);
    border: 1px solid rgba(96, 165, 250, 0.22);
    border-left: 4px solid #3b82f6;
    border-radius: 14px;
    padding: 1.75rem 2rem;
    margin-bottom: 1.75rem;
}
.page-header .eyebrow {
    color: #60a5fa;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}
.page-header h1 {
    color: #f8fafc;
    font-size: 1.85rem;
    font-weight: 700;
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.4px;
}
.page-header p {
    color: #94a3b8;
    font-size: 0.95rem;
    margin: 0;
    line-height: 1.5;
}

/* ── Stat Cards ── */
.stat-card {
    background: #0f172a;
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-top: 2px solid #3b82f6;
    border-radius: 12px;
    padding: 1.25rem 1.35rem;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.stat-card:hover {
    border-color: rgba(96, 165, 250, 0.45);
    transform: translateY(-2px);
}
.stat-label {
    color: #94a3b8;
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    margin-bottom: 0.45rem;
}
.stat-value {
    color: #f8fafc;
    font-size: 1.75rem;
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: -0.3px;
}
.stat-sub {
    color: #60a5fa;
    font-size: 0.8rem;
    margin-top: 0.3rem;
}

/* ── Content Cards ── */
.clean-card {
    background: #0f172a;
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 1.5rem 1.65rem;
    margin-bottom: 1rem;
}
.clean-card h3 {
    color: #f1f5f9;
    font-size: 1.05rem;
    font-weight: 600;
    margin: 0 0 0.6rem 0;
}
.clean-card p, .clean-card li {
    color: #94a3b8;
    font-size: 0.92rem;
    line-height: 1.7;
    margin-bottom: 0.35rem;
}

/* ── Section Heading ── */
.section-heading {
    color: #f1f5f9;
    font-size: 1.08rem;
    font-weight: 600;
    margin: 1.5rem 0 0.9rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.14);
    letter-spacing: -0.1px;
}

/* ── Species Pill ── */
.species-pill {
    background: #0f172a;
    border: 1px solid rgba(96, 165, 250, 0.25);
    border-radius: 10px;
    padding: 0.9rem 1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.species-pill .sp-name {
    color: #e2e8f0;
    font-weight: 600;
    font-size: 0.92rem;
}
.species-pill .sp-count {
    background: rgba(59, 130, 246, 0.18);
    color: #60a5fa;
    font-weight: 700;
    font-size: 0.95rem;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
}

/* ── Buttons ── */
.stButton > button {
    background: #2563eb;
    color: #ffffff;
    border: 1px solid rgba(96, 165, 250, 0.3);
    border-radius: 9px;
    padding: 0.55rem 1.4rem;
    font-weight: 600;
    font-size: 0.9rem;
    transition: background 0.18s ease, transform 0.15s ease;
}
.stButton > button:hover {
    background: #1d4ed8;
    border-color: #60a5fa;
    transform: translateY(-1px);
}

.stDownloadButton > button {
    background: #0f172a !important;
    color: #e2e8f0 !important;
    border: 1px solid rgba(96, 165, 250, 0.35) !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
}
.stDownloadButton > button:hover {
    background: #1e293b !important;
    border-color: #60a5fa !important;
    color: #ffffff !important;
}

/* ── Media & Table ── */
[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.16);
}
[data-testid="stDataFrame"] {
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.14);
    overflow: hidden;
}

/* ── Footer ── */
.app-footer {
    text-align: center;
    color: #64748b;
    font-size: 0.78rem;
    padding: 1.75rem 0 0.5rem 0;
    border-top: 1px solid rgba(148, 163, 184, 0.1);
    margin-top: 2.5rem;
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
    """Load YOLO model — supports Custom Animal Detector and COCO Pretrained."""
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
    """Pastikan hanya kategori hewan yang dihitung."""
    if model_type == "coco":
        return int(cls_id) in COCO_ANIMAL_IDS
    return True


def run_detection(image_np: np.ndarray, confidence: float, model_choice: str = "custom"):
    """Run YOLO detection and filter animal-only results."""
    model, model_type = load_model(model_choice)

    # Ultralytics expects BGR when given a numpy ndarray
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    # Gunakan resolusi lebih tinggi (1024) dan IoU 0.55 agar hewan kecil/berdekatan tetap terdeteksi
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
    """Draw clean bounding boxes, labels, and confidence on the image."""
    img = image_np.copy()
    h, w = img.shape[:2]

    base = max(w, h)
    thickness = max(2, int(base / 420))
    font_scale = max(0.5, base / 1300)
    padding = max(4, int(base / 260))

    palette = [
        (59, 130, 246),   # blue
        (16, 185, 129),   # emerald
        (245, 158, 11),   # amber
        (239, 68, 68),    # red
        (139, 92, 246),   # violet
        (20, 184, 166),   # teal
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


def render_header(eyebrow: str, title: str, subtitle: str):
    """Render a consistent, classy page header."""
    st.markdown(
        f"""
        <div class="page-header">
            <div class="eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_card(col, label: str, value, sub: str = ""):
    """Render a minimalist stat card."""
    sub_html = f'<div class="stat-sub">{sub}</div>' if sub else ""
    col.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Sidebar Navigation
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.75rem 0 0.5rem 0;">
            <div style="color:#60a5fa; font-size:0.72rem; font-weight:700; letter-spacing:1.4px; text-transform:uppercase;">
                Computer Vision
            </div>
            <div style="color:#f8fafc; font-size:1.2rem; font-weight:700; margin-top:0.2rem;">
                Animal Detection
            </div>
            <div style="color:#64748b; font-size:0.8rem; margin-top:0.15rem;">
                YOLO Detection &amp; Counting
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    page = st.radio(
        "Navigasi",
        ["Dashboard", "Animal Detection", "Detection Results", "About"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Model selector: default ke Custom (Animal Detector) jika tersedia
    model_options = {}
    if CUSTOM_MODEL_PATH.exists():
        model_options["Custom (Animal Detector)"] = "custom"
    model_options["YOLOv11n (COCO Pretrained)"] = "coco"

    selected_model_label = st.selectbox(
        "Model Deteksi",
        list(model_options.keys()),
        index=0,
        help="Custom: dilatih khusus untuk 4 hewan liar Afrika. COCO Pretrained: mendukung 10 hewan umum (kucing, anjing, burung, sapi, zebra, gajah, dll.).",
    )
    selected_model_key = model_options[selected_model_label]

    st.markdown(
        f"""
        <div style="background:#0f172a; border:1px solid rgba(148,163,184,0.14); border-radius:10px; padding:0.85rem 1rem; margin-top:0.5rem;">
            <div style="color:#64748b; font-size:0.7rem; font-weight:600; text-transform:uppercase; letter-spacing:1px;">
                Model Aktif
            </div>
            <div style="color:#60a5fa; font-size:0.88rem; font-weight:600; margin-top:0.25rem;">
                {selected_model_label}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="color:#475569; font-size:0.75rem; margin-top:2rem; text-align:center;">
            Kelompok 4 — UAS Visi Komputer
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Page: Dashboard
# ═══════════════════════════════════════════════════════════════════════════

if page == "Dashboard":
    render_header(
        "Computer Vision Dashboard",
        "Animal Detection & Counting System",
        "Sistem deteksi dan penghitungan hewan otomatis berbasis arsitektur YOLO.",
    )

    total_detected = st.session_state.get("total_detected", 0)
    total_species = st.session_state.get("total_species", 0)
    top_animal = st.session_state.get("top_animal", "—")
    images_processed = st.session_state.get("images_processed", 0)

    c1, c2, c3, c4 = st.columns(4)
    render_stat_card(c1, "Gambar Diproses", images_processed)
    render_stat_card(c2, "Total Hewan Terdeteksi", total_detected)
    render_stat_card(c3, "Jenis Hewan Berbeda", total_species)
    render_stat_card(c4, "Hewan Terbanyak", top_animal)

    st.markdown('<div class="section-heading">Ringkasan Sistem</div>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    for col, title, desc in zip(
        [f1, f2, f3],
        ["Deteksi Otomatis", "Analisis & Statistik", "Ekspor Hasil"],
        [
            "Mengidentifikasi dan menghitung objek hewan secara akurat dari gambar berformat JPG, JPEG, atau PNG menggunakan YOLO.",
            "Menampilkan distribusi jenis hewan, tingkat keyakinan (confidence), serta koordinat bounding box dalam tabel terstruktur.",
            "Unduh gambar hasil anotasi lengkap dengan bounding box dan label dalam format PNG maupun JPG.",
        ],
    ):
        col.markdown(
            f"""
            <div class="clean-card" style="min-height: 155px;">
                <h3>{title}</h3>
                <p>{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Alur Penggunaan</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="clean-card">
            <ol style="margin:0; padding-left:1.25rem;">
                <li>Pilih model deteksi yang sesuai pada panel sidebar (<strong>Custom Animal Detector</strong> atau <strong>YOLOv11n COCO</strong>).</li>
                <li>Masuk ke halaman <strong>Animal Detection</strong>, lalu unggah gambar atau pilih gambar demo.</li>
                <li>Sesuaikan <strong>Confidence Threshold</strong> dan klik <strong>Mulai Deteksi Hewan</strong>.</li>
                <li>Tinjau perbandingan gambar, statistik lengkap, tabel deteksi, dan unduh hasilnya pada halaman <strong>Detection Results</strong>.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Page: Animal Detection
# ═══════════════════════════════════════════════════════════════════════════

elif page == "Animal Detection":
    render_header(
        "Deteksi Objek",
        "Animal Detection",
        "Unggah gambar hewan atau gunakan sampel demo untuk memulai proses deteksi dan penghitungan.",
    )

    st.markdown('<div class="section-heading">Parameter Deteksi</div>', unsafe_allow_html=True)
    s1, s2 = st.columns([3, 1])
    with s1:
        confidence = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.35,
            step=0.05,
            help="Ambang batas keyakinan minimum agar sebuah objek dianggap valid.",
        )
    with s2:
        render_stat_card(st, "Threshold Aktif", f"{confidence * 100:.0f}%")

    st.markdown('<div class="section-heading">Sumber Gambar</div>', unsafe_allow_html=True)
    tab_upload, tab_demo = st.tabs(["Unggah Gambar", "Gambar Demo"])

    input_image = None

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Pilih file gambar (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Unggah gambar yang berisi hewan untuk dideteksi.",
        )
        if uploaded_file is not None:
            input_image = Image.open(uploaded_file).convert("RGB")
            st.session_state.pop("demo_selected", None)
            st.caption(f"File terpilih: {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")

    with tab_demo:
        demo_files = sorted(DEMO_DIR.glob("*")) if DEMO_DIR.exists() else []
        if demo_files:
            demo_cols = st.columns(min(len(demo_files), 4))
            for i, dfile in enumerate(demo_files):
                with demo_cols[i % len(demo_cols)]:
                    demo_img = Image.open(dfile).convert("RGB")
                    st.image(demo_img, caption=dfile.stem.replace("_", " ").title(), use_container_width=True)
                    if st.button("Pilih Gambar", key=f"demo_{i}", use_container_width=True):
                        st.session_state["demo_selected"] = str(dfile)
                        input_image = demo_img

            if input_image is None and "demo_selected" in st.session_state:
                sel_path = Path(st.session_state["demo_selected"])
                if sel_path.exists():
                    input_image = Image.open(sel_path).convert("RGB")
        else:
            st.info("Tidak ada gambar demo yang tersedia.")

    if input_image is not None:
        st.markdown('<div class="section-heading">Preview &amp; Eksekusi</div>', unsafe_allow_html=True)
        prev_col, action_col = st.columns([2, 1])
        with prev_col:
            st.image(input_image, caption="Gambar Input", use_container_width=True)
        with action_col:
            st.markdown(
                f"""
                <div class="clean-card">
                    <h3>Siap Diproses</h3>
                    <p><strong>Model:</strong> {selected_model_label}</p>
                    <p><strong>Threshold:</strong> {confidence * 100:.0f}%</p>
                    <p><strong>Resolusi Gambar:</strong> {input_image.width} × {input_image.height} px</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            detect_clicked = st.button("Mulai Deteksi Hewan", use_container_width=True)

        if detect_clicked:
            image_np = np.array(input_image)
            with st.spinner("Sedang menganalisis gambar dengan model YOLO..."):
                detections = run_detection(image_np, confidence, selected_model_key)

            if not detections:
                st.warning("Tidak ada hewan yang terdeteksi pada threshold ini. Coba turunkan nilai Confidence Threshold atau ganti model di sidebar.")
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

                st.success(f"Deteksi selesai: ditemukan {len(detections)} hewan dari {len(counter)} jenis berbeda. Buka halaman Detection Results untuk detail lengkap.")

                st.markdown('<div class="section-heading">Hasil Deteksi</div>', unsafe_allow_html=True)
                c_orig, c_res = st.columns(2)
                with c_orig:
                    st.image(image_np, caption="Gambar Asli", use_container_width=True)
                with c_res:
                    st.image(result_img, caption="Hasil Deteksi", use_container_width=True)
    else:
        st.markdown(
            """
            <div class="clean-card" style="text-align:center; padding:2.5rem;">
                <h3>Belum Ada Gambar Dipilih</h3>
                <p>Silakan unggah gambar berformat JPG, JPEG, atau PNG, atau pilih salah satu gambar pada tab Gambar Demo.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════
# Page: Detection Results
# ═══════════════════════════════════════════════════════════════════════════

elif page == "Detection Results":
    render_header(
        "Laporan Analisis",
        "Detection Results",
        "Visualisasi perbandingan gambar, ringkasan statistik, tabel detail objek, dan ekspor hasil.",
    )

    detections = st.session_state.get("detections")
    original_image = st.session_state.get("original_image")
    result_image = st.session_state.get("result_image")

    if not detections or result_image is None:
        st.markdown(
            """
            <div class="clean-card" style="text-align:center; padding:2.5rem;">
                <h3>Belum Ada Hasil Deteksi</h3>
                <p>Silakan jalankan proses deteksi terlebih dahulu pada halaman <strong>Animal Detection</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        names = [d["name"] for d in detections]
        counter = Counter(names)
        top_name, top_count = counter.most_common(1)[0]

        st.markdown('<div class="section-heading">Ringkasan Statistik</div>', unsafe_allow_html=True)
        s1, s2, s3, s4 = st.columns(4)
        render_stat_card(s1, "Total Hewan", len(detections))
        render_stat_card(s2, "Jenis Berbeda", len(counter))
        render_stat_card(s3, "Paling Banyak", top_name)
        render_stat_card(s4, f"Jumlah {top_name}", top_count)

        st.markdown('<div class="section-heading">Jumlah per Jenis Hewan</div>', unsafe_allow_html=True)
        sp_cols = st.columns(min(len(counter), 4))
        for i, (name, count) in enumerate(counter.most_common()):
            with sp_cols[i % len(sp_cols)]:
                st.markdown(
                    f"""
                    <div class="species-pill" style="margin-bottom:0.5rem;">
                        <span class="sp-name">{name}</span>
                        <span class="sp-count">{count}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown('<div class="section-heading">Perbandingan Gambar</div>', unsafe_allow_html=True)
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(original_image, caption="Gambar Asli", use_container_width=True)
        with img_col2:
            st.image(result_image, caption="Hasil Deteksi (Bounding Box & Confidence)", use_container_width=True)

        st.markdown('<div class="section-heading">Tabel Detail Deteksi</div>', unsafe_allow_html=True)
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

        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown('<div class="section-heading">Unduh Hasil Deteksi</div>', unsafe_allow_html=True)
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="Unduh Gambar (PNG)",
                data=image_to_bytes(result_image, "PNG"),
                file_name="animal_detection_result.png",
                mime="image/png",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="Unduh Gambar (JPG)",
                data=image_to_bytes(result_image, "JPEG"),
                file_name="animal_detection_result.jpg",
                mime="image/jpeg",
                use_container_width=True,
            )


# ═══════════════════════════════════════════════════════════════════════════
# Page: About
# ═══════════════════════════════════════════════════════════════════════════

elif page == "About":
    render_header(
        "Informasi Aplikasi",
        "About",
        "Arsitektur sistem, teknologi Computer Vision, daftar kelas hewan, dan tim pengembang.",
    )

    st.markdown(
        """
        <div class="clean-card">
            <h3>Animal Detection &amp; Counting System</h3>
            <p>
                Aplikasi Computer Vision berbasis web untuk mendeteksi dan menghitung berbagai jenis hewan
                secara otomatis dari gambar menggunakan model <strong>YOLO (You Only Look Once)</strong> dari Ultralytics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t1, t2 = st.columns(2)
    with t1:
        st.markdown(
            """
            <div class="clean-card" style="min-height: 240px;">
                <h3>Arsitektur YOLO</h3>
                <p>
                    YOLO memproses seluruh gambar dalam satu kali forward pass untuk memprediksi bounding box,
                    kelas objek, dan skor confidence secara cepat dan akurat, diikuti Non-Maximum Suppression (NMS)
                    agar setiap objek terhitung tepat satu kali.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            """
            <div class="clean-card" style="min-height: 240px;">
                <h3>Teknologi yang Digunakan</h3>
                <ul style="margin:0; padding-left:1.2rem;">
                    <li><strong>Python &amp; Streamlit</strong> — Framework aplikasi web</li>
                    <li><strong>Ultralytics YOLO</strong> — Model deteksi objek</li>
                    <li><strong>OpenCV &amp; Pillow</strong> — Pemrosesan dan anotasi gambar</li>
                    <li><strong>Pandas &amp; NumPy</strong> — Pengolahan data &amp; tabel hasil</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Kelas Hewan yang Didukung</div>', unsafe_allow_html=True)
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
                    <div class="stat-card" style="margin-bottom:0.6rem; text-align:center;">
                        <div class="stat-value" style="font-size:1.05rem;">{name.capitalize()}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown('<div class="section-heading">Tim Pengembang — Kelompok 4</div>', unsafe_allow_html=True)
    team = [
        ("M. Anis Fathin", "2408107010045"),
        ("Khalish Aufa", "2408107010068"),
        ("Muhammad Al-Hadziq Tarmizi", "2108107010022"),
    ]
    team_cols = st.columns(3)
    for col, (name, nim) in zip(team_cols, team):
        col.markdown(
            f"""
            <div class="clean-card" style="text-align:center;">
                <h3 style="margin-bottom:0.25rem;">{name}</h3>
                <p style="margin:0; color:#60a5fa; font-weight:600;">{nim}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="app-footer">
        Animal Detection &amp; Counting System &middot; Kelompok 4 &middot; UAS Praktikum Visi Komputer 2026
    </div>
    """,
    unsafe_allow_html=True,
)
