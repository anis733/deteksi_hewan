"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          Animal Detection & Counting System                                ║
║          Sistem Deteksi dan Penghitung Hewan Menggunakan YOLO              ║
║                                                                            ║
║          UAS Praktikum Visi Komputer — Kelompok 4                          ║
╚══════════════════════════════════════════════════════════════════════════════╝

Jalankan:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import cv2
import io
import os
from pathlib import Path
from PIL import Image
from collections import Counter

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

# ─── COCO Animal Class IDs ─────────────────────────────────────────────────
COCO_ANIMAL_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
COCO_ANIMAL_NAMES = {
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep",
    19: "cow", 20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe",
}

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Import Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global ── */
html, body, [class*="st-"] {
    font-family: 'Inter', sans-serif;
}

/* ── Main background ── */
.stApp {
    background: linear-gradient(135deg, #0a0f1e 0%, #111a33 50%, #0d1526 100%);
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1024 0%, #111d38 100%);
    border-right: 1px solid rgba(59, 130, 246, 0.15);
}
section[data-testid="stSidebar"] .stRadio label {
    color: #cbd5e1 !important;
    font-weight: 500;
}

/* ── Hero header ── */
.hero-header {
    background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 50%, #1e40af 100%);
    border-radius: 16px;
    padding: 2.5rem 2rem;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(37, 99, 235, 0.25);
    border: 1px solid rgba(96, 165, 250, 0.2);
}
.hero-header h1 {
    color: #ffffff;
    font-size: 2.2rem;
    font-weight: 800;
    margin: 0 0 0.5rem 0;
    letter-spacing: -0.5px;
}
.hero-header p {
    color: #bfdbfe;
    font-size: 1.05rem;
    margin: 0;
    font-weight: 400;
}

/* ── Stat cards ── */
.stat-card {
    background: linear-gradient(135deg, #111a33 0%, #172042 100%);
    border: 1px solid rgba(59, 130, 246, 0.2);
    border-radius: 14px;
    padding: 1.5rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    transition: transform 0.2s, box-shadow 0.2s;
}
.stat-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 30px rgba(37, 99, 235, 0.25);
}
.stat-icon {
    font-size: 2rem;
    margin-bottom: 0.5rem;
}
.stat-value {
    color: #60a5fa;
    font-size: 2rem;
    font-weight: 800;
    margin: 0.25rem 0;
}
.stat-label {
    color: #94a3b8;
    font-size: 0.85rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* ── Info cards ── */
.info-card {
    background: linear-gradient(135deg, #111a33 0%, #172042 100%);
    border: 1px solid rgba(59, 130, 246, 0.15);
    border-radius: 14px;
    padding: 1.8rem;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    margin-bottom: 1rem;
}
.info-card h3 {
    color: #60a5fa;
    font-size: 1.2rem;
    font-weight: 700;
    margin: 0 0 0.75rem 0;
}
.info-card p, .info-card li {
    color: #cbd5e1;
    font-size: 0.95rem;
    line-height: 1.7;
}

/* ── Section title ── */
.section-title {
    color: #e2e8f0;
    font-size: 1.3rem;
    font-weight: 700;
    margin: 1.5rem 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(59, 130, 246, 0.3);
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Upload area ── */
[data-testid="stFileUploader"] {
    border-radius: 14px;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-weight: 600;
    font-size: 0.95rem;
    transition: all 0.2s;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
}
.stButton > button:hover {
    background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.45);
    transform: translateY(-1px);
}

/* ── Download button ── */
.stDownloadButton > button {
    background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 12px rgba(5, 150, 105, 0.3) !important;
}

/* ── Dataframe styling ── */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* ── Image containers ── */
[data-testid="stImage"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(59, 130, 246, 0.15);
}

/* ── Slider ── */
.stSlider > div > div {
    color: #60a5fa;
}

/* ── Footer ── */
.footer {
    text-align: center;
    color: #64748b;
    font-size: 0.8rem;
    padding: 2rem 0 1rem 0;
    border-top: 1px solid rgba(59, 130, 246, 0.1);
    margin-top: 3rem;
}

/* ── Team card ── */
.team-card {
    background: linear-gradient(135deg, #111a33 0%, #172042 100%);
    border: 1px solid rgba(59, 130, 246, 0.2);
    border-radius: 14px;
    padding: 1.5rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.team-card h4 {
    color: #e2e8f0;
    margin: 0.5rem 0 0.25rem 0;
}
.team-card p {
    color: #94a3b8;
    font-size: 0.85rem;
    margin: 0;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_model(model_choice: str = "auto"):
    """Load YOLO model — supports COCO pretrained (yolo11n.pt) and custom model."""
    from ultralytics import YOLO

    if model_choice == "custom" and CUSTOM_MODEL_PATH.exists():
        model = YOLO(str(CUSTOM_MODEL_PATH))
        return model, "custom"

    if model_choice == "coco":
        path = str(COCO_MODEL_PATH) if COCO_MODEL_PATH.exists() else "yolo11n.pt"
        return YOLO(path), "coco"

    # Auto: prefer COCO pretrained if available, else custom
    if COCO_MODEL_PATH.exists():
        return YOLO(str(COCO_MODEL_PATH)), "coco"
    if CUSTOM_MODEL_PATH.exists():
        return YOLO(str(CUSTOM_MODEL_PATH)), "custom"
    return YOLO("yolo11n.pt"), "coco"


def is_animal_class(cls_id: int, cls_name: str, model_type: str) -> bool:
    """Check if the detected class is an animal."""
    if model_type == "coco":
        return int(cls_id) in COCO_ANIMAL_IDS
    # For custom models we assume ALL classes are animals
    return True


def run_detection(image_np, confidence: float, model_choice: str = "coco"):
    """Run YOLO detection and filter animal-only results."""
    model, model_type = load_model(model_choice)
    # Ultralytics expects BGR when given a numpy ndarray
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    results = model.predict(
        source=image_bgr,
        conf=confidence,
        iou=0.45,
        agnostic_nms=True,
        imgsz=640,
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

            if is_animal_class(cls_id, cls_name, model_type):
                detections.append({
                    "class_id": cls_id,
                    "name": cls_name.capitalize(),
                    "confidence": conf,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                })

    return detections


def draw_detections(image_np, detections):
    """Draw bounding boxes, labels, and confidence on the image."""
    img = image_np.copy()
    h, w = img.shape[:2]

    # Adaptive sizing
    base = max(w, h)
    thickness = max(2, int(base / 400))
    font_scale = max(0.5, base / 1200)
    padding = max(4, int(base / 250))

    # Color palette
    palette = [
        (96, 165, 250),   # blue
        (52, 211, 153),   # green
        (251, 191, 36),   # yellow
        (248, 113, 113),  # red
        (167, 139, 250),  # purple
        (251, 146, 60),   # orange
        (45, 212, 191),   # teal
        (244, 114, 182),  # pink
    ]

    # Assign colors per class
    unique_names = list({d["name"] for d in detections})
    color_map = {name: palette[i % len(palette)] for i, name in enumerate(unique_names)}

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = color_map[det["name"]]
        label = f'{det["name"]} {det["confidence"]*100:.1f}%'

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        # Draw label background
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(img, (x1, y1 - th - 2 * padding), (x1 + tw + 2 * padding, y1), color, -1)

        # Draw label text
        cv2.putText(img, label, (x1 + padding, y1 - padding),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return img


def image_to_bytes(image_np, fmt="PNG"):
    """Convert numpy image (RGB) to bytes for download."""
    img_pil = Image.fromarray(image_np)
    buf = io.BytesIO()
    img_pil.save(buf, format=fmt)
    return buf.getvalue()


# ═══════════════════════════════════════════════════════════════════════════
# Sidebar Navigation
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0;">
        <span style="font-size: 3rem;">🐾</span>
        <h2 style="color:#60a5fa; margin:0.5rem 0 0 0; font-weight:800; font-size:1.3rem;">
            Animal Detection
        </h2>
        <p style="color:#94a3b8; font-size:0.8rem; margin:0;">
            YOLO-Powered System
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "📌 Navigasi",
        ["🏠 Dashboard", "🔍 Animal Detection", "📊 Detection Results", "ℹ️ About"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Model selector
    model_options = {"YOLOv11n (COCO Pretrained)": "coco"}
    if CUSTOM_MODEL_PATH.exists():
        model_options["Custom (Animal Detector)"] = "custom"

    selected_model_label = st.selectbox(
        "🤖 Pilih Model YOLO",
        list(model_options.keys()),
        index=0,
    )
    selected_model_key = model_options[selected_model_label]

    st.markdown(f"""
    <div style="background:rgba(37,99,235,0.1); border-radius:10px; padding:1rem; border:1px solid rgba(59,130,246,0.2);">
        <p style="color:#94a3b8; font-size:0.75rem; margin:0; text-transform:uppercase; letter-spacing:1px;">Model Aktif</p>
        <p style="color:#60a5fa; font-size:0.9rem; font-weight:700; margin:0.25rem 0 0 0;">🤖 {selected_model_label}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        <p>Kelompok 4 — UAS Viskom</p>
        <p>© 2026</p>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# Page: Dashboard
# ═══════════════════════════════════════════════════════════════════════════

if page == "🏠 Dashboard":
    # Hero
    st.markdown("""
    <div class="hero-header">
        <h1>🐾 Animal Detection & Counting System</h1>
        <p>Sistem Deteksi dan Penghitung Hewan Otomatis Menggunakan YOLO &amp; Computer Vision</p>
    </div>
    """, unsafe_allow_html=True)

    # Quick stats
    total_detected = st.session_state.get("total_detected", 0)
    total_species = st.session_state.get("total_species", 0)
    top_animal = st.session_state.get("top_animal", "-")
    images_processed = st.session_state.get("images_processed", 0)

    c1, c2, c3, c4 = st.columns(4)
    for col, icon, value, label in [
        (c1, "📸", images_processed, "Gambar Diproses"),
        (c2, "🐾", total_detected, "Total Hewan"),
        (c3, "🏷️", total_species, "Jenis Hewan"),
        (c4, "🏆", top_animal, "Paling Banyak"),
    ]:
        col.markdown(f"""
        <div class="stat-card">
            <div class="stat-icon">{icon}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Feature overview
    st.markdown('<div class="section-title">✨ Fitur Utama</div>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    features = [
        ("🔍", "Deteksi Otomatis", "Upload gambar dan sistem akan secara otomatis mendeteksi hewan menggunakan model YOLO yang sudah dilatih."),
        ("📊", "Statistik & Tabel", "Lihat ringkasan jumlah, jenis hewan, dan tabel detail lengkap dengan confidence dan koordinat."),
        ("💾", "Download Hasil", "Unduh gambar hasil deteksi yang sudah dilengkapi bounding box, label, dan confidence."),
    ]
    for col, (icon, title, desc) in zip([f1, f2, f3], features):
        col.markdown(f"""
        <div class="info-card" style="min-height:200px;">
            <div style="font-size:2.5rem; text-align:center; margin-bottom:0.75rem;">{icon}</div>
            <h3 style="text-align:center;">{title}</h3>
            <p style="text-align:center;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)

    # Quick start
    st.markdown('<div class="section-title">🚀 Cara Menggunakan</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-card">
        <ol style="color:#cbd5e1; font-size:0.95rem; line-height:2;">
            <li>Buka halaman <strong style="color:#60a5fa;">🔍 Animal Detection</strong> di sidebar.</li>
            <li>Upload gambar atau pilih gambar demo yang tersedia.</li>
            <li>Atur <strong style="color:#60a5fa;">Confidence Threshold</strong> sesuai kebutuhan.</li>
            <li>Klik tombol <strong style="color:#60a5fa;">🚀 Mulai Deteksi</strong> untuk memulai.</li>
            <li>Lihat hasil di halaman <strong style="color:#60a5fa;">📊 Detection Results</strong>.</li>
            <li>Download gambar hasil deteksi jika diperlukan.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# Page: Animal Detection
# ═══════════════════════════════════════════════════════════════════════════

elif page == "🔍 Animal Detection":
    st.markdown("""
    <div class="hero-header">
        <h1>🔍 Animal Detection</h1>
        <p>Upload gambar atau pilih gambar demo untuk mendeteksi hewan secara otomatis</p>
    </div>
    """, unsafe_allow_html=True)

    # Settings
    st.markdown('<div class="section-title">⚙️ Pengaturan Deteksi</div>', unsafe_allow_html=True)

    s1, s2 = st.columns([2, 1])
    with s1:
        confidence = st.slider(
            "Confidence Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.35,
            step=0.05,
            help="Semakin tinggi threshold, semakin ketat deteksi (hanya objek dengan confidence tinggi yang terdeteksi).",
        )
    with s2:
        st.markdown(f"""
        <div class="stat-card" style="margin-top:0.5rem;">
            <div class="stat-icon">🎯</div>
            <div class="stat-value">{confidence*100:.0f}%</div>
            <div class="stat-label">Threshold</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Image source
    st.markdown('<div class="section-title">📁 Sumber Gambar</div>', unsafe_allow_html=True)

    tab_upload, tab_demo = st.tabs(["📤 Upload Gambar", "🖼️ Gambar Demo"])

    input_image = None

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Pilih gambar (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Upload gambar yang berisi hewan untuk dideteksi.",
        )
        if uploaded_file is not None:
            input_image = Image.open(uploaded_file).convert("RGB")
            st.success(f"✅ Gambar berhasil diunggah: **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")

    with tab_demo:
        demo_files = sorted(DEMO_DIR.glob("*")) if DEMO_DIR.exists() else []
        if demo_files:
            demo_cols = st.columns(min(len(demo_files), 4))
            for i, dfile in enumerate(demo_files):
                with demo_cols[i % len(demo_cols)]:
                    demo_img = Image.open(dfile).convert("RGB")
                    st.image(demo_img, caption=dfile.stem.replace("_", " ").title(), use_container_width=True)
                    if st.button(f"Gunakan", key=f"demo_{i}"):
                        input_image = demo_img
                        st.session_state["demo_selected"] = str(dfile)
            # Persist demo selection
            if "demo_selected" in st.session_state and input_image is None:
                input_image = Image.open(st.session_state["demo_selected"]).convert("RGB")
        else:
            st.info("Tidak ada gambar demo tersedia.")

    # Preview & detect
    if input_image is not None:
        st.markdown('<div class="section-title">👁️ Preview Gambar</div>', unsafe_allow_html=True)
        st.image(input_image, caption="Gambar Input", use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_btn = st.columns([1, 2, 1])
        with col_btn[1]:
            detect_clicked = st.button("🚀 Mulai Deteksi Hewan", use_container_width=True)

        if detect_clicked:
            image_np = np.array(input_image)

            with st.spinner("🔄 Memproses deteksi hewan... Mohon tunggu."):
                detections = run_detection(image_np, confidence, selected_model_key)

            if len(detections) == 0:
                st.warning("⚠️ Tidak ada hewan yang terdeteksi. Coba turunkan confidence threshold atau gunakan gambar lain.")
                st.session_state.pop("detections", None)
                st.session_state.pop("result_image", None)
            else:
                result_img = draw_detections(image_np, detections)

                # Save results to session state
                st.session_state["detections"] = detections
                st.session_state["original_image"] = image_np
                st.session_state["result_image"] = result_img

                # Update dashboard stats
                names = [d["name"] for d in detections]
                counter = Counter(names)
                st.session_state["total_detected"] = len(detections)
                st.session_state["total_species"] = len(counter)
                st.session_state["top_animal"] = counter.most_common(1)[0][0] if counter else "-"
                st.session_state["images_processed"] = st.session_state.get("images_processed", 0) + 1

                st.success(f"✅ Deteksi selesai! Ditemukan **{len(detections)} hewan** dari **{len(counter)} jenis**.")
                st.info("👉 Buka halaman **📊 Detection Results** di sidebar untuk melihat hasil lengkap.")

                # Quick preview of results
                st.markdown('<div class="section-title">📸 Hasil Deteksi (Preview)</div>', unsafe_allow_html=True)
                prev1, prev2 = st.columns(2)
                with prev1:
                    st.image(image_np, caption="Gambar Asli", use_container_width=True)
                with prev2:
                    st.image(result_img, caption="Hasil Deteksi", use_container_width=True)
    else:
        st.markdown("""
        <div class="info-card" style="text-align:center; padding:3rem;">
            <div style="font-size:4rem; margin-bottom:1rem;">📷</div>
            <h3 style="color:#94a3b8;">Belum ada gambar</h3>
            <p>Upload gambar atau pilih gambar demo untuk memulai deteksi hewan.</p>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# Page: Detection Results
# ═══════════════════════════════════════════════════════════════════════════

elif page == "📊 Detection Results":
    st.markdown("""
    <div class="hero-header">
        <h1>📊 Detection Results</h1>
        <p>Hasil deteksi hewan lengkap dengan statistik, tabel, dan gambar</p>
    </div>
    """, unsafe_allow_html=True)

    detections = st.session_state.get("detections", None)
    original_image = st.session_state.get("original_image", None)
    result_image = st.session_state.get("result_image", None)

    if detections is None or result_image is None:
        st.markdown("""
        <div class="info-card" style="text-align:center; padding:3rem;">
            <div style="font-size:4rem; margin-bottom:1rem;">🔍</div>
            <h3 style="color:#94a3b8;">Belum ada hasil deteksi</h3>
            <p>Silakan buka halaman <strong style="color:#60a5fa;">🔍 Animal Detection</strong> terlebih dahulu
            untuk upload dan mendeteksi hewan.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        names = [d["name"] for d in detections]
        counter = Counter(names)

        # ── Stat cards ──
        st.markdown('<div class="section-title">📈 Statistik Deteksi</div>', unsafe_allow_html=True)

        s1, s2, s3, s4 = st.columns(4)
        top_name = counter.most_common(1)[0][0] if counter else "-"
        top_count = counter.most_common(1)[0][1] if counter else 0

        for col, icon, value, label in [
            (s1, "🐾", len(detections), "Total Hewan"),
            (s2, "🏷️", len(counter), "Jenis Hewan"),
            (s3, "🏆", top_name, "Paling Banyak"),
            (s4, "📊", top_count, f"Jumlah {top_name}"),
        ]:
            col.markdown(f"""
            <div class="stat-card">
                <div class="stat-icon">{icon}</div>
                <div class="stat-value">{value}</div>
                <div class="stat-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Per-species count ──
        st.markdown('<div class="section-title">🏷️ Jumlah per Jenis Hewan</div>', unsafe_allow_html=True)
        species_cols = st.columns(min(len(counter), 6))
        for i, (name, count) in enumerate(counter.most_common()):
            with species_cols[i % len(species_cols)]:
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-icon">🐾</div>
                    <div class="stat-value">{count}</div>
                    <div class="stat-label">{name}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Side-by-side images ──
        st.markdown('<div class="section-title">🖼️ Perbandingan Gambar</div>', unsafe_allow_html=True)

        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(original_image, caption="📷 Gambar Asli", use_container_width=True)
        with img_col2:
            st.image(result_image, caption="🔍 Hasil Deteksi", use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Detection table ──
        st.markdown('<div class="section-title">📋 Tabel Detail Deteksi</div>', unsafe_allow_html=True)

        table_data = []
        for i, d in enumerate(detections, 1):
            x1, y1, x2, y2 = d["bbox"]
            table_data.append({
                "No": i,
                "Nama Hewan": d["name"],
                "Confidence": f'{d["confidence"]*100:.1f}%',
                "X1": x1,
                "Y1": y1,
                "X2": x2,
                "Y2": y2,
                "Lebar (px)": x2 - x1,
                "Tinggi (px)": y2 - y1,
            })

        df = pd.DataFrame(table_data)
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "No": st.column_config.NumberColumn("No", width="small"),
                "Nama Hewan": st.column_config.TextColumn("Nama Hewan", width="medium"),
                "Confidence": st.column_config.TextColumn("Confidence", width="small"),
            },
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Download ──
        st.markdown('<div class="section-title">💾 Download Hasil</div>', unsafe_allow_html=True)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="📥 Download Hasil (PNG)",
                data=image_to_bytes(result_image, "PNG"),
                file_name="animal_detection_result.png",
                mime="image/png",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="📥 Download Hasil (JPG)",
                data=image_to_bytes(result_image, "JPEG"),
                file_name="animal_detection_result.jpg",
                mime="image/jpeg",
                use_container_width=True,
            )


# ═══════════════════════════════════════════════════════════════════════════
# Page: About
# ═══════════════════════════════════════════════════════════════════════════

elif page == "ℹ️ About":
    st.markdown("""
    <div class="hero-header">
        <h1>ℹ️ About</h1>
        <p>Informasi mengenai aplikasi dan teknologi yang digunakan</p>
    </div>
    """, unsafe_allow_html=True)

    # App overview
    st.markdown("""
    <div class="info-card">
        <h3>🐾 Animal Detection & Counting System</h3>
        <p>
            Aplikasi <strong>Computer Vision</strong> yang dirancang untuk mendeteksi dan menghitung
            berbagai jenis hewan secara otomatis dari gambar yang diunggah pengguna.
            Sistem ini memanfaatkan model <strong>YOLO (You Only Look Once)</strong> untuk melakukan
            object detection secara real-time dengan akurasi tinggi.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Technology stack
    st.markdown('<div class="section-title">🛠️ Teknologi yang Digunakan</div>', unsafe_allow_html=True)

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("""
        <div class="info-card">
            <h3>🤖 YOLO (You Only Look Once)</h3>
            <p>
                YOLO adalah arsitektur deep learning untuk object detection yang terkenal karena
                kecepatan dan akurasinya. Model ini memproses seluruh gambar dalam satu kali inferensi
                (single forward pass), sehingga sangat efisien.
            </p>
            <ul>
                <li><strong>Arsitektur:</strong> Single-stage detector</li>
                <li><strong>Framework:</strong> Ultralytics</li>
                <li><strong>Dataset:</strong> COCO / Custom Animal Dataset</li>
                <li><strong>Kecepatan:</strong> Real-time inference</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with t2:
        st.markdown("""
        <div class="info-card">
            <h3>📚 Tech Stack</h3>
            <ul>
                <li><strong>Python</strong> — Bahasa pemrograman utama</li>
                <li><strong>Streamlit</strong> — Framework web interaktif</li>
                <li><strong>Ultralytics YOLO</strong> — Model object detection</li>
                <li><strong>OpenCV</strong> — Pemrosesan & anotasi gambar</li>
                <li><strong>Pillow (PIL)</strong> — Pembacaan format gambar</li>
                <li><strong>Pandas</strong> — Tabel data hasil deteksi</li>
                <li><strong>NumPy</strong> — Operasi array numerik</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # How YOLO works
    st.markdown('<div class="section-title">🔬 Cara Kerja YOLO</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <ol style="color:#cbd5e1; line-height:2.2;">
            <li><strong style="color:#60a5fa;">Input Gambar</strong> — Gambar dimasukkan ke dalam jaringan neural.</li>
            <li><strong style="color:#60a5fa;">Feature Extraction</strong> — Backbone CNN mengekstrak fitur visual dari gambar.</li>
            <li><strong style="color:#60a5fa;">Detection Head</strong> — Model memprediksi bounding box, kelas objek, dan confidence score.</li>
            <li><strong style="color:#60a5fa;">Non-Maximum Suppression (NMS)</strong> — Menghilangkan duplikasi deteksi pada objek yang sama.</li>
            <li><strong style="color:#60a5fa;">Output</strong> — Hasil akhir berupa daftar objek terdeteksi beserta lokasi dan confidence-nya.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Supported animals
    st.markdown('<div class="section-title">🐾 Hewan yang Dapat Dideteksi</div>', unsafe_allow_html=True)

    if selected_model_key == "coco":
        animal_list = list(COCO_ANIMAL_NAMES.values())
    else:
        try:
            model, _ = load_model(selected_model_key)
            animal_list = list(model.names.values()) if hasattr(model, "names") else []
        except Exception:
            animal_list = []

    if animal_list:
        animal_emojis = {
            "bird": "🐦", "cat": "🐱", "dog": "🐶", "horse": "🐴",
            "sheep": "🐑", "cow": "🐄", "elephant": "🐘", "bear": "🐻",
            "zebra": "🦓", "giraffe": "🦒",
        }
        a_cols = st.columns(min(len(animal_list), 5))
        for i, name in enumerate(animal_list):
            emoji = animal_emojis.get(name.lower(), "🐾")
            with a_cols[i % len(a_cols)]:
                st.markdown(f"""
                <div class="stat-card">
                    <div style="font-size:2.5rem;">{emoji}</div>
                    <div class="stat-label" style="margin-top:0.5rem; font-size:0.95rem; color:#e2e8f0; font-weight:600;">
                        {name.capitalize()}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Team
    st.markdown('<div class="section-title">👥 Tim Pengembang — Kelompok 4</div>', unsafe_allow_html=True)

    team = [
        ("👨‍💻", "M. Anis Fathin", "2408107010045"),
        ("👨‍💻", "Khalish Aufa", "2408107010068"),
        ("👨‍💻", "Muhammad Al-Hadziq Tarmizi", "2108107010022"),
    ]
    team_cols = st.columns(3)
    for col, (icon, name, nim) in zip(team_cols, team):
        col.markdown(f"""
        <div class="team-card">
            <div style="font-size:2.5rem;">{icon}</div>
            <h4>{name}</h4>
            <p>{nim}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card" style="text-align:center; margin-top:2rem;">
        <p style="color:#94a3b8;">
            <strong style="color:#60a5fa;">UAS Praktikum Visi Komputer</strong><br>
            Universitas Syiah Kuala — 2026
        </p>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# Footer
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="footer">
    <p>🐾 Animal Detection & Counting System — Powered by YOLO & Streamlit</p>
    <p>UAS Praktikum Visi Komputer — Kelompok 4 — © 2026</p>
</div>
""", unsafe_allow_html=True)
