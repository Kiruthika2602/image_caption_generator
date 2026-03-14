"""
📸 Image Caption Generator
Streamlit app — YOLOv8l + BLIP-Large + EasyOCR
"""

import streamlit as st
from PIL import Image
import io

from yolo_detector import detect_objects
from caption_generator import generate_caption, summarise_detections
from ocr_reader import extract_text
from image_preprocessor import preprocess_image
from utils import merge_ocr_lines, clean_caption


# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Image Caption Generator",
    page_icon="📸",
    layout="wide",
)

# ── CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
.caption-box {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 20px 24px;
    border-radius: 12px;
    font-size: 1.2rem;
    font-weight: 500;
    text-align: center;
    margin: 10px 0;
    box-shadow: 0 4px 15px rgba(102,126,234,0.4);
}
.detection-tag {
    display: inline-block;
    background: #f0f2f6;
    border: 1px solid #d0d3e0;
    border-radius: 20px;
    padding: 4px 12px;
    margin: 4px;
    font-size: 0.85rem;
    color: #333;
}
.stat-card {
    background: #f8f9ff;
    border-left: 4px solid #667eea;
    padding: 10px 16px;
    border-radius: 8px;
    margin: 6px 0;
}
.section-title {
    font-size: 1rem;
    font-weight: 600;
    color: #555;
    margin-bottom: 8px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.illustration-warning {
    background: #fff8e1;
    border-left: 4px solid #ffc107;
    padding: 10px 16px;
    border-radius: 8px;
    margin: 6px 0;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# ── Header ───────────────────────────────────────────────
st.title("📸 Image Caption Generator")
st.markdown(
    "Upload an image — **YOLOv8l detects objects**, **BLIP-Large generates captions**, "
    "and **EasyOCR extracts text** from the image."
)
st.markdown("---")


# ── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    confidence = st.slider(
        "Detection Confidence Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.25,
        step=0.05,
        help="Detections below 0.40 are automatically filtered as they are almost always incorrect."
    )

    model_choice = st.selectbox(
        "YOLO Model",
        options=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"],
        index=3,
        help="Larger = more accurate but slower. YOLOv8l recommended."
    )

    st.markdown("---")
    st.markdown("### 🛠️ Tech Stack")
    st.markdown("""
- **Object Detection:** YOLOv8l
- **Caption Model:** BLIP-Large
- **Text Detection:** EasyOCR
- **Image Enhancement:** OpenCV
- **UI:** Streamlit
""")
    st.markdown("---")
    st.markdown("### 📖 Pipeline")
    st.markdown("""
1️⃣ Upload image  
2️⃣ Image preprocessing  
3️⃣ YOLO object detection  
4️⃣ BLIP caption (guided by detections)  
5️⃣ OCR text extraction  
""")


# ── Upload ───────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "📤 Upload an image",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)


if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    w, h = image.size
    if max(w, h) > 4000:
        st.warning("⚠️ Very large image — will be resized automatically.")

    # ── Preprocess ────────────────────────────────────────
    with st.spinner("🧠 Enhancing image quality..."):
        try:
            processed_image = preprocess_image(image)
        except Exception as e:
            st.warning(f"Preprocessing skipped: {e}")
            processed_image = image

    # ── YOLO Detection ────────────────────────────────────
    with st.spinner("🔍 Detecting objects..."):
        try:
            annotated_img, detections, object_counts, detected_labels, image_type = detect_objects(
                processed_image, confidence, model_choice
            )
        except Exception as e:
            st.error(f"Object detection failed: {e}")
            annotated_img, detections, object_counts, detected_labels, image_type = (
                image, [], {}, [], "photo"
            )

    # ── Caption (guided by detected objects) ─────────────
    with st.spinner("🤖 Generating caption..."):
        try:
            caption = generate_caption(processed_image, detected_labels)
        except Exception as e:
            st.error(f"Caption generation failed: {e}")
            caption = "Caption unavailable."

    # ── OCR ───────────────────────────────────────────────
    with st.spinner("📝 Extracting text..."):
        try:
            detected_text = extract_text(processed_image)
        except Exception as e:
            st.warning(f"OCR failed: {e}")
            detected_text = ""

    # ── Caption Display ───────────────────────────────────
    st.markdown(
        f'<div class="caption-box">💬 {caption}</div>',
        unsafe_allow_html=True
    )

    # ── Image Type Warning ───────────────────────────────
    if image_type == "illustration":
        st.markdown(
            '<div class="illustration-warning">'
            '🎨 <b>Illustration / Drawing detected</b> — '
            'YOLO is trained on real photographs. Object detection on sketches, '
            'cartoons, or line art is unreliable. Results may be inaccurate.'
            '</div>',
            unsafe_allow_html=True
        )
    elif image_type == "render":
        st.markdown(
            '<div class="illustration-warning">'
            '🏗️ <b>3D Render / AI Art detected</b> — '
            'This appears to be a computer-generated or AI-generated image. '
            'Object detection works with moderate accuracy on renders.'
            '</div>',
            unsafe_allow_html=True
        )

    # ── Image Columns ─────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<p class="section-title">📷 Original Image</p>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)

    with col2:
        st.markdown('<p class="section-title">🎯 Detected Objects</p>', unsafe_allow_html=True)
        if detections:
            st.image(annotated_img, use_container_width=True)
            buf = io.BytesIO()
            annotated_img.save(buf, format="PNG")
            st.download_button(
                label="⬇️ Download Annotated Image",
                data=buf.getvalue(),
                file_name="annotated.png",
                mime="image/png"
            )
        else:
            st.image(image, use_container_width=True)
            if image_type == "illustration":
                st.info("🎨 Illustration / Drawing — YOLO detection not reliable for this image type.")
            elif image_type == "render":
                st.info("🏗️ 3D Render / AI Art — No recognisable COCO objects found in this render.")
            else:
                st.info(
                    "ℹ️ No objects detected. Normal for landscapes, nature, or abstract images. "
                    "YOLO detects 80 everyday object classes only."
                )

    st.markdown("---")

    # ── Detection Summary ─────────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<p class="section-title">📊 Object Summary</p>', unsafe_allow_html=True)
        if object_counts:
            for label, count in sorted(object_counts.items(), key=lambda x: -x[1]):
                st.markdown(
                    f'<div class="stat-card">🔹 <b>{label.title()}</b> — {count} detected</div>',
                    unsafe_allow_html=True
                )
        else:
            st.info("No objects found.")

    with col4:
        st.markdown('<p class="section-title">🏷️ All Detections</p>', unsafe_allow_html=True)
        if detections:
            tags_html = "".join(
                f'<span class="detection-tag">{d["label"]} {d["confidence"]}%</span>'
                for d in sorted(detections, key=lambda x: -x["confidence"])
            )
            st.markdown(tags_html, unsafe_allow_html=True)
        else:
            st.info("No detections to show.")

    st.markdown("---")

    # ── OCR ───────────────────────────────────────────────
    st.markdown("### 📝 Detected Text (OCR)")
    if detected_text:
        st.write(detected_text)
    else:
        st.info("No text detected in this image.")

    st.markdown("---")

    # ── Metrics ───────────────────────────────────────────
    m1, m2, m3 = st.columns(3)
    m1.metric("🎯 Total Objects", len(detections))
    m2.metric("🗂️ Unique Classes", len(object_counts))
    top_conf = max((d["confidence"] for d in detections), default=0)
    m3.metric("⭐ Top Confidence", f"{top_conf}%")

    # ── Copy Caption ──────────────────────────────────────
    st.markdown("### 📋 Copy Caption")
    st.code(caption, language=None)

else:
    st.info("👆 Upload an image above to get started!")
    st.markdown("""
### 💡 Try images with
• Animals • Street scenes • Indoor rooms  
• Posters with quotes • Kitchen scenes • People
""")