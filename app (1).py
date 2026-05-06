"""
Object Detection System — Enhanced
Project  : Object Detection System
Problem  : Detect multiple objects in images AND videos
Tools    : Python, YOLOv8, OpenCV, Streamlit
File     : app.py
Run      : streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import time
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

# ─────────────────────────────────────────────
#  Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Object Detection System",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Object Detection System")
st.markdown("**YOLOv8 powered — Image & Video Detection**")

# ─────────────────────────────────────────────
#  Sidebar — Settings
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    model_path = st.text_input(
        "Model Path",
        value="yolov8n.pt",
        help="yolov8n.pt (fastest) | yolov8s.pt | yolov8m.pt | yolov8l.pt | yolov8x.pt (best accuracy)"
    )

    confidence = st.slider(
        "Confidence Threshold", 
        min_value=0.1, max_value=1.0, value=0.40, step=0.05,
        help="Lower = detect more objects (may include false positives)"
    )

    iou_thresh = st.slider(
        "IOU Threshold (NMS)",
        min_value=0.1, max_value=1.0, value=0.45, step=0.05,
        help="Controls overlap tolerance. Lower = fewer duplicate boxes"
    )

    max_detections = st.number_input(
        "Max Detections per Frame",
        min_value=1, max_value=300, value=100
    )

    show_labels   = st.checkbox("Show Labels",      value=True)
    show_conf     = st.checkbox("Show Confidence",  value=True)
    show_boxes    = st.checkbox("Show Bounding Boxes", value=True)

    line_thickness = st.slider("Box Line Thickness", 1, 5, 2)

    st.divider()
    st.markdown("**Model Size Guide**")
    st.markdown("""
    | Model | Speed | Accuracy |
    |-------|-------|----------|
    | yolov8n | ⚡⚡⚡ | ⭐⭐ |
    | yolov8s | ⚡⚡ | ⭐⭐⭐ |
    | yolov8m | ⚡ | ⭐⭐⭐⭐ |
    | yolov8l | 🐢 | ⭐⭐⭐⭐⭐ |
    """)

# ─────────────────────────────────────────────
#  Load Model (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model(path):
    try:
        model = YOLO(path)
        return model, None
    except Exception as e:
        return None, str(e)

model, model_error = load_model(model_path)

if model_error:
    st.error(f"❌ Model load failed: {model_error}")
    st.stop()

st.success(f"✅ Model loaded: `{model_path}`  |  Classes: {len(model.names)}")

# ─────────────────────────────────────────────
#  Helper — Run Detection on a frame
# ─────────────────────────────────────────────
def run_detection(frame_bgr):
    """Run YOLOv8 on a BGR frame and return annotated frame + stats."""
    results = model.predict(
        source=frame_bgr,
        conf=confidence,
        iou=iou_thresh,
        max_det=max_detections,
        verbose=False,
    )[0]

    annotated = frame_bgr.copy()
    detections = []

    for box in results.boxes:
        cls_id   = int(box.cls[0])
        label    = model.names[cls_id]
        conf_val = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append({"label": label, "confidence": conf_val,
                            "bbox": (x1, y1, x2, y2)})

        if show_boxes:
            color = get_color(cls_id)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_thickness)

            if show_labels or show_conf:
                text_parts = []
                if show_labels:   text_parts.append(label)
                if show_conf:     text_parts.append(f"{conf_val:.2f}")
                text = " ".join(text_parts)

                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                cv2.putText(annotated, text, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    return annotated, detections


def get_color(cls_id):
    """Deterministic color per class."""
    palette = [
        (255,  56,  56), (255, 157,  56), (255, 212,  56),
        ( 56, 255, 112), ( 56, 255, 255), ( 56, 112, 255),
        (255,  56, 255), (212, 255,  56), (255, 100, 150),
        (100, 200, 255),
    ]
    return palette[cls_id % len(palette)]


# ─────────────────────────────────────────────
#  Tabs — Image | Video File | Webcam
# ─────────────────────────────────────────────
tab_img, tab_vid, tab_cam = st.tabs(["🖼️ Image Detection", "🎬 Video Detection", "📷 Webcam"])

# ══════════════════════════════════════════════
#  TAB 1 — IMAGE DETECTION
# ══════════════════════════════════════════════
with tab_img:
    st.subheader("Upload an Image")
    uploaded_imgs = st.file_uploader(
        "Choose image(s)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="img_upload"
    )

    if uploaded_imgs:
        for uploaded in uploaded_imgs:
            pil_img = Image.open(uploaded).convert("RGB")
            frame   = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Original — {uploaded.name}**")
                st.image(pil_img, use_container_width=True)

            with col2:
                with st.spinner("Detecting objects…"):
                    t0 = time.time()
                    annotated, detections = run_detection(frame)
                    elapsed = time.time() - t0

                st.markdown(f"**Detected ({len(detections)} objects | {elapsed*1000:.1f} ms)**")
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

            # Summary table
            if detections:
                from collections import Counter
                counts = Counter(d["label"] for d in detections)
                avg_conf = {lbl: np.mean([d["confidence"] for d in detections if d["label"] == lbl])
                            for lbl in counts}

                rows = [{"Object": lbl, "Count": cnt,
                         "Avg Confidence": f"{avg_conf[lbl]:.2f}"}
                        for lbl, cnt in sorted(counts.items(), key=lambda x: -x[1])]
                st.table(rows)
            else:
                st.info("No objects detected. Try lowering the Confidence Threshold.")

            st.divider()


# ══════════════════════════════════════════════
#  TAB 2 — VIDEO DETECTION
# ══════════════════════════════════════════════
with tab_vid:
    st.subheader("Upload a Video")
    uploaded_video = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov", "mkv", "wmv", "flv"],
        key="vid_upload"
    )

    if uploaded_video:
        # Write to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_video.name).suffix)
        tfile.write(uploaded_video.read())
        tfile.flush()

        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS) or 25
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        st.info(f"📹 **{uploaded_video.name}** — {total_frames} frames | {fps:.1f} FPS | {width}×{height}")

        col_a, col_b = st.columns(2)
        with col_a:
            frame_skip = st.number_input("Process every N-th frame", 1, 30, 2,
                                          help="1 = every frame (slow). 2 = every other frame, etc.")
        with col_b:
            save_output = st.checkbox("Save output video", value=True)

        if st.button("▶ Start Video Detection", type="primary"):
            progress    = st.progress(0, text="Processing video…")
            display_col = st.empty()
            stats_col   = st.empty()

            # Output video writer
            out_path = None
            writer   = None
            if save_output:
                out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
                fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
                writer   = cv2.VideoWriter(out_path, fourcc, fps / frame_skip, (width, height))

            frame_idx   = 0
            processed   = 0
            all_labels  = []

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                if frame_idx % frame_skip != 0:
                    continue

                annotated, detections = run_detection(frame)
                all_labels.extend(d["label"] for d in detections)

                if writer:
                    writer.write(annotated)

                # Show every 5th processed frame to avoid UI slowdown
                processed += 1
                if processed % 5 == 0:
                    display_col.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        caption=f"Frame {frame_idx}/{total_frames}",
                        use_container_width=True
                    )
                    pct = min(frame_idx / max(total_frames, 1), 1.0)
                    progress.progress(pct, text=f"Frame {frame_idx}/{total_frames}")

            cap.release()
            if writer:
                writer.release()

            progress.progress(1.0, text="✅ Done!")

            # Summary
            if all_labels:
                from collections import Counter
                counts = Counter(all_labels)
                st.subheader("📊 Detection Summary")
                rows = [{"Object": lbl, "Total Detections": cnt}
                        for lbl, cnt in sorted(counts.items(), key=lambda x: -x[1])]
                st.table(rows)

            # Download button
            if out_path and Path(out_path).exists():
                with open(out_path, "rb") as f:
                    st.download_button(
                        label="⬇️ Download Annotated Video",
                        data=f,
                        file_name="detected_output.mp4",
                        mime="video/mp4"
                    )


# ══════════════════════════════════════════════
#  TAB 3 — WEBCAM (real-time)
# ══════════════════════════════════════════════
with tab_cam:
    st.subheader("Real-time Webcam Detection")
    st.warning("⚠️ Webcam requires running Streamlit **locally** (not on a hosted server).")

    camera_index = st.number_input("Camera Index", 0, 10, 0,
                                    help="Usually 0 for built-in webcam, 1 for external")
    max_webcam_frames = st.number_input("Max Frames to Capture", 10, 500, 100)

    if st.button("📷 Start Webcam Detection", type="primary"):
        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            st.error(f"❌ Cannot open camera index {camera_index}")
        else:
            frame_placeholder = st.empty()
            stats_placeholder = st.empty()
            stop_btn          = st.button("⏹ Stop")

            for _ in range(max_webcam_frames):
                if stop_btn:
                    break
                ret, frame = cap.read()
                if not ret:
                    st.warning("Frame read failed.")
                    break

                annotated, detections = run_detection(frame)
                frame_placeholder.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_container_width=True
                )

                if detections:
                    labels = ", ".join(set(d["label"] for d in detections))
                    stats_placeholder.success(f"Detected: {labels}")

            cap.release()
            st.info("Webcam stopped.")
