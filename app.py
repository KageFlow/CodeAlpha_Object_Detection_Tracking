import tempfile
from pathlib import Path

import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="VisionTrack | Object Detection", page_icon="🎯", layout="wide")
st.title("🎯 VisionTrack")
st.caption("Object detection and tracking · YOLO + OpenCV")
st.info(
    "Upload a short video. The model detects objects frame-by-frame and assigns tracking IDs where tracking is supported."
)

conf = st.sidebar.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05)
model_choice = st.sidebar.selectbox("Model", ["yolo11n.pt", "yolov8n.pt"], index=0)
uploaded = st.file_uploader("Choose a video file", type=["mp4", "mov", "avi", "mkv"])

# Keep last successful result across Streamlit reruns
if "annotated_video" not in st.session_state:
    st.session_state["annotated_video"] = None
if "last_frames" not in st.session_state:
    st.session_state["last_frames"] = 0

if uploaded:
    st.video(uploaded)

    if st.button("Run detection + tracking", type="primary"):
        progress = st.progress(0)
        status = st.empty()
        st.session_state["annotated_video"] = None  # clear previous result

        try:
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / Path(uploaded.name).name
                source.write_bytes(uploaded.getvalue())

                model = YOLO(model_choice)  # downloads pretrained weights on first use
                cap = cv2.VideoCapture(str(source))
                if not cap.isOpened():
                    raise RuntimeError("Could not open the uploaded video. Try another file or codec.")

                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

                if width <= 0 or height <= 0:
                    raise RuntimeError("Invalid video dimensions.")

                output = Path(tmp) / "annotated.mp4"
                # mp4v is widely available; some environments prefer avc1
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output), fourcc, fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError("Could not create video writer. Check OpenCV build / codec support.")

                frame_no = 0
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break

                        results = model.track(
                            frame,
                            persist=True,
                            conf=conf,
                            verbose=False,
                            tracker="bytetrack.yaml",
                        )

                        if results and len(results) > 0:
                            annotated = results[0].plot()
                        else:
                            annotated = frame  # fallback: original frame

                        writer.write(annotated)
                        frame_no += 1

                        if frame_no % 5 == 0 or frame_no == total:
                            progress.progress(min(frame_no / total, 1.0))
                            status.write(f"Processed {frame_no:,} / {total:,} frames")
                finally:
                    cap.release()
                    writer.release()

                progress.progress(1.0)
                status.success(f"Finished: {frame_no:,} frames processed.")

                if frame_no == 0:
                    st.warning("No frames were processed. The video may be empty or unsupported.")
                else:
                    video_bytes = output.read_bytes()
                    st.session_state["annotated_video"] = video_bytes
                    st.session_state["last_frames"] = frame_no

        except Exception as exc:
            st.error("Processing failed. See technical detail below.")
            st.caption(f"{type(exc).__name__}: {exc}")
            st.session_state["annotated_video"] = None

    # Show last successful result (survives slider / other interactions)
    if st.session_state["annotated_video"]:
        st.subheader("Annotated result")
        st.video(st.session_state["annotated_video"])
        st.download_button(
            "Download annotated video",
            st.session_state["annotated_video"],
            file_name="visiontrack_output.mp4",
            mime="video/mp4",
        )
        st.caption(f"Last run processed {st.session_state['last_frames']:,} frames.")
else:
    st.markdown("**Workflow**")
    st.write(
        "1. Upload a video.  2. Select confidence.  3. Run tracking.  4. Preview and download the annotated result."
    )
    st.caption(
        "First run downloads the selected pretrained YOLO weights. Processing speed depends on video length and hardware."
    )
