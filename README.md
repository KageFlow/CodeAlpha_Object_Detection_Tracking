# CodeAlpha Task 4 — Object Detection and Tracking

Video-based object detection and multi-object tracking using pretrained YOLO, OpenCV frame processing, and ByteTrack IDs.

## Features
- MP4/MOV/AVI/MKV upload
- Adjustable confidence threshold
- Bounding boxes, class labels, and tracking IDs
- Frame-by-frame progress
- Annotated video preview and download

## Run
Python 3.10–3.12 recommended.
```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Model and privacy
The selected pretrained weights are downloaded by Ultralytics on first run. Use videos you have permission to process. The uploaded video is processed in a temporary directory by the app; do not deploy publicly without adding authentication, resource limits, and privacy controls.

## Troubleshooting
- If model download fails, check network access and rerun.
- For memory or speed issues, use a shorter/lower-resolution video and the nano model.
- If the output codec is unsupported on your machine, try an MP4 input or install a compatible OpenCV build.
