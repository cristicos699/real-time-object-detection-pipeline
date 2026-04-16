# Real-Time Object Detection with Event Logging

Real-time object detection on webcam or video using Python, Ultralytics YOLO,
and OpenCV. This project is designed as a clean PC prototype first, with a
clear path to future ONNX and Jetson deployment.

## Why this project is strong for a portfolio

- Runs real object detection with `yolov8n.pt`
- Supports webcam and video-file input
- Draws bounding boxes, class names, confidence scores, and FPS
- Logs detection events to CSV
- Saves a JSON run summary with frames, detections, class counts, and average FPS
- Uses a modular structure that is easy to explain and extend

## Tech stack

- Python
- Ultralytics YOLO
- OpenCV
- NumPy

## Repo structure

```text
Real-Time-Object-Detection/
|-- app.py
|-- requirements.txt
|-- README.md
|-- logs/
|-- models/
|-- sample_videos/
`-- src/
    |-- detector.py
    |-- logger.py
    |-- run_summary.py
    `-- utils.py
```

## Quick start

```powershell
cd "C:\Users\sefu\Documents\New project 3\Real-Time-Object-Detection"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py --source 0
```

Run with a video file:

```powershell
python app.py --source sample_videos/example.mp4
```

## Model setup

Default model path:

```text
models/yolov8n.pt
```

If `models/yolov8n.pt` is present, the app uses it directly. If it is missing
and you keep the default model setting, Ultralytics can download it on first run.

## Output files

Each run creates:

- a CSV event log in `logs/`
- a JSON run summary in `logs/`

The JSON summary includes:

- source used
- total frames processed
- total detections
- detections by class
- average FPS

## Useful commands

Run on CPU explicitly:

```powershell
python app.py --source 0 --device cpu
```

Use a different confidence threshold:

```powershell
python app.py --source 0 --conf-thres 0.35
```

## Future deployment path

This repository is intentionally optimized for a stable local PC version first.
The next deployment steps are:

1. swap the detector backend to ONNX
2. benchmark performance changes
3. port the inference layer to Jetson/TensorRT

That keeps the current project practical for GitHub while showing a clear
engineering roadmap.
