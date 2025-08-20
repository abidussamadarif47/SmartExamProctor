# Smart Exam Proctor (Python, OpenCV, MediaPipe)

A lightweight **smart proctoring system** that monitors an exam taker via webcam and flags suspicious events in real time:
- **NO_FACE / ABSENCE**
- **MULTI_FACE** (more than one person)
- **LOOKING_AWAY** (head/gaze estimate)
- Optional **PHONE_DETECTED** (if YOLO is installed)

Events are recorded in **SQLite**, snapshots are saved for evidence, and you can **export CSV** reports.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate # Linux/Mac
pip install -r requirements.txt
```

## Run
```bash
python proctor.py --session "MidTerm-SectionA" --away_yaw 0.25 --max_absence_sec 5
```
- Press **q** to stop. Snapshots go to `snapshots/`.

## Export
```bash
python export_report.py --session "MidTerm-SectionA"
```
CSV saved in `exports/`.

## YOLO (optional)
```bash
pip install ultralytics
# then run with --yolo_model yolov8n.pt
```
