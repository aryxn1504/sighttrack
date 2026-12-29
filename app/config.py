import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"

FRAME_W = 800
FRAME_H = 450
TARGET_FPS = int(os.getenv("SIGHTTRACK_FPS", "20"))
DETECTOR_MODE = os.getenv("SIGHTTRACK_DETECTOR", "opencv").lower()  # "opencv" | "yolo"
YOLO_MODEL = os.getenv("SIGHTTRACK_YOLO_MODEL", "yolov8n.pt")
