"""Pluggable video detector: OpenCV MOG2 background subtraction by default, optional YOLOv8 via ultralytics."""

from __future__ import annotations

import cv2
import numpy as np

from .config import DETECTOR_MODE, YOLO_MODEL
from .tracker import ByteTrackerLite, Detection


class VideoAnalyzer:
    def __init__(self, mode: str = DETECTOR_MODE) -> None:
        self.requested_mode = mode
        self.backend_name = "opencv-mog2+bytetrack"
        self._yolo = None

        if mode == "yolo":
            try:
                from ultralytics import YOLO

                self._yolo = YOLO(YOLO_MODEL)
                self.backend_name = f"yolov8({YOLO_MODEL})+bytetrack"
            except Exception:
                self._yolo = None
                self.backend_name = "opencv-mog2+bytetrack"

    def detect_frame(self, frame: np.ndarray, bg_subtractor) -> list[Detection]:
        if self._yolo is not None:
            results = self._yolo.predict(frame, verbose=False, conf=0.25)[0]
            dets: list[Detection] = []
            for box in results.boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                cls_id = int(box.cls[0].item())
                label = str(results.names.get(cls_id, "object"))
                score = float(box.conf[0].item())
                dets.append(Detection(bbox=(x1, y1, x2, y2), score=score, label=label, color="#2ef2c8"))
            return dets

        fg = bg_subtractor.apply(frame)
        _, thresh = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dets = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 320:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            score = min(0.95, 0.55 + area / 5000.0)
            dets.append(Detection(bbox=(float(x), float(y), float(x + w), float(y + h)), score=score, label="object", color="#2ef2c8"))
        return dets

    def analyze_video_file(self, video_path: str, max_frames: int = 120) -> dict:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Unable to open uploaded video file.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        tracker = ByteTrackerLite(fps=fps)
        bg = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32, detectShadows=True)

        frames_processed = 0
        total_dets = 0
        unique_ids: set[int] = set()
        peak_objects = 0

        try:
            while frames_processed < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                dets = self.detect_frame(frame, bg)
                total_dets += len(dets)
                tracks = tracker.update(dets)
                peak_objects = max(peak_objects, len(tracks))
                for t in tracks:
                    unique_ids.add(t.track_id)
                frames_processed += 1
        finally:
            cap.release()

        return {
            "detector": self.backend_name,
            "frames_processed": frames_processed,
            "source_fps": round(float(fps), 2),
            "total_detections": total_dets,
            "unique_tracks": len(unique_ids),
            "peak_concurrent_objects": peak_objects,
        }
