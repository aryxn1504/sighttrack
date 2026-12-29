# SightTrack — Real-Time Sports & Traffic Vision Tracker

![SightTrack Live Demo](assets/demo.gif)

A **Python + OpenCV + FastAPI + WebSocket** real-time computer vision platform performing **ByteTrack-style two-stage multi-object tracking**, **virtual tripwire per-lane counting**, **calibrated speed zones**, and **live Gaussian Turbo heatmaps** — with an optional **YOLOv8 (`ultralytics`)** detector plug-in for uploaded `.mp4` video analysis.

## Pipeline Modes (Transparent by Design)

| Mode | Trigger | Detector | Tracker |
| --- | --- | --- | --- |
| Live Dashboard Stream | `WS /ws/stream?scene=traffic\|football` | Deterministic 2D scene simulator (`synthetic-feed+bytetrack`) | Two-stage IoU + velocity smoothing (`ByteTrackerLite`) |
| Uploaded Video (Default) | `POST /api/analyze-video` | OpenCV MOG2 background subtraction + contour filtering | `ByteTrackerLite` |
| Uploaded Video (Optional GPU/DL) | `SIGHTTRACK_DETECTOR=yolo` + `pip install ultralytics` | Ultralytics `yolov8n.pt` (configurable via `SIGHTTRACK_YOLO_MODEL`) | `ByteTrackerLite` |

## Features

- **Two-Stage Multi-Object Tracker (`app/tracker.py`):** ByteTrack-inspired IoU association (high-confidence match + low-confidence recovery) with exponential velocity smoothing, persistent track IDs, and 26-point motion trails.
- **Two Live Interactive Scenes (`app/scenes.py`):**
  - **Hyderabad 3-Lane Traffic:** Autos, bikes, cars, and buses with a virtual counting tripwire, per-lane counts, vehicle class tallies, calibrated speed (`meters_per_pixel=0.095`), and speed zones (`slow` / `normal` / `fast`).
  - **Football Pitch Tracker:** 10 players + ball with live tracking IDs, motion trails, calibrated player speed (`meters_per_pixel=0.025`), ball-excluded player speed zones (`walk` / `jog` / `sprint`), and team entity counts.
- **Spatial Heatmap & Overlay (`app/analytics.py`):** OpenCV Gaussian-blurred `COLORMAP_TURBO` transparent PNG heatmap streamed over WebSocket alongside live bounding boxes and velocity-smoothed trails.
- **Real Video Upload (`POST /api/analyze-video`):** Upload any `.mp4`/`.avi`/`.mov`/`.mkv`/`.webm` clip (up to 25 MB) to extract frame count, unique tracks, and peak concurrent object count.

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8003
```

Open `http://127.0.0.1:8003/` to watch the live WebSocket overlay, switch between **Hyderabad 3-Lane Traffic** and **Football Pitch Tracker**, toggle the heatmap, or upload a video clip.

## API & Endpoints

- `GET /` — Live pure-black WebSocket overlay dashboard
- `GET /health` — Active video detector backend, frame size, target FPS, supported scenes
- `WS /ws/stream?scene=traffic|football` — Real-time frame JSON + PNG heatmap overlay (`{"scene": "football"}` switches live)
- `POST /api/analyze-video` — Multipart video upload running OpenCV MOG2 (or optional YOLOv8) + `ByteTrackerLite`

## Verification

- **Unit & Integration Tests:** `5/5` passing via `pytest` (IoU math, two-stage ByteTrack ID recovery, traffic tripwire & PNG heatmap generation, football 11-object tracking, health + WebSocket live scene switching).
- **Docker & CI:** Includes `Dockerfile`, `docker-compose.yml`, `render.yaml`, and `.github/workflows/ci.yml`.

```bash
pytest -v
docker compose up --build
```
