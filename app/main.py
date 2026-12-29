"""FastAPI + WebSocket server for SightTrack real-time object tracking & heatmaps."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse

from .analytics import SceneAnalytics
from .config import DETECTOR_MODE, FRAME_H, FRAME_W, FRONTEND_PATH, TARGET_FPS
from .detector import VideoAnalyzer
from .scenes import FootballScene, TrafficScene
from .tracker import ByteTrackerLite

app = FastAPI(
    title="SightTrack — Real-Time Sports & Traffic CV Tracker",
    description="ByteTrack-style multi-object tracking, per-lane tripwire counting, speed zones, Gaussian heatmaps, optional YOLOv8, and WebSocket overlay streaming.",
    version="1.0.0",
)

video_analyzer = VideoAnalyzer(mode=DETECTOR_MODE)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return HTMLResponse("<h1>SightTrack API running. Visit /docs</h1>")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "video_detector": video_analyzer.backend_name,
        "frame_size": [FRAME_W, FRAME_H],
        "target_fps": TARGET_FPS,
        "scenes": ["traffic", "football"],
    }


@app.post("/api/analyze-video")
async def analyze_video(file: UploadFile = File(...)) -> dict[str, Any]:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail=f"Unsupported video format '{ext}'.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded video is empty.")
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Video exceeds 25 MB limit.")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        report = video_analyzer.analyze_video_file(tmp_path, max_frames=120)
        return {"filename": Path(file.filename or "video").name, **report}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.websocket("/ws/stream")
async def stream_ws(ws: WebSocket, scene: str = "traffic") -> None:
    await ws.accept()
    current_scene = scene if scene in ("traffic", "football") else "traffic"
    sim = TrafficScene() if current_scene == "traffic" else FootballScene()
    tracker = ByteTrackerLite(
        fps=TARGET_FPS,
        meters_per_pixel=0.095 if current_scene == "traffic" else 0.025,
    )
    analytics = SceneAnalytics(scene=current_scene)
    frame_interval = 1.0 / max(TARGET_FPS, 1)

    try:
        while True:
            # Handle optional live scene-switch message without blocking frame loop
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=0.001)
                cmd = json.loads(msg)
                if cmd.get("scene") in ("traffic", "football"):
                    current_scene = cmd["scene"]
                    sim = TrafficScene() if current_scene == "traffic" else FootballScene()
                    tracker.reset()
                    tracker.meters_per_pixel = 0.095 if current_scene == "traffic" else 0.025
                    analytics.reset(current_scene)
            except (asyncio.TimeoutError, json.JSONDecodeError):
                pass

            t0 = time.perf_counter()
            dets = sim.step()
            tracks = tracker.update(dets)
            stats = analytics.update(tracks)
            proc_ms = (time.perf_counter() - t0) * 1000.0

            payload: dict[str, Any] = {
                "scene": current_scene,
                "width": FRAME_W,
                "height": FRAME_H,
                "detector": "synthetic-feed+bytetrack" if video_analyzer.requested_mode != "yolo" else video_analyzer.backend_name,
                "processing_ms": round(proc_ms, 2),
                "stats": stats,
                "tracks": [t.to_dict() for t in tracks],
            }
            if analytics.frame_index % 4 == 0:
                payload["heatmap_png"] = analytics.render_heatmap_png_b64()

            await ws.send_json(payload)
            elapsed = time.perf_counter() - t0
            await asyncio.sleep(max(0.01, frame_interval - elapsed))
    except WebSocketDisconnect:
        return
