"""Unit and WebSocket/API integration tests for SightTrack."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.analytics import SceneAnalytics
from app.main import app
from app.scenes import FootballScene, TrafficScene
from app.tracker import ByteTrackerLite, Detection, compute_iou


def test_iou_computation():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert 0.1 < compute_iou((0, 0, 10, 10), (5, 5, 15, 15)) < 0.2


def test_bytetracker_maintains_id_and_recovers_low_conf():
    tracker = ByteTrackerLite(fps=20.0)
    t1 = tracker.update([Detection((10, 10, 50, 50), 0.9, "car")])
    assert len(t1) == 1
    orig_id = t1[0].track_id

    # Low-confidence detection recovered by Stage 2 association
    t2 = tracker.update([Detection((14, 12, 54, 52), 0.35, "car")])
    assert len(t2) == 1
    assert t2[0].track_id == orig_id


def test_traffic_tripwire_and_heatmap():
    sim = TrafficScene(seed=1)
    tracker = ByteTrackerLite(fps=20.0)
    analytics = SceneAnalytics(scene="traffic")
    for _ in range(90):
        dets = sim.step()
        tracks = tracker.update(dets)
        stats = analytics.update(tracks)
    assert stats["total_crossings"] >= 1
    b64 = analytics.render_heatmap_png_b64()
    assert len(b64) > 100


def test_football_scene_tracks_players():
    sim = FootballScene(seed=3)
    tracker = ByteTrackerLite(fps=20.0, meters_per_pixel=0.025)
    analytics = SceneAnalytics(scene="football")
    for _ in range(15):
        tracks = tracker.update(sim.step())
        stats = analytics.update(tracks)
    assert stats["active_objects"] == 11


def test_health_and_websocket_stream():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert "traffic" in h.json()["scenes"]

        with client.websocket_connect("/ws/stream?scene=traffic") as ws:
            frame = ws.receive_json()
            assert frame["scene"] == "traffic"
            assert "tracks" in frame
            assert "stats" in frame
            ws.send_json({"scene": "football"})
            next_frame = ws.receive_json()
            assert next_frame["scene"] in ("traffic", "football")
