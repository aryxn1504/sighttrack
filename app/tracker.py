"""ByteTrack-inspired two-stage multi-object tracker using IoU matching & velocity smoothing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


def compute_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float
    label: str
    color: str = "#2ef2c8"


@dataclass
class Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    label: str
    score: float
    color: str
    vx: float = 0.0
    vy: float = 0.0
    age: int = 1
    lost: int = 0
    crossed_line: bool = False
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=26))
    speed_kmh: float = 0.0
    speed_zone: str = "normal"

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def predict_bbox(self) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + self.vx, y1 + self.vy, x2 + self.vx, y2 + self.vy)

    def to_dict(self) -> dict:
        cx, cy = self.center
        return {
            "track_id": self.track_id,
            "bbox": [round(v, 1) for v in self.bbox],
            "center": [round(cx, 1), round(cy, 1)],
            "label": self.label,
            "score": round(self.score, 2),
            "color": self.color,
            "speed_kmh": round(self.speed_kmh, 1),
            "speed_zone": self.speed_zone,
            "crossed_line": self.crossed_line,
            "trail": [[round(px, 1), round(py, 1)] for px, py in self.trail],
        }


class ByteTrackerLite:
    """Two-stage association tracker (high-confidence pass, then low-confidence recovery pass)."""

    def __init__(
        self,
        high_thresh: float = 0.55,
        low_thresh: float = 0.25,
        iou_thresh: float = 0.25,
        max_lost: int = 12,
        fps: float = 20.0,
        meters_per_pixel: float = 0.06,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self.fps = fps
        self.meters_per_pixel = meters_per_pixel
        self._next_id = 1
        self.tracks: dict[int, Track] = {}

    def reset(self) -> None:
        self._next_id = 1
        self.tracks.clear()

    def _match(
        self,
        track_ids: list[int],
        dets: list[Detection],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        pairs: list[tuple[float, int, int]] = []
        for tid in track_ids:
            pred = self.tracks[tid].predict_bbox()
            for di, det in enumerate(dets):
                iou = compute_iou(pred, det.bbox)
                if iou >= self.iou_thresh:
                    pairs.append((iou, tid, di))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched: list[tuple[int, int]] = []
        used_t: set[int] = set()
        used_d: set[int] = set()
        for _, tid, di in pairs:
            if tid in used_t or di in used_d:
                continue
            used_t.add(tid)
            used_d.add(di)
            matched.append((tid, di))

        unmatched_t = [tid for tid in track_ids if tid not in used_t]
        unmatched_d = [di for di in range(len(dets)) if di not in used_d]
        return matched, unmatched_t, unmatched_d

    def _apply_update(self, tid: int, det: Detection) -> None:
        tr = self.tracks[tid]
        old_cx, old_cy = tr.center
        tr.bbox = det.bbox
        tr.score = det.score
        tr.label = det.label
        tr.color = det.color
        new_cx, new_cy = tr.center
        dx, dy = new_cx - old_cx, new_cy - old_cy
        # Exponential smoothing on velocity vector
        tr.vx = 0.6 * tr.vx + 0.4 * dx
        tr.vy = 0.6 * tr.vy + 0.4 * dy
        tr.age += 1
        tr.lost = 0
        tr.trail.append((new_cx, new_cy))

        px_per_sec = ((dx * dx + dy * dy) ** 0.5) * self.fps
        inst_kmh = px_per_sec * self.meters_per_pixel * 3.6
        tr.speed_kmh = 0.75 * tr.speed_kmh + 0.25 * inst_kmh

    def update(self, detections: list[Detection]) -> list[Track]:
        high = [d for d in detections if d.score >= self.high_thresh]
        low = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        active_ids = list(self.tracks.keys())
        # Stage 1: match existing tracks to high-confidence detections
        matched_hi, unmatched_t, unmatched_hi_d = self._match(active_ids, high)
        for tid, di in matched_hi:
            self._apply_update(tid, high[di])

        # Stage 2: recover unmatched tracks using low-confidence detections
        matched_lo, still_unmatched_t, _ = self._match(unmatched_t, low)
        for tid, di in matched_lo:
            self._apply_update(tid, low[di])

        # Age out lost tracks
        for tid in still_unmatched_t:
            tr = self.tracks[tid]
            tr.lost += 1
            tr.bbox = tr.predict_bbox()
            if tr.lost > self.max_lost:
                del self.tracks[tid]

        # Spawn new tracks from unmatched high-confidence detections
        for di in unmatched_hi_d:
            det = high[di]
            tid = self._next_id
            self._next_id += 1
            tr = Track(
                track_id=tid,
                bbox=det.bbox,
                label=det.label,
                score=det.score,
                color=det.color,
            )
            tr.trail.append(tr.center)
            self.tracks[tid] = tr

        return [t for t in self.tracks.values() if t.lost == 0]
