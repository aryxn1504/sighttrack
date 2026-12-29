"""Spatial Gaussian heatmap accumulation, virtual tripwire lane counting, and speed zones."""

from __future__ import annotations

import base64
from collections import Counter

import cv2
import numpy as np

from .config import FRAME_H, FRAME_W
from .tracker import Track


class SceneAnalytics:
    def __init__(self, scene: str = "traffic", width: int = FRAME_W, height: int = FRAME_H) -> None:
        self.scene = scene
        self.width = width
        self.height = height
        self.tripwire_y = int(height * 0.54)
        self.heatmap = np.zeros((height // 4, width // 4), dtype=np.float32)
        self.lane_counts: Counter[str] = Counter()
        self.class_counts: Counter[str] = Counter()
        self.speed_zones: Counter[str] = Counter()
        self.total_crossings = 0
        self.frame_index = 0

    def reset(self, scene: str) -> None:
        self.scene = scene
        self.heatmap.fill(0.0)
        self.lane_counts.clear()
        self.class_counts.clear()
        self.speed_zones.clear()
        self.total_crossings = 0
        self.frame_index = 0

    def _lane_for_x(self, cx: float) -> str:
        third = self.width / 3.0
        if cx < third:
            return "Lane 1 (Left)"
        if cx < third * 2:
            return "Lane 2 (Center)"
        return "Lane 3 (Right)"

    def _classify_speed(self, kmh: float) -> str:
        if self.scene == "football":
            if kmh < 7.0:
                return "walk"
            if kmh < 18.0:
                return "jog"
            return "sprint"
        if kmh < 28.0:
            return "slow"
        if kmh < 58.0:
            return "normal"
        return "fast"

    def update(self, tracks: list[Track]) -> dict:
        self.frame_index += 1
        # Gentle temporal decay so heatmap highlights active hotspots
        self.heatmap *= 0.992
        self.speed_zones.clear()
        if self.scene == "football":
            self.class_counts.clear()

        for tr in tracks:
            cx, cy = tr.center
            tr.speed_zone = self._classify_speed(tr.speed_kmh)
            if self.scene == "football":
                self.class_counts[tr.label] += 1
                if tr.label != "ball":
                    self.speed_zones[tr.speed_zone] += 1
            else:
                self.speed_zones[tr.speed_zone] += 1

            # Accumulate Gaussian point onto downscaled heatmap
            hx = int(np.clip(cx / 4.0, 0, self.heatmap.shape[1] - 1))
            hy = int(np.clip(cy / 4.0, 0, self.heatmap.shape[0] - 1))
            cv2.circle(self.heatmap, (hx, hy), 5, 1.0, -1)

            # Virtual tripwire crossing check (traffic mode)
            if self.scene == "traffic" and not tr.crossed_line and len(tr.trail) >= 2:
                prev_y = tr.trail[-2][1]
                if (prev_y < self.tripwire_y <= cy) or (prev_y > self.tripwire_y >= cy):
                    tr.crossed_line = True
                    self.total_crossings += 1
                    self.lane_counts[self._lane_for_x(cx)] += 1
                    self.class_counts[tr.label] += 1

        speed_tracks = (
            [t for t in tracks if t.label != "ball"] if self.scene == "football" else tracks
        )
        avg_speed = (
            float(np.mean([t.speed_kmh for t in speed_tracks])) if speed_tracks else 0.0
        )
        return {
            "frame": self.frame_index,
            "scene": self.scene,
            "tripwire_y": self.tripwire_y,
            "active_objects": len(tracks),
            "total_crossings": self.total_crossings,
            "avg_speed_kmh": round(avg_speed, 1),
            "lane_counts": {
                "Lane 1 (Left)": self.lane_counts["Lane 1 (Left)"],
                "Lane 2 (Center)": self.lane_counts["Lane 2 (Center)"],
                "Lane 3 (Right)": self.lane_counts["Lane 3 (Right)"],
            },
            "class_counts": dict(self.class_counts),
            "speed_zones": dict(self.speed_zones),
        }

    def render_heatmap_png_b64(self) -> str:
        blurred = cv2.GaussianBlur(self.heatmap, (15, 15), 0)
        max_v = float(blurred.max())
        if max_v > 0:
            norm = np.clip((blurred / max_v) * 255.0, 0, 255).astype(np.uint8)
        else:
            norm = np.zeros_like(blurred, dtype=np.uint8)
        colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        # Convert to BGRA so cool/empty zones stay transparent over the live canvas
        alpha = np.clip((norm.astype(np.float32) * 1.4), 0, 175).astype(np.uint8)
        bgra = cv2.cvtColor(colored, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = alpha
        ok, buf = cv2.imencode(".png", bgra)
        return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""
