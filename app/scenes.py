"""Deterministic live scene simulators (Hyderabad 3-lane traffic & top-down football pitch)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .config import FRAME_H, FRAME_W
from .tracker import Detection


@dataclass
class SimEntity:
    x: float
    y: float
    w: float
    h: float
    vx: float
    vy: float
    label: str
    color: str
    phase: float = 0.0


class TrafficScene:
    """3-lane Hyderabad traffic simulation with autos, bikes, cars, and buses."""

    SPECS = [
        ("car", 44, 68, "#2ef2c8"),
        ("bike", 20, 38, "#60a5fa"),
        ("auto", 34, 48, "#fbbf24"),
        ("bus", 54, 108, "#f87171"),
    ]

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.entities: list[SimEntity] = []
        self.lane_centers = [FRAME_W / 6, FRAME_W / 2, FRAME_W * 5 / 6]
        for lane in range(3):
            for k in range(2):
                self._spawn(lane, start_y=self.rng.uniform(30, FRAME_H - 30) - k * 140)

    def _spawn(self, lane: int, start_y: float | None = None) -> None:
        label, w, h, color = self.rng.choice(self.SPECS)
        direction = 1 if lane != 1 else -1
        speed = self.rng.uniform(3.2, 6.2) * (0.72 if label == "bus" else 1.15 if label == "bike" else 1.0)
        cx = self.lane_centers[lane] + self.rng.uniform(-42, 42)
        cy = start_y if start_y is not None else (-h if direction > 0 else FRAME_H + h)
        self.entities.append(SimEntity(cx, cy, w, h, 0.0, direction * speed, label, color))

    def step(self) -> list[Detection]:
        dets: list[Detection] = []
        alive: list[SimEntity] = []
        for idx, e in enumerate(self.entities):
            e.y += e.vy
            # Small lateral weaving typical of mixed city traffic
            e.x += math.sin(e.y * 0.03 + idx) * (0.7 if e.label == "bike" else 0.15)
            if -140 <= e.y <= FRAME_H + 140:
                alive.append(e)
                score = self.rng.uniform(0.76, 0.96)
                dets.append(Detection((e.x - e.w / 2, e.y - e.h / 2, e.x + e.w / 2, e.y + e.h / 2), score, e.label, e.color))
        self.entities = alive
        while len(self.entities) < 8:
            self._spawn(self.rng.randrange(3))
        return dets


class FootballScene:
    """Top-down tactical football pitch with 10 tracked players + ball."""

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.t = 0.0
        self.entities: list[SimEntity] = []
        for i in range(5):
            self.entities.append(
                SimEntity(180 + i * 75, 110 + (i % 2) * 200, 26, 26, 0, 0, "home", "#2ef2c8", phase=i * 1.1)
            )
        for i in range(5):
            self.entities.append(
                SimEntity(230 + i * 85, 160 + (i % 2) * 140, 26, 26, 0, 0, "away", "#60a5fa", phase=i * 1.3 + 2.0)
            )
        self.ball = SimEntity(FRAME_W / 2, FRAME_H / 2, 14, 14, 5.2, 3.8, "ball", "#fbbf24")

    def step(self) -> list[Detection]:
        self.t += 0.06
        dets: list[Detection] = []

        # Move ball
        self.ball.x += self.ball.vx
        self.ball.y += self.ball.vy
        if self.ball.x < 55 or self.ball.x > FRAME_W - 55:
            self.ball.vx *= -1
        if self.ball.y < 45 or self.ball.y > FRAME_H - 45:
            self.ball.vy *= -1
        dets.append(Detection((self.ball.x - 7, self.ball.y - 7, self.ball.x + 7, self.ball.y + 7), 0.92, "ball", "#fbbf24"))

        # Move players loosely tracking ball + formation oscillation
        for i, p in enumerate(self.entities):
            target_x = self.ball.x + math.cos(self.t * 0.9 + p.phase) * (95 + (i % 3) * 45)
            target_y = self.ball.y + math.sin(self.t * 1.1 + p.phase) * (75 + (i % 2) * 55)
            target_x = max(50, min(FRAME_W - 50, target_x))
            target_y = max(40, min(FRAME_H - 40, target_y))
            p.x += (target_x - p.x) * 0.075
            p.y += (target_y - p.y) * 0.075
            score = self.rng.uniform(0.78, 0.97)
            dets.append(Detection((p.x - p.w / 2, p.y - p.h / 2, p.x + p.w / 2, p.y + p.h / 2), score, p.label, p.color))
        return dets
