from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from src.filters import filter_sequence, make_filter

TRACK_POINTS = [0, 5, 9, 17]
POINTS = {"wrist": 0, "middle_mcp": 9, "middle_tip": 12}
SWIPES = ("swipe_left", "swipe_right")


@dataclass(frozen=True)
class SwipeSettings:
    speed: float = 10.0
    min_frames: int = 2
    min_travel: float = 0.5
    ratio: float = 1.0
    cooldown_ms: float = 700.0
    mirrored: bool = False
    point: int = 12
    filter: str = "lp"
    filter_params: dict = field(default_factory=lambda: {"alpha": 1 / 3})

    def __post_init__(self) -> None:
        for name in ("speed", "min_travel", "ratio", "cooldown_ms"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be a number >= 0, got {v!r}")
        if not isinstance(self.min_frames, int) or isinstance(self.min_frames, bool) or self.min_frames < 1:
            raise ValueError(f"min_frames must be a whole number >= 1, got {self.min_frames!r}")
        if not isinstance(self.point, int) or isinstance(self.point, bool) or not 0 <= self.point <= 20:
            raise ValueError(f"point must be a landmark index 0..20, got {self.point!r}")


def palm_size(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    a = np.linalg.norm(p[..., 2, :2] - p[..., 0, :2], axis=-1)
    b = np.linalg.norm(p[..., 3, :2] - p[..., 1, :2], axis=-1)
    return np.maximum(a, b)


def _points(settings: SwipeSettings) -> list[int]:
    return [settings.point] + TRACK_POINTS


def track(lm: np.ndarray, t_ms: np.ndarray, settings: SwipeSettings = SwipeSettings()):
    pts = np.asarray(lm, dtype=np.float64)[:, _points(settings), :2]
    flt = make_filter(settings.filter, **settings.filter_params)
    pts = filter_sequence(pts, flt, t_ms)
    return pts[:, 0, 0], pts[:, 0, 1], palm_size(pts[:, 1:])


class SwipeDetector:
    def __init__(self, settings: SwipeSettings | None = None) -> None:
        self.settings = settings or SwipeSettings()
        self._filter = make_filter(self.settings.filter, **self.settings.filter_params)
        self._last_fire: float | None = None
        self.reset()

    def reset(self) -> None:
        self._filter.reset()
        self._prev: tuple[float, float, float] | None = None
        self._run_sign = 0
        self._run_frames = 0
        self._run_travel = 0.0
        self._fired = False

    def update(self, landmarks, t_ms: float) -> str | None:
        idx = _points(self.settings)
        if landmarks is None or np.isnan(np.asarray(landmarks, dtype=np.float64)[idx, :2]).any():
            self.reset()
            return None
        pts = self._filter(np.asarray(landmarks, dtype=np.float64)[idx, :2], t_ms)
        return self.step(pts[0, 0], pts[0, 1], float(palm_size(pts[1:])), t_ms)

    def step(self, x: float, y: float, palm: float, t_ms: float) -> str | None:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(palm)) or palm <= 0:
            self._prev = None
            self._end_run()
            return None
        prev, self._prev = self._prev, (x, y, float(t_ms))
        if prev is None or t_ms <= prev[2]:
            return None
        s = self.settings
        dt = (t_ms - prev[2]) / 1000.0
        dx, dy = (x - prev[0]) / palm, (y - prev[1]) / palm
        vx, vy = dx / dt, dy / dt
        sign = 1 if vx > 0 else -1
        if abs(vx) < s.speed or abs(vx) < s.ratio * abs(vy):
            self._end_run()
            return None
        if sign != self._run_sign:
            self._end_run()
            self._run_sign = sign
        self._run_frames += 1
        self._run_travel += abs(dx)
        if self._fired or self._run_frames < s.min_frames or self._run_travel < s.min_travel:
            return None
        if self._last_fire is not None and t_ms - self._last_fire < s.cooldown_ms:
            return None
        self._fired = True
        self._last_fire = float(t_ms)
        to_image_left = sign < 0
        return "swipe_right" if to_image_left != s.mirrored else "swipe_left"

    def _end_run(self) -> None:
        self._run_sign = 0
        self._run_frames = 0
        self._run_travel = 0.0
        self._fired = False


def detect(lm: np.ndarray, t_ms: np.ndarray, settings: SwipeSettings = SwipeSettings(),
           tracked=None) -> list[tuple[int, str]]:
    x, y, palm = tracked if tracked is not None else track(lm, t_ms, settings)
    det = SwipeDetector(settings)
    events = []
    for i in range(len(t_ms)):
        e = det.step(x[i], y[i], palm[i], float(t_ms[i]))
        if e:
            events.append((i, e))
    return events
