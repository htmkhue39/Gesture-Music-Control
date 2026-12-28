from __future__ import annotations

import csv
import dataclasses
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.decision import Prediction, RuleSettings, to_commands
from src.features import fingertip_distances
from src.filters import filter_sequence
from src.joint_angles import joint_angles
from src.live_eval import FrameRow, events
from src.normalize import normalize_batch

LEAD_MS = 500


@dataclass(frozen=True)
class Attempt:
    onset_ms: int
    begin_ms: float
    end_ms: float


@dataclass(frozen=True)
class Clip:
    person: str
    split: str
    seconds: float
    in_segment: np.ndarray
    detected: np.ndarray
    handedness: np.ndarray
    landmarks: np.ndarray
    t_ms: np.ndarray


def smooth_predictions(preds: Sequence[Prediction], window: int) -> list[Prediction]:
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be a whole number >= 1, got {window!r}")
    if window == 1:
        return list(preds)
    recent: deque[Prediction] = deque(maxlen=window)
    out = []
    for p in preds:
        recent.append(p)
        score: dict[str, float] = {}
        for q in recent:
            if q.label is not None:
                score[q.label] = score.get(q.label, 0.0) + q.confidence
        if score:
            label = max(score, key=score.get)
            out.append(Prediction(label, score[label] / window))
        else:
            out.append(Prediction(None, 0.0))
    return out


def fires(preds: Sequence[Prediction], settings: RuleSettings, window: int = 1) -> list[tuple[int, str]]:
    no_repeats = dataclasses.replace(settings, repeat_classes=frozenset())
    return to_commands(smooth_predictions(preds, window), no_repeats)


def rows_to_predictions(rows: Sequence[FrameRow]) -> list[Prediction]:
    return [Prediction(r.label, r.confidence) for r in rows]


def find_attempts(rows: Sequence[FrameRow], gesture: str, count: int,
                  settings: RuleSettings = RuleSettings(), lead_ms: float = LEAD_MS) -> list[Attempt]:
    command = settings.commands[gesture]
    onsets = [rows[e.onset].start_ms for e in events(rows, settings) if e.command == command]
    while len(onsets) > count:
        gaps = np.diff(onsets)
        del onsets[int(np.argmin(gaps)) + 1]
    begins = [o - lead_ms for o in onsets]
    ends = begins[1:] + [math.inf]
    return [Attempt(o, b, e) for o, b, e in zip(onsets, begins, ends)]


def score_attempts(fired: Sequence[tuple[float, str]], attempts: Sequence[Attempt],
                   command: str) -> dict:
    delays, wrong, double = [], 0, 0
    wrong = sum(c != command for _, c in fired)
    for a in attempts:
        right = [t for t, c in fired if c == command and a.begin_ms <= t < a.end_ms]
        if right:
            delays.append(right[0] - a.onset_ms)
            double += len(right) - 1
    return {"attempts": len(attempts), "hits": len(delays), "wrong": wrong, "double": double,
            "delays": delays}


def poisson_interval(count: int, exposure: float, level: float = 0.95) -> tuple[float, float]:
    from scipy.stats import chi2

    tail = (1 - level) / 2
    low = chi2.ppf(tail, 2 * count) / 2 if count else 0.0
    high = chi2.ppf(1 - tail, 2 * (count + 1)) / 2
    return float(low / exposure), float(high / exposure)


def frames_for(ms: float, fps: float, minimum: int = 1) -> int:
    return max(minimum, int(math.floor(ms * fps / 1000 + 0.5)))


def load_clips(folder: Path, label: str = "no_gesture", limit: int = 0) -> list[Clip]:
    with open(Path(folder) / "clips.csv", newline="", encoding="utf-8") as f:
        index = [r for r in csv.DictReader(f) if r["label"] == label]
    clips = []
    for r in index[:limit] if limit else index:
        with np.load(Path(folder) / "raw" / f"{r['clip_id']}.npz") as z:
            seg = z["in_segment"].astype(bool)
            clips.append(Clip(r["user_id"], r["split"], float(seg.sum() / z["fps"]), seg,
                              z["detected"].astype(bool), z["handedness"].astype(str),
                              z["lm"].astype(np.float64), z["t_ms"].astype(np.float64)))
    return clips


def filter_landmarks(clip: Clip, flt) -> Clip:
    return dataclasses.replace(clip, landmarks=filter_sequence(clip.landmarks, flt, clip.t_ms))


def feature_matrix(landmarks: np.ndarray, handedness: Sequence[str], features: str) -> np.ndarray:
    if features == "ux":
        out, _, _ = normalize_batch(landmarks, handedness, rotate=False)
        return out[:, :, :2].reshape(len(out), -1)
    if features not in ("nx", "nx_angle", "geom"):
        raise ValueError(f"unknown feature set {features!r}")
    if features == "geom":
        out, _, angle = normalize_batch(landmarks, handedness, rotate=False)
        parts = [fingertip_distances(out), joint_angles(out, 3)]
    else:
        out, _, angle = normalize_batch(landmarks, handedness, rotate=True)
        parts = [out[:, :, :2].reshape(len(out), -1)]
        if features == "nx":
            return parts[0]
    return np.hstack(parts + [np.sin(angle)[:, None], np.cos(angle)[:, None]])


def classify_clips(clips: Sequence[Clip], model, features: str = "ux") -> list[list[Prediction]]:
    found = [np.flatnonzero(c.detected) for c in clips]
    X = feature_matrix(np.concatenate([c.landmarks[i] for c, i in zip(clips, found)]),
                       np.concatenate([c.handedness[i] for c, i in zip(clips, found)]), features)
    good = np.isfinite(X).all(axis=1)
    proba = np.zeros((len(X), len(model.classes_)))
    proba[good] = model.predict_proba(X[good])
    best = proba.argmax(axis=1)
    out, at = [], 0
    for c, idx in zip(clips, found):
        preds = [Prediction(None, 0.0)] * len(c.detected)
        for i in idx:
            if good[at]:
                preds[i] = Prediction(str(model.classes_[best[at]]), float(proba[at, best[at]]))
            at += 1
        out.append(preds)
    return out


def segment_stream(clip: Clip, preds: Sequence[Prediction]) -> list[Prediction]:
    inside = np.flatnonzero(clip.in_segment)
    if len(inside) == 0:
        return []
    first, last = int(inside[0]), int(inside[-1])
    out = list(preds[first:last + 1])
    before = preds[first - 1].label if first > 0 else None
    for i, p in enumerate(out):
        if before is None or p.label != before:
            break
        out[i] = Prediction(None, 0.0)
    return out


def false_commands(streams: Sequence[Sequence[Prediction]], settings: RuleSettings, window: int = 1,
                   step: int = 1, phase: int = 0) -> list[int]:
    return [len(fires(p[phase::step], settings, window)) for p in streams]


def rate_per_person(clips: Sequence[Clip], counts: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    people = sorted({c.person for c in clips})
    at = {p: i for i, p in enumerate(people)}
    n, minutes = np.zeros(len(people)), np.zeros(len(people))
    for c, k in zip(clips, counts):
        n[at[c.person]] += k
        minutes[at[c.person]] += c.seconds / 60
    return n, minutes


def bootstrap_rate(n: np.ndarray, minutes: np.ndarray, other: np.ndarray | None = None,
                   draws: int = 5000, seed: int = 0) -> tuple[float, float]:
    pick = np.random.default_rng(seed).integers(0, len(n), (draws, len(n)))
    top = n if other is None else n - other
    rates = top[pick].sum(axis=1) / minutes[pick].sum(axis=1)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))
