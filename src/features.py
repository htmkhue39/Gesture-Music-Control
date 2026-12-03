"""Fingertip-distance features (task 10).

Computed from the normalized landmarks of task 9 (unit = palm size, so the features do not
depend on hand size or distance to the camera). Three groups, 20 features in total:

  tt_<a>_<b>  distance between two fingertips                 10 (all pairs of the 5 tips)
  tw_<f>      distance fingertip -> wrist                       5
  tb_<f>      distance fingertip -> base of the same finger     5 (MCP; for the thumb the
              index MCP, so it measures whether the thumb is tucked in or sticks out)

The first two groups are the ones in the task plan; the third measures how far each finger
is stretched out and raised accuracy on a first sample (see docs/task10-distance-features.md).

Distances are 2-D (x, y) by default: MediaPipe's z is a noisy relative depth.

Limitation: distances do not change when the hand is rotated or mirrored, so they cannot see
direction (thumb up vs down, finger pointing left vs right). The feature table therefore also
carries angle_sin and angle_cos from task 9, to be added in the classifier experiments.
"""
from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from src.normalize import META_COLS, UPRIGHT_COLS

WRIST = 0
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
TIP = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
BASE = {"thumb": 5, "index": 5, "middle": 9, "ring": 13, "pinky": 17}

_PAIRS: list[tuple[str, int, int]] = []
for a, b in combinations(FINGERS, 2):
    _PAIRS.append((f"tt_{a}_{b}", TIP[a], TIP[b]))
for f in FINGERS:
    _PAIRS.append((f"tw_{f}", TIP[f], WRIST))
for f in FINGERS:
    _PAIRS.append((f"tb_{f}", TIP[f], BASE[f]))

FEATURE_NAMES = [n for n, _, _ in _PAIRS]
TIP_TIP = [n for n in FEATURE_NAMES if n.startswith("tt_")]
TIP_WRIST = [n for n in FEATURE_NAMES if n.startswith("tw_")]
TIP_BASE = [n for n in FEATURE_NAMES if n.startswith("tb_")]
CARRY_COLS = ["palm_size", "angle_sin", "angle_cos"]
_A = np.array([a for _, a, _ in _PAIRS])
_B = np.array([b for _, _, b in _PAIRS])


def fingertip_distances(landmarks: np.ndarray, dims: int = 2) -> np.ndarray:
    """(N, 21, 2 or 3) normalized landmarks -> (N, 20) distances, columns as FEATURE_NAMES."""
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.ndim != 3 or lm.shape[1] != 21 or lm.shape[2] < dims:
        raise ValueError(f"expected (N, 21, >={dims}) landmarks, got {lm.shape}")
    lm = lm[:, :, :dims]
    return np.linalg.norm(lm[:, _A] - lm[:, _B], axis=2)


def features_csv(src: Path, dst: Path, dims: int = 2, decimals: int = 5) -> int:
    """Read landmarks_norm.csv (task 9), write one row of distance features per hand.

    Output columns: META_COLS, palm_size, angle_sin, angle_cos, then FEATURE_NAMES.
    Returns the number of rows written.
    """
    with open(src, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    feats = np.empty((0, len(FEATURE_NAMES)))
    if rows:
        lm = np.array([[float(r[c]) for c in UPRIGHT_COLS] for r in rows]).reshape(-1, 21, 3)
        feats = fingertip_distances(lm, dims)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(META_COLS + CARRY_COLS + FEATURE_NAMES)
        for r, v in zip(rows, feats):
            wr.writerow([r.get(c, "") for c in META_COLS + CARRY_COLS]
                        + [round(float(x), decimals) for x in v])
    return len(rows)
