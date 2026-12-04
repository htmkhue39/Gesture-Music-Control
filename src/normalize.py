"""Landmark normalization (task 9).

Steps, for each hand of 21 MediaPipe landmarks (x, y, z):
  1. translate: the wrist (landmark 0) goes to the origin;
  2. mirror:    left hands are flipped in x, so every hand looks like a right hand;
  3. scale:     divide by the palm size = the larger of two 2-D palm distances:
                wrist -> middle-finger MCP (0 -> 9) and index MCP -> pinky MCP (5 -> 17);
  4. rotate:    turn the hand in the image plane so wrist -> middle MCP points straight up,
                i.e. landmark 9 ends on the negative y axis at (0, -r), r <= 1 (r = 1 unless the
                knuckle line was the longer distance); image y grows downwards.

The rotation that was removed is returned as `angle` (radians, clockwise on screen, 0 =
fingers up). Rotation makes every hand upright, so the rotated coordinates alone cannot tell
an index finger pointing up from one pointing sideways (or a thumb up from a hand turned 90
degrees). That direction is only kept in `angle`. Because direction is part of the meaning of
our gestures, normalize_csv writes two coordinate sets:
  ux.. uy.. uz..  steps 1-3 only (not rotated, direction kept)
  nx.. ny.. nz..  steps 1-4 (rotated upright, direction only in angle)
Which one works better is decided by the classifier experiments (tasks 11-12).

z is scaled with the same factor but not rotated (the rotation is about the z axis).
Works on any unit (pixels or MediaPipe's normalized image coordinates), since only
ratios are kept. With non-square normalized coordinates, convert to pixels first.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17
LM_COLS = [f"{a}{i}" for i in range(21) for a in "xyz"]          # raw columns (task 6 CSV)
UPRIGHT_COLS = [f"u{a}{i}" for i in range(21) for a in "xyz"]   # steps 1-3, not rotated
NORM_COLS = [f"n{a}{i}" for i in range(21) for a in "xyz"]      # steps 1-4, rotated upright
META_COLS = ["image_id", "hand_idx", "label", "source", "user_id", "split", "path",
             "handedness", "hand_score", "hagrid_diff"]
INFO_COLS = ["palm_size", "angle", "angle_sin", "angle_cos"]
_EPS = 1e-9


def normalize_batch(hands: np.ndarray, handedness=None, mirror_left: bool = True,
                    rotate: bool = True):
    """Normalize N hands at once.

    hands: (N, 21, 3) array. handedness: N strings ("Left"/"Right") or None.
    Returns (out (N, 21, 3), palm_size (N,), angle (N,)). Hands with a zero palm size
    come back as NaN.
    """
    lm = np.asarray(hands, dtype=np.float64)
    if lm.ndim != 3 or lm.shape[1:] != (21, 3):
        raise ValueError(f"expected (N, 21, 3) landmarks, got {lm.shape}")
    out = lm - lm[:, WRIST:WRIST + 1, :]

    if mirror_left and handedness is not None:
        left = np.array([str(h).lower() == "left" for h in handedness])
        out[left, :, 0] *= -1

    v = out[:, MIDDLE_MCP, :2]
    # The larger of the two palm distances: when the fingers point at the camera, wrist -> MCP9
    # shrinks towards zero (foreshortening) but the knuckle line 5 -> 17 does not, and the other
    # way round when the hand is seen from the side. On the full data 1% of hands had
    # wrist -> MCP9 below 0.2 x the hand extent, and dividing by it gave coordinates up to 180.
    size = np.maximum(np.linalg.norm(v, axis=1),
                      np.linalg.norm(lm[:, PINKY_MCP, :2] - lm[:, INDEX_MCP, :2], axis=1))
    bad = size < _EPS
    safe = np.where(bad, 1.0, size)
    out = out / safe[:, None, None]

    angle = np.arctan2(v[:, 0], -v[:, 1])           # 0 = up, positive = clockwise on screen
    if rotate:
        c, s = np.cos(angle), np.sin(angle)
        x, y = out[:, :, 0].copy(), out[:, :, 1].copy()
        out[:, :, 0] = c[:, None] * x + s[:, None] * y
        out[:, :, 1] = -s[:, None] * x + c[:, None] * y

    out[bad] = np.nan
    angle = np.where(bad, np.nan, angle)
    return out, np.where(bad, np.nan, size), angle


def normalize_hand(landmarks: np.ndarray, handedness: str | None = None,
                   mirror_left: bool = True, rotate: bool = True):
    """Normalize one hand (21, 3). Returns (out (21, 3), {"palm_size", "angle"})."""
    out, size, angle = normalize_batch(np.asarray(landmarks)[None],
                                       None if handedness is None else [handedness],
                                       mirror_left, rotate)
    if np.isnan(size[0]):
        raise ValueError("palm size is zero: wrist, middle, index and pinky MCPs coincide")
    return out[0], {"palm_size": float(size[0]), "angle": float(angle[0])}


def normalize_csv(src: Path, dst: Path, mirror_left: bool = True,
                  decimals: int = 5) -> tuple[int, int]:
    """Read the raw landmark CSV (task 6), write one normalized row per detected hand.

    Each row holds both coordinate sets: UPRIGHT_COLS (not rotated) and NORM_COLS (rotated).

    Rows without a hand (detected = 0) or with a zero palm size are dropped.
    Returns (rows read, rows written).
    """
    with open(src, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kept = [r for r in rows if str(r.get("detected", "1")).strip() in ("1", "1.0")
            and r.get(LM_COLS[0], "") != ""]
    if kept:
        hands = np.array([[float(r[c]) for c in LM_COLS] for r in kept]).reshape(-1, 21, 3)
        handed = [r.get("handedness", "") for r in kept]
        up, size, angle = normalize_batch(hands, handed, mirror_left, rotate=False)
        out, _, _ = normalize_batch(hands, handed, mirror_left, rotate=True)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(dst, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(META_COLS + INFO_COLS + UPRIGHT_COLS + NORM_COLS)
        for i, r in enumerate(kept):
            if np.isnan(size[i]):
                continue
            a = angle[i]
            info = [round(float(size[i]), 3), round(float(a), decimals),
                    round(float(np.sin(a)), decimals), round(float(np.cos(a)), decimals)]
            wr.writerow([r.get(c, "") for c in META_COLS] + info
                        + [round(float(v), decimals) for v in up[i].reshape(-1)]
                        + [round(float(v), decimals) for v in out[i].reshape(-1)])
            n += 1
    return len(rows), n
