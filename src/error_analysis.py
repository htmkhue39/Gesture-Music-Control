"""Error analysis (task 26): which gestures are confused, and when MediaPipe loses the hand.

Pure functions on arrays and table rows; `scripts/error_analysis.py` loads the data, calls them
and writes the tables and figures.

- **Wrong-hand landmarks.** `scripts/extract_landmarks.py` runs MediaPipe on a square crop
  around each annotated HaGRID hand. When it found no hand there, it ran again on the whole
  image and kept the hand with the best score, wherever it was. For a resting second hand that
  was often the other, gesturing hand. The script now rejects such hands, but the landmark
  tables made before the fix still contain them. `landmarks_in_crop` tells whether the stored landmarks
  belong to the annotated hand at all.
- **Confusions** are counted per *kind* of hand: the five gestures, the HaGRID no_gesture
  images, and the resting second hands (also labelled no_gesture), so the two sources of
  no_gesture errors stay apart.
- **Hand loss** is a frame where MediaPipe returns no hand. In HaGRID it is studied against
  the size and brightness of the hand box; in IPN Hand videos against the speed of the hand
  just before it was lost and its distance to the image border.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np

IDLE = "idle_hand"


def landmarks_in_crop(xy: np.ndarray, bbox: Sequence[float], img_w: int, img_h: int,
                      margin: float = 1.5) -> bool:
    """True if the mean of the landmarks lies in the square crop of the annotated hand.

    xy: (21, 2) landmarks in pixels. bbox: HaGRID box (x, y, w, h) as fractions of the image.
    The crop is the one `extract_landmarks.py` uses: centred on the box, side = `margin` times
    the larger side of the box. A hand found in the crop is always inside it, so False means
    that the landmarks come from the whole-image retry and from another place in the image.
    """
    bx, by, bw, bh = bbox
    cx, cy = (bx + bw / 2) * img_w, (by + bh / 2) * img_h
    half = max(bw * img_w, bh * img_h) * margin / 2
    mx, my = np.asarray(xy, dtype=float)[:, :2].mean(axis=0)
    return bool(abs(mx - cx) <= half and abs(my - cy) <= half)


def hand_kind(label: str, source: str) -> str:
    """The label, except that a resting second hand (source idle_hand) is its own kind."""
    return "idle" if source == IDLE else label


def confusion_by_kind(kinds: Sequence[str], pred: Sequence[str], row_order: Sequence[str],
                      classes: Sequence[str]) -> np.ndarray:
    """Counts: one row per kind of hand (`row_order`), one column per predicted class."""
    table = np.zeros((len(row_order), len(classes)), dtype=int)
    r_index = {k: i for i, k in enumerate(row_order)}
    c_index = {c: j for j, c in enumerate(classes)}
    for k, p in zip(kinds, pred):
        if k in r_index and p in c_index:
            table[r_index[k], c_index[p]] += 1
    return table


def top_confusions(labels: Sequence[str], pred: Sequence[str], n: int = 10) -> list[tuple]:
    """The most frequent (true, predicted) pairs with true != predicted, with their counts."""
    pairs = Counter((t, p) for t, p in zip(labels, pred) if t != p)
    return [(t, p, c) for (t, p), c in pairs.most_common(n)]


def binned_rate(values: np.ndarray, hits: np.ndarray, edges: Sequence[float]) -> list[dict]:
    """Share of hits per bin of `values`: bins [edges[i], edges[i+1]), the last one closed.

    NaN values are left out. Returns one dict per bin: lo, hi, n, rate (NaN if the bin is empty).
    """
    values = np.asarray(values, dtype=float)
    hits = np.asarray(hits, dtype=bool)
    ok = np.isfinite(values)
    values, hits = values[ok], hits[ok]
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = i == len(edges) - 2
        m = (values >= lo) & ((values <= hi) if last else (values < hi))
        out.append({"lo": lo, "hi": hi, "n": int(m.sum()),
                    "rate": float(hits[m].mean()) if m.any() else float("nan")})
    return out


def frame_speeds(xy: np.ndarray) -> np.ndarray:
    """Distance moved since the previous frame (pixels per frame); NaN where either is missing."""
    xy = np.asarray(xy, dtype=float)
    speed = np.full(len(xy), np.nan)
    if len(xy) > 1:
        speed[1:] = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return speed


def loss_events(detected: np.ndarray, xy: np.ndarray, img_w: int, img_h: int,
                mask: np.ndarray | None = None) -> list[dict]:
    """Frames where the hand is lost: found in frame i - 1, not found in frame i.

    For each: `frame` (i), `speed_before` (pixels moved from frame i - 2 to i - 1, NaN if
    unknown), `edge_px` (distance of the last position to the nearest image border) and
    `gap` (how many frames in a row the hand stays lost, up to the end of the clip). Only
    frames i inside `mask` (default: all) count.
    """
    detected = np.asarray(detected, dtype=bool)
    xy = np.asarray(xy, dtype=float)
    mask = np.ones(len(detected), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    speed = frame_speeds(xy)
    events = []
    for i in range(1, len(detected)):
        if not (mask[i] and detected[i - 1] and not detected[i]):
            continue
        x, y = xy[i - 1]
        gap = 0
        while i + gap < len(detected) and not detected[i + gap]:
            gap += 1
        events.append({"frame": i, "speed_before": float(speed[i - 1]),
                       "edge_px": float(min(x, img_w - x, y, img_h - y)), "gap": gap})
    return events


def label_shares(labels: Iterable[str]) -> dict[str, float]:
    """Share of each non-empty label (frames without a hand, label "", are left out)."""
    counts = Counter(lab for lab in labels if lab)
    total = sum(counts.values())
    return {lab: c / total for lab, c in counts.most_common()} if total else {}
