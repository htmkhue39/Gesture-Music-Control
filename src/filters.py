"""Causal smoothing filters for landmark time signals (task 13; the 1-euro filter joins in task 14).

Each landmark coordinate seen over the frames of a clip is a noisy time signal x[n]. These
filters smooth it frame by frame and use only the current and earlier frames (causal), so the
same code can run in the live demo, where the future is not known yet.

Every filter is a small object: `f(x, t_ms)` takes one frame (any array shape, e.g. (21, 3))
and returns the filtered frame; `f.reset()` forgets the past. `t_ms` is the frame time in
milliseconds; the filters here ignore it (they assume a steady frame rate), the 1-euro filter
of task 14 will use it. `filter_sequence` runs a filter over a whole (T, ...) sequence.

  MovingAverage(N): y[n] = (x[n] + x[n-1] + ... + x[n-N+1]) / N
  LowPass(a):       y[n] = y[n-1] + a * (x[n] - y[n-1]),  y[0] = x[0],  0 < a <= 1

For a steady movement (a ramp) the output lags by (N - 1) / 2 frames (moving average) and by
(1 - a) / a frames (low-pass). For white noise the variance shrinks by a factor 1 / N (moving
average) and a / (2 - a) (low-pass). With a = 2 / (N + 1) (`matched_alpha`) both numbers are
the same for the two filters, which makes them a fair pair to compare (task 14).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np


class MovingAverage:
    """Mean of the last `window` frames.

    The first window - 1 outputs average the frames seen so far (no zero padding).
    window = 1 passes the signal through unchanged.
    """

    def __init__(self, window: int = 5):
        if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1:
            raise ValueError(f"window must be a whole number >= 1, got {window!r}")
        self.window = int(window)
        self.reset()

    def reset(self) -> None:
        self._frames: deque[np.ndarray] = deque(maxlen=self.window)

    def __call__(self, x, t_ms: float | None = None) -> np.ndarray:
        self._frames.append(np.array(x, dtype=np.float64))
        return np.mean(self._frames, axis=0)

    def __repr__(self) -> str:
        return f"MovingAverage(window={self.window})"


class LowPass:
    """First-order low-pass filter (exponential smoothing), the discrete RC filter.

    alpha is the weight of the new frame: 1 passes the signal through, smaller is smoother
    and slower. Use `alpha_from_cutoff` to set it from a cutoff frequency.
    """

    def __init__(self, alpha: float = 1 / 3):
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) \
                or not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
        self.alpha = float(alpha)
        self.reset()

    def reset(self) -> None:
        self._y: np.ndarray | None = None

    def __call__(self, x, t_ms: float | None = None) -> np.ndarray:
        x = np.array(x, dtype=np.float64)
        if self._y is None:
            self._y = x
        else:
            self._y = self._y + self.alpha * (x - self._y)
        return self._y.copy()

    def __repr__(self) -> str:
        return f"LowPass(alpha={self.alpha:.4g})"


def alpha_from_cutoff(cutoff_hz: float, fps: float) -> float:
    """LowPass alpha for a cutoff frequency: a = 1 / (1 + tau / Te), tau = 1 / (2 pi fc), Te = 1 / fps.

    This is the smoothing factor of an RC low-pass sampled at `fps` (the same formula the
    1-euro filter uses).
    """
    if cutoff_hz <= 0 or fps <= 0:
        raise ValueError("cutoff_hz and fps must be > 0")
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau * fps)


def matched_alpha(window: int) -> float:
    """LowPass alpha with the same ramp delay and white-noise reduction as MovingAverage(window)."""
    if window < 1:
        raise ValueError("window must be >= 1")
    return 2.0 / (window + 1)


FILTERS = {"ma": MovingAverage, "lp": LowPass}


def make_filter(name: str, **params):
    """Build a filter by short name: make_filter("ma", window=5), make_filter("lp", alpha=0.3)."""
    if name not in FILTERS:
        raise ValueError(f"unknown filter {name!r}, choose from {sorted(FILTERS)}")
    return FILTERS[name](**params)


def filter_sequence(seq, flt, t_ms=None) -> np.ndarray:
    """Run `flt` over a (T, ...) sequence and return the filtered (T, ...) float64 array.

    A frame with any NaN (the hand was not found) stays NaN and resets the filter, so the
    frame after the gap starts fresh instead of averaging positions from before the gap.
    The filter is reset before and after the run.
    """
    seq = np.asarray(seq, dtype=np.float64)
    if seq.ndim == 0:
        raise ValueError("expected a sequence with a time axis first")
    if t_ms is not None and len(t_ms) != len(seq):
        raise ValueError(f"t_ms has {len(t_ms)} values for {len(seq)} frames")
    out = np.full_like(seq, np.nan)
    flt.reset()
    for i, frame in enumerate(seq):
        if np.isnan(frame).any():
            flt.reset()
            continue
        out[i] = flt(frame, None if t_ms is None else float(t_ms[i]))
    flt.reset()
    return out
