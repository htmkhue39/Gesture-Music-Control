"""Causal smoothing filters for landmark time signals (moving average and low-pass: task 13,
1-euro filter: task 14).

Each landmark coordinate seen over the frames of a clip is a noisy time signal x[n]. These
filters smooth it frame by frame and use only the current and earlier frames (causal), so the
same code can run in the live demo, where the future is not known yet.

Every filter is a small object: `f(x, t_ms)` takes one frame (any array shape, e.g. (21, 3))
and returns the filtered frame; `f.reset()` forgets the past. `t_ms` is the frame time in
milliseconds; the moving average and low-pass ignore it (they assume a steady frame rate),
the 1-euro filter uses it. `filter_sequence` runs a filter over a whole (T, ...) sequence.

  MovingAverage(N): y[n] = (x[n] + x[n-1] + ... + x[n-N+1]) / N
  LowPass(a):       y[n] = y[n-1] + a * (x[n] - y[n-1]),  y[0] = x[0],  0 < a <= 1
  OneEuro(fc_min, beta, fc_d): a low-pass whose cutoff grows with the speed,
                    fc = fc_min + beta * |speed|  (Casiez, Roussel & Vogel, CHI 2012)

For a steady movement (a ramp) the output lags by (N - 1) / 2 frames (moving average) and by
(1 - a) / a frames (low-pass). For white noise the variance shrinks by a factor 1 / N (moving
average) and a / (2 - a) (low-pass). With a = 2 / (N + 1) (`matched_alpha`) both numbers are
the same for the two filters, which makes them a fair pair to compare. The moving average and
the low-pass have one setting: smoother always means slower. The 1-euro filter smooths hard
when the hand is still and little when it moves; task 14 measures this (src/filter_metrics.py).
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


def _positive(name: str, value, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be a number {'>= 0' if allow_zero else '> 0'}, got {value!r}")
    return float(value)


class OneEuro:
    """The 1-euro filter (Casiez, Roussel & Vogel, CHI 2012): a speed-based adaptive low-pass.

    For every frame, with Te the time since the previous frame in seconds:

      alpha(fc) = 1 / (1 + tau / Te),  tau = 1 / (2 pi fc)
      dx  = (x - y_prev) / Te                          speed, from the previous output
      edx = edx_prev + alpha(d_cutoff) * (dx - edx_prev)   smoothed speed
      fc  = min_cutoff + beta * |edx|
      y   = y_prev + alpha(fc) * (x - y_prev)

    The first frame passes through unchanged with speed 0. Every value (e.g. each of the
    21 x 3 coordinates) gets its own speed and cutoff. This follows the authors' Python
    implementation (github.com/casiez/OneEuroFilter), including its defaults
    (min_cutoff 1 Hz, beta 0, d_cutoff 1 Hz) and its use of the previous output for the speed.

    - min_cutoff (Hz): the cutoff when the hand is still. Lower = less jitter, more lag.
    - beta (per unit of x): how fast the cutoff grows with the speed (units of x per second).
      Higher = less lag in fast moves. It depends on the unit of x: a beta for pixels at
      640 px wide is 640 times the beta for coordinates normalized to 0..1.
    - d_cutoff (Hz): smoothing of the speed estimate.
    - fps: used for the time step when no t_ms is given. With t_ms, Te comes from the
      timestamps; if a timestamp does not increase, the previous Te is kept (as in the reference
      implementation).

    With beta = 0 this is LowPass(alpha_from_cutoff(min_cutoff, fps)).
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0,
                 fps: float = 30.0):
        self.min_cutoff = _positive("min_cutoff", min_cutoff)
        self.beta = _positive("beta", beta, allow_zero=True)
        self.d_cutoff = _positive("d_cutoff", d_cutoff)
        self.fps = _positive("fps", fps)
        self.reset()

    def reset(self) -> None:
        self._y: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None
        self._te = 1.0 / self.fps

    @staticmethod
    def _alpha(cutoff, te: float):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x, t_ms: float | None = None) -> np.ndarray:
        x = np.array(x, dtype=np.float64)
        if t_ms is not None:
            t_ms = float(t_ms)
            if self._t is not None and t_ms > self._t:
                self._te = (t_ms - self._t) / 1000.0
            self._t = t_ms
        if self._y is None:
            self._y = x
            self._dx = np.zeros_like(x)
            return x.copy()
        te = self._te
        dx = (x - self._y) / te
        self._dx = self._dx + self._alpha(self.d_cutoff, te) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        self._y = self._y + self._alpha(cutoff, te) * (x - self._y)
        return self._y.copy()

    def __repr__(self) -> str:
        return (f"OneEuro(min_cutoff={self.min_cutoff:.4g}, beta={self.beta:.4g}, "
                f"d_cutoff={self.d_cutoff:.4g})")


# The task 14 choice for landmarks in pixels (640 x 480) at 30 fps: OneEuro(**ONE_EURO_PX).
# Against MovingAverage(5): less jitter when the hand is still, about the same during slow
# moves, 18 ms instead of 64 ms of delay on fast moves (docs/task14-jitter-delay.md).
# min_cutoff is the authors' default; for 0..1 coordinates multiply beta by the image width.
ONE_EURO_PX = {"min_cutoff": 1.0, "beta": 0.03, "d_cutoff": 1.0}

FILTERS = {"ma": MovingAverage, "lp": LowPass, "oe": OneEuro}


def make_filter(name: str, **params):
    """Build a filter by short name: make_filter("ma", window=5), make_filter("lp", alpha=0.3),
    make_filter("oe", min_cutoff=1.0, beta=0.01)."""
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
