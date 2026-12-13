"""Jitter and delay of a smoothing filter, measured on real landmark sequences (task 14).

The IPN clips have no ground truth: we only see MediaPipe's noisy landmarks. The real movement
is estimated with zero-phase references: Savitzky-Golay fits centred on each frame, which look
as far forward as backward and so are not late. They can only be computed after the fact, so
they are a yardstick, never a filter for the live demo.

  fast reference   SG window 9, order 3   follows a throw; used for the speed and the delay
  mid reference    SG window 15, order 2  follows a slow movement; jitter during slow moves
  drift reference  SG window 31, order 2  follows only the drift of a resting hand; jitter when still

A reference value exists only where the whole window lies inside one run of frames with a
hand (no extrapolation at the ends of a run).

Frames are put in groups by the speed of the fast reference (px per frame, per landmark):

- still: slower than `still_speed` for `still_before` frames before and `still_after` frames
  after. The long wait before means a slow filter has finished catching up with the last
  movement, so what is left is shaking, not lag. The frames after cover half the drift
  reference's window, so that reference is not bent by a movement that comes next.
- slow: between `slow_min_speed` and `slow_max_speed`, with the hand found for the
  `max_shift` frames before (the filter has warmed up after a gap).
- moving: faster than `moving_speed`.

  Jitter (px per frame): on still frames, the RMS length of
      (y[n] - y[n-1]) - (s[n] - s[n-1])
  where y is the filtered point and s the drift reference: how far the point jumps from one
  frame to the next beyond the drift of the hand. A filter that lags but does not shake
  scores 0, so jitter and delay stay separate. It is also the noise a speed-based swipe
  detector (task 18) sees.

  Slow-move jitter (px per frame): the same on slow frames, against the mid reference. The mid
  reference does not follow every detail of a real movement, and a lagging filter adds
  acceleration x delay, so this number also holds some real movement: use it to compare filters
  with each other, not as the size of the noise. It shows what the 1-euro filter gives up: it
  smooths less as the hand speeds up.

  Delay (frames): on moving frames, the time shift d that best lines up the filtered point with
  the fast reference r: the d that minimises the sum of |y[n] - r(n - d)|^2, with r(n - d)
  interpolated linearly between frames, d from `min_shift` to `max_shift`.

All are pooled over all clips and points given (`JitterDelay.add`, `JitterDelay.merge`), so a
clip with many usable frames counts more. The same frames are used for every filter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

FAST = (9, 3)     # window, polynomial order
MID = (15, 2)
DRIFT = (31, 2)


@dataclass(frozen=True)
class MeterSettings:
    still_speed: float = 1.0          # px per frame
    still_before: int = 30            # frames (1 s at 30 fps)
    still_after: int = DRIFT[0] // 2  # 15: the drift reference's half window
    slow_min_speed: float = 1.5       # px per frame
    slow_max_speed: float = 6.0
    moving_speed: float = 8.0         # px per frame
    min_shift: int = -3               # frames
    max_shift: int = 15

    def __post_init__(self):
        if not self.min_shift <= 0 < self.max_shift:
            raise ValueError("need min_shift <= 0 < max_shift")
        if self.still_before < 1 or self.still_after < 0:
            raise ValueError("need still_before >= 1 and still_after >= 0")
        if not (0 < self.still_speed <= self.slow_min_speed < self.slow_max_speed
                <= self.moving_speed):
            raise ValueError("need 0 < still_speed <= slow_min_speed < slow_max_speed <= moving_speed")


def detected_runs(valid) -> list[tuple[int, int]]:
    """(start, stop) of each run of True values, stop exclusive."""
    v = np.concatenate([[False], np.asarray(valid, dtype=bool), [False]])
    edges = np.flatnonzero(np.diff(v.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def zero_phase(seq, window: int, order: int) -> np.ndarray:
    """Savitzky-Golay smoothing of a (T, ...) sequence, run by run of frames without NaN.

    Frames less than window // 2 from either end of a run are NaN: every value comes from a
    fit centred on its own frame, so the result has no delay.
    """
    seq = np.asarray(seq, dtype=np.float64)
    out = np.full_like(seq, np.nan)
    flat = seq.reshape(len(seq), -1)
    half = window // 2
    for a, b in detected_runs(~np.isnan(flat).any(axis=1)):
        if b - a >= window:
            sm = savgol_filter(seq[a:b], window, order, axis=0)
            out[a + half:b - half] = sm[half:b - a - half]
    return out


def point_speed(ref) -> np.ndarray:
    """Speed in units per frame of (T, P, 2) points: central difference, NaN where unknown."""
    ref = np.asarray(ref, dtype=np.float64)
    v = np.full(ref.shape[:-1], np.nan)
    v[1:-1] = np.linalg.norm((ref[2:] - ref[:-2]) / 2, axis=-1)
    return v


def _step(ref: np.ndarray) -> np.ndarray:
    """ref[n] - ref[n-1] (NaN at n = 0)."""
    out = np.full_like(ref, np.nan)
    out[1:] = ref[1:] - ref[:-1]
    return out


def _all_in_window(mask: np.ndarray, before: int, after: int) -> np.ndarray:
    """out[n] = mask[n - before], ..., mask[n + after] are all True (False near the ends)."""
    t = len(mask)
    c = np.concatenate([np.zeros((1,) + mask.shape[1:], dtype=np.int64),
                        np.cumsum(mask, axis=0, dtype=np.int64)])
    out = np.zeros(mask.shape, dtype=bool)
    lo, hi = before, t - after          # frames n with a full window
    if hi > lo:
        n = np.arange(lo, hi)
        out[lo:hi] = (c[n + after + 1] - c[n - before]) == before + after + 1
    return out


@dataclass
class ClipReference:
    """What the measurement needs from one clip, independent of the filter."""
    fast: np.ndarray        # (T, P, 2) fast reference
    drift_step: np.ndarray  # (T, P, 2) step of the drift reference (NaN at n = 0)
    mid_step: np.ndarray    # (T, P, 2) step of the mid reference
    still: np.ndarray       # (T, P) bool
    slow: np.ndarray        # (T, P) bool
    moving: np.ndarray      # (T, P) bool
    settings: MeterSettings


def prepare(xy, settings: MeterSettings = MeterSettings()) -> ClipReference:
    """References and still / slow / moving frames for raw (T, P, 2) points (NaN where no hand)."""
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 3 or xy.shape[-1] != 2:
        raise ValueError(f"expected (T, P, 2) points, got shape {xy.shape}")
    s = settings
    fast = zero_phase(xy, *FAST)
    drift_step = _step(zero_phase(xy, *DRIFT))
    mid_step = _step(zero_phase(xy, *MID))

    with np.errstate(invalid="ignore"):
        speed = point_speed(fast)
        below_still = speed < s.still_speed
        in_slow_band = (speed >= s.slow_min_speed) & (speed <= s.slow_max_speed)
        above_moving = speed > s.moving_speed
    found = ~np.isnan(fast).any(axis=-1)

    still = _all_in_window(below_still, s.still_before, s.still_after)
    still &= ~np.isnan(drift_step).any(axis=-1)
    slow = in_slow_band & _all_in_window(found, s.max_shift, 0) & ~np.isnan(mid_step).any(axis=-1)
    # the shifted reference r(n - d) must exist for every d tried: frames n - max_shift .. n - min_shift
    moving = above_moving & _all_in_window(found, s.max_shift, -s.min_shift)
    return ClipReference(fast, drift_step, mid_step, still, slow, moving, settings)


class JitterDelay:
    """Accumulates jitter, slow-move jitter and delay over clips (see the module docstring)."""

    def __init__(self, settings: MeterSettings = MeterSettings()):
        self.settings = settings
        self.shifts = np.arange(settings.min_shift, settings.max_shift)  # d in [k, k + 1]
        self._saa = np.zeros(len(self.shifts))
        self._sab = np.zeros(len(self.shifts))
        self._sbb = np.zeros(len(self.shifts))
        self._jitter_sq = 0.0
        self._slow_sq = 0.0
        self.still_samples = 0
        self.slow_samples = 0
        self.moving_samples = 0

    @staticmethod
    def _step_error(y: np.ndarray, ref_step: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
        """Sum of |(y[n] - y[n-1]) - ref_step[n]|^2 over the frames in mask, and their count."""
        e = ((y[1:] - y[:-1]) - ref_step[1:])[mask[1:]]
        if np.isnan(e).any():
            raise ValueError("the filtered sequence has NaN on frames where the hand was found")
        return float(np.sum(e * e)), int(mask[1:].sum())

    def add(self, y, ref: ClipReference, points=None) -> "JitterDelay":
        """Add one clip: y is the filtered (T, P, 2) sequence for the raw points `ref` was made
        from. `points` picks landmark indices (default: all)."""
        if ref.settings != self.settings:
            raise ValueError("the clip reference was prepared with other settings")
        y = np.asarray(y, dtype=np.float64)
        if y.shape != ref.fast.shape:
            raise ValueError(f"filtered shape {y.shape} does not match the reference {ref.fast.shape}")
        sel = slice(None) if points is None else points
        y, fast = y[:, sel], ref.fast[:, sel]

        sq, n = self._step_error(y, ref.drift_step[:, sel], ref.still[:, sel])
        self._jitter_sq += sq
        self.still_samples += n
        sq, n = self._step_error(y, ref.mid_step[:, sel], ref.slow[:, sel])
        self._slow_sq += sq
        self.slow_samples += n

        # delay: error of y[n] against r(n - k - f) = r[n-k] - f (r[n-k] - r[n-k-1])
        nn, pp = np.nonzero(ref.moving[:, sel])
        if len(nn):
            yn = y[nn, pp]
            if np.isnan(yn).any():
                raise ValueError("the filtered sequence has NaN on frames where the hand was found")
            for i, k in enumerate(self.shifts):
                r0 = fast[nn - k, pp]
                a = yn - r0
                b = r0 - fast[nn - k - 1, pp]
                self._saa[i] += float(np.sum(a * a))
                self._sab[i] += float(np.sum(a * b))
                self._sbb[i] += float(np.sum(b * b))
            self.moving_samples += len(nn)
        return self

    def merge(self, other: "JitterDelay") -> "JitterDelay":
        if other.settings != self.settings:
            raise ValueError("cannot merge meters with different settings")
        self._saa += other._saa
        self._sab += other._sab
        self._sbb += other._sbb
        self._jitter_sq += other._jitter_sq
        self._slow_sq += other._slow_sq
        self.still_samples += other.still_samples
        self.slow_samples += other.slow_samples
        self.moving_samples += other.moving_samples
        return self

    @property
    def jitter(self) -> float:
        """RMS jump per frame on still frames, in the unit of the points (px)."""
        if self.still_samples == 0:
            return float("nan")
        return float(np.sqrt(self._jitter_sq / self.still_samples))

    @property
    def slow_jitter(self) -> float:
        """RMS jump per frame beyond the mid reference on slow frames (px); compare filters only."""
        if self.slow_samples == 0:
            return float("nan")
        return float(np.sqrt(self._slow_sq / self.slow_samples))

    @property
    def delay(self) -> float:
        """Delay in frames on moving frames (NaN without moving frames).

        Between whole shifts k and k + 1 the error is a quadratic in the fraction f:
        sum |a + f b|^2 = Saa + 2 f Sab + f^2 Sbb, smallest at f = -Sab / Sbb (kept in [0, 1]).
        """
        if self.moving_samples == 0:
            return float("nan")
        sbb = np.where(self._sbb > 0, self._sbb, 1.0)
        f = np.clip(-self._sab / sbb, 0.0, 1.0)
        err = self._saa + 2 * f * self._sab + f * f * self._sbb
        i = int(np.argmin(err))
        return float(self.shifts[i] + f[i])

    @property
    def delay_at_limit(self) -> bool:
        """True when the best shift is at the edge of the range tried (the delay may be larger)."""
        d = self.delay
        return bool(np.isfinite(d) and (d <= self.settings.min_shift + 1e-9
                                        or d >= self.settings.max_shift - 1e-9))
