"""Tests for the jitter and delay measurement of task 14 (src/filter_metrics.py).

Synthetic clips where the answer is known: a ramp at a steady speed (the delay of the moving
average and the low-pass is known exactly) and a still point with white noise (the jitter).
"""
import numpy as np
import pytest

from src.filter_metrics import (JitterDelay, MeterSettings, detected_runs, point_speed, prepare,
                                zero_phase)
from src.filters import LowPass, MovingAverage, filter_sequence


def ramp_clip(n=120, speed=10.0, points=1):
    """(T, P, 2) points moving right at `speed` px per frame."""
    x = speed * np.arange(n, dtype=np.float64)
    xy = np.zeros((n, points, 2))
    xy[..., 0] = x[:, None]
    xy[..., 1] = 200.0
    return xy


def still_clip(n=600, sigma=0.3, points=1, seed=0):
    rng = np.random.default_rng(seed)
    return 300.0 + rng.normal(scale=sigma, size=(n, points, 2))


def meter_for(xy, y, settings=MeterSettings(), points=None):
    return JitterDelay(settings).add(y, prepare(xy, settings), points)


def test_detected_runs():
    assert detected_runs([True, True, False, True, False, False, True]) == [(0, 2), (3, 4), (6, 7)]
    assert detected_runs([False, False]) == []


def test_zero_phase_keeps_a_ramp_and_has_no_delay():
    x = np.arange(50, dtype=np.float64)
    ref = zero_phase(x, 9, 3)
    assert np.isnan(ref[:4]).all() and np.isnan(ref[-4:]).all()   # no full window at the ends
    assert np.allclose(ref[4:-4], x[4:-4])


def test_zero_phase_works_run_by_run():
    x = np.arange(40, dtype=np.float64)
    x[20] = np.nan
    ref = zero_phase(x, 9, 3)
    assert np.allclose(ref[4:16], x[4:16]) and np.allclose(ref[25:35], x[25:35])
    assert np.isnan(ref[16:25]).all()                  # near the gap
    assert np.isnan(zero_phase(np.arange(8.0), 9, 3)).all()   # run shorter than the window


def test_point_speed():
    v = point_speed(ramp_clip(20, speed=3.0))
    assert np.isnan(v[0]).all() and np.isnan(v[-1]).all()
    assert np.allclose(v[1:-1], 3.0)


def test_still_and_moving_frames():
    xy = np.concatenate([np.full((60, 1, 2), 100.0), ramp_clip(60, speed=10.0) + 100.0,
                         np.full((60, 1, 2), 700.0)])
    xy[60:120, :, 1] = 100.0
    ref = prepare(xy)
    still = np.flatnonzero(ref.still[:, 0])
    moving = np.flatnonzero(ref.moving[:, 0])
    assert still.min() >= 30                     # 30 still frames needed before
    assert still.max() < 180 - 15                # the slow reference needs 15 frames after
    assert not np.any((still > 50) & (still < 130))   # not close to the movement
    assert moving.min() > 60 and moving.max() <= 124    # the 9-frame reference blurs the corners by 4
    assert ref.moving[70:110, 0].all()
    assert len(moving) > 30


def test_slow_frames():
    xy = ramp_clip(120, speed=3.0)
    ref = prepare(xy)
    slow = np.flatnonzero(ref.slow[:, 0])
    assert slow.min() >= 15                       # the filter has warmed up for 15 frames
    assert ref.slow[20:110, 0].all()
    assert not ref.still.any() and not ref.moving.any()


def test_settings_are_checked():
    with pytest.raises(ValueError):
        MeterSettings(min_shift=1)
    with pytest.raises(ValueError):
        MeterSettings(still_speed=9, moving_speed=8)
    with pytest.raises(ValueError):
        MeterSettings(slow_min_speed=6.0, slow_max_speed=5.0)
    with pytest.raises(ValueError):
        MeterSettings(slow_max_speed=9.0)          # above moving_speed
    with pytest.raises(ValueError):
        prepare(np.zeros((10, 2)))


def test_pure_shift_is_found_between_frames():
    xy = ramp_clip()
    y = xy.copy()
    y[..., 0] -= 3.4 * 10.0                       # 3.4 frames late
    m = meter_for(xy, y)
    assert m.delay == pytest.approx(3.4, abs=1e-6)
    assert not m.delay_at_limit


def test_a_filter_ahead_of_the_movement_gets_a_negative_delay():
    xy = ramp_clip()
    y = xy.copy()
    y[..., 0] += 2 * 10.0
    assert meter_for(xy, y).delay == pytest.approx(-2.0, abs=1e-6)


def test_delay_beyond_the_range_is_flagged():
    xy = ramp_clip()
    y = xy.copy()
    y[..., 0] -= 20 * 10.0
    m = meter_for(xy, y)
    assert m.delay == pytest.approx(MeterSettings().max_shift)
    assert m.delay_at_limit


@pytest.mark.parametrize("window", [1, 3, 5, 9])
def test_moving_average_delay_is_half_the_window(window):
    xy = ramp_clip()
    m = meter_for(xy, filter_sequence(xy, MovingAverage(window)))
    assert m.delay == pytest.approx((window - 1) / 2, abs=1e-6)


@pytest.mark.parametrize("alpha", [0.25, 1 / 3, 0.5])
def test_low_pass_delay_is_one_minus_alpha_over_alpha(alpha):
    xy = ramp_clip(200)
    m = meter_for(xy, filter_sequence(xy, LowPass(alpha)))
    assert m.delay == pytest.approx((1 - alpha) / alpha, abs=0.02)


def test_jitter_of_white_noise_and_its_moving_average():
    sigma = 0.3
    xy = still_clip(sigma=sigma)
    raw = meter_for(xy, xy)
    ma = meter_for(xy, filter_sequence(xy, MovingAverage(5)))
    # a raw step has variance 2 sigma^2 per coordinate: RMS length 2 sigma in 2-D
    assert raw.jitter == pytest.approx(2 * sigma, rel=0.1)
    # the step of a 5-frame mean is (x[n] - x[n-5]) / 5: 5 times smaller
    assert ma.jitter / raw.jitter == pytest.approx(1 / 5, abs=0.04)
    assert raw.still_samples > 400 and np.isnan(raw.delay)


def test_lag_without_shaking_is_not_jitter():
    """A slow drift, smoothed with a lagging filter: the point moves as much as the hand, no more."""
    xy = ramp_clip(300, speed=0.3)
    m = meter_for(xy, filter_sequence(xy, MovingAverage(9)))
    assert m.still_samples > 100
    assert m.jitter == pytest.approx(0, abs=1e-6)


def test_slow_jitter_of_noise_on_a_slow_movement():
    sigma = 0.3
    xy = ramp_clip(600, speed=3.0) + np.random.default_rng(2).normal(scale=sigma, size=(600, 1, 2))
    raw = meter_for(xy, xy)
    ma = meter_for(xy, filter_sequence(xy, MovingAverage(5)))
    assert raw.slow_samples > 500 and raw.still_samples == 0 and np.isnan(raw.jitter)
    assert raw.slow_jitter == pytest.approx(2 * sigma, rel=0.15)
    assert ma.slow_jitter / raw.slow_jitter == pytest.approx(1 / 5, abs=0.05)


def test_lag_on_a_steady_slow_movement_is_not_slow_jitter():
    xy = ramp_clip(200, speed=3.0)
    m = meter_for(xy, filter_sequence(xy, MovingAverage(9)))
    assert m.slow_samples > 100
    assert m.slow_jitter == pytest.approx(0, abs=1e-6)


def test_points_can_be_chosen():
    xy = still_clip(points=2)
    xy[:, 0] = 300.0                              # point 0 does not move at all
    assert meter_for(xy, xy, points=[0]).jitter == pytest.approx(0, abs=1e-9)
    assert meter_for(xy, xy, points=[1]).jitter > 0.3


def test_merge_equals_one_meter_over_all_clips():
    a, b = still_clip(seed=1), ramp_clip()
    ya, yb = filter_sequence(a, LowPass(0.4)), filter_sequence(b, LowPass(0.4))
    one = JitterDelay().add(ya, prepare(a)).add(yb, prepare(b))
    merged = JitterDelay().add(ya, prepare(a)).merge(JitterDelay().add(yb, prepare(b)))
    assert merged.jitter == pytest.approx(one.jitter)
    assert merged.slow_jitter == pytest.approx(one.slow_jitter, nan_ok=True)
    assert merged.delay == pytest.approx(one.delay)
    assert (merged.still_samples, merged.slow_samples, merged.moving_samples) == \
        (one.still_samples, one.slow_samples, one.moving_samples)


def test_missing_frames_are_skipped():
    xy = ramp_clip(200)
    xy[100:104] = np.nan                          # the hand is lost for 4 frames
    m = meter_for(xy, filter_sequence(xy, MovingAverage(5)))
    assert m.delay == pytest.approx(2.0, abs=1e-6)


def test_wrong_inputs_are_rejected():
    xy = ramp_clip()
    ref = prepare(xy)
    with pytest.raises(ValueError, match="shape"):
        JitterDelay().add(xy[:, :, :1], ref)
    with pytest.raises(ValueError, match="settings"):
        JitterDelay(MeterSettings(max_shift=10)).add(xy, ref)
    y = xy.copy()
    y[60] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        JitterDelay().add(y, ref)


def test_empty_meter_gives_nan():
    m = JitterDelay()
    assert np.isnan(m.jitter) and np.isnan(m.slow_jitter) and np.isnan(m.delay)
    assert not m.delay_at_limit
