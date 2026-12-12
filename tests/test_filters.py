"""Tests for the task 13 filters (src/filters.py)."""
import numpy as np
import pytest

from src.filters import (LowPass, MovingAverage, alpha_from_cutoff, filter_sequence, make_filter,
                         matched_alpha)


def ramp(n, slope=1.0):
    return slope * np.arange(n, dtype=np.float64)


@pytest.mark.parametrize("flt", [MovingAverage(5), LowPass(0.3)])
def test_constant_signal_passes_unchanged(flt):
    seq = np.full((20, 21, 3), 7.5)
    assert np.allclose(filter_sequence(seq, flt), 7.5)


@pytest.mark.parametrize("flt", [MovingAverage(1), LowPass(1.0)])
def test_identity_settings_pass_signal_through(flt):
    seq = np.random.default_rng(0).normal(size=(30, 21, 3))
    assert np.allclose(filter_sequence(seq, flt), seq)


def test_moving_average_is_mean_of_last_frames():
    out = filter_sequence(np.array([0.0, 3, 6, 9, 12]), MovingAverage(3))
    assert np.allclose(out, [0, 1.5, 3, 6, 9])  # warm-up: mean of the frames seen so far


def test_low_pass_recursion():
    out = filter_sequence(np.array([0.0, 10, 10]), LowPass(0.5))
    assert np.allclose(out, [0, 5, 7.5])


@pytest.mark.parametrize("window", [3, 5, 9])
def test_moving_average_lags_a_ramp_by_half_the_window(window):
    x = ramp(50, slope=2.0)
    y = filter_sequence(x, MovingAverage(window))
    lag_frames = (x - y)[window:] / 2.0
    assert np.allclose(lag_frames, (window - 1) / 2)


@pytest.mark.parametrize("alpha", [0.2, 1 / 3, 0.6])
def test_low_pass_lags_a_ramp_by_one_minus_alpha_over_alpha(alpha):
    x = ramp(300)
    y = filter_sequence(x, LowPass(alpha))
    assert np.isclose(x[-1] - y[-1], (1 - alpha) / alpha, atol=1e-6)


def test_matched_alpha_gives_same_ramp_lag_and_noise_reduction():
    window, alpha = 5, matched_alpha(5)
    assert np.isclose((1 - alpha) / alpha, (window - 1) / 2)       # same lag on a ramp
    assert np.isclose(alpha / (2 - alpha), 1 / window)              # same white-noise variance
    noise = np.random.default_rng(1).normal(size=200_000)
    var_ma = filter_sequence(noise, MovingAverage(window))[100:].var()
    var_lp = filter_sequence(noise, LowPass(alpha))[100:].var()
    assert var_ma == pytest.approx(1 / window, rel=0.03)
    assert var_lp == pytest.approx(1 / window, rel=0.03)


def test_filters_are_causal():
    x = np.zeros(40)
    x[20:] = 1.0  # a step at frame 20
    for flt in (MovingAverage(5), LowPass(0.3)):
        y = filter_sequence(x, flt)
        assert np.all(y[:20] == 0)  # nothing changes before the step arrives
        assert 0 < y[20] < 1


def test_missing_frames_stay_nan_and_reset_the_filter():
    x = np.array([0.0, 0, 0, np.nan, 10, 10])
    for flt in (MovingAverage(3), LowPass(0.2)):
        y = filter_sequence(x, flt)
        assert np.isnan(y[3])
        assert y[4] == 10  # starts fresh after the gap, no mixing with the zeros before it


def test_frame_with_any_nan_counts_as_missing():
    seq = np.ones((4, 21, 3))
    seq[1, 5, 2] = np.nan
    y = filter_sequence(seq, MovingAverage(2))
    assert np.isnan(y[1]).all() and np.allclose(y[[0, 2, 3]], 1)


def test_filters_keep_the_shape_and_do_not_change_the_input():
    seq = np.random.default_rng(2).normal(size=(12, 21, 3))
    before = seq.copy()
    out = filter_sequence(seq, LowPass(0.5))
    assert out.shape == seq.shape and np.array_equal(seq, before)


def test_streaming_matches_filter_sequence():
    seq = np.random.default_rng(3).normal(size=(25, 21, 3))
    flt = MovingAverage(4)
    live = np.array([flt(frame) for frame in seq])  # one frame at a time, as in the demo
    assert np.allclose(live, filter_sequence(seq, MovingAverage(4)))


def test_alpha_from_cutoff():
    # tau = 1 / (2 pi fc); alpha = 1 / (1 + tau * fps)
    assert alpha_from_cutoff(30 / (2 * np.pi), 30) == pytest.approx(0.5)
    assert alpha_from_cutoff(1.0, 30) < alpha_from_cutoff(5.0, 30) < 1


def test_make_filter_by_name():
    assert isinstance(make_filter("ma", window=3), MovingAverage)
    assert make_filter("lp", alpha=0.25).alpha == 0.25
    with pytest.raises(ValueError, match="unknown filter"):
        make_filter("kalman")


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "5"])
def test_bad_window_is_rejected(bad):
    with pytest.raises(ValueError):
        MovingAverage(bad)


@pytest.mark.parametrize("bad", [0, -0.1, 1.5, True])
def test_bad_alpha_is_rejected(bad):
    with pytest.raises(ValueError):
        LowPass(bad)


def test_t_ms_length_must_match():
    with pytest.raises(ValueError, match="t_ms"):
        filter_sequence(np.zeros(5), LowPass(0.5), t_ms=[0, 33])
