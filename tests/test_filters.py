"""Tests for the filters in src/filters.py (moving average and low-pass: task 13, 1-euro: task 14)."""
import math

import numpy as np
import pytest

from src.filters import (ONE_EURO_PX, LowPass, MovingAverage, OneEuro, alpha_from_cutoff,
                         filter_sequence, make_filter, matched_alpha)


def ramp(n, slope=1.0):
    return slope * np.arange(n, dtype=np.float64)


@pytest.mark.parametrize("flt", [MovingAverage(5), LowPass(0.3), OneEuro(1.0, 0.05)])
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
    for flt in (MovingAverage(5), LowPass(0.3), OneEuro(1.0, 0.05)):
        y = filter_sequence(x, flt)
        assert np.all(y[:20] == 0)  # nothing changes before the step arrives
        assert 0 < y[20] < 1


def test_missing_frames_stay_nan_and_reset_the_filter():
    x = np.array([0.0, 0, 0, np.nan, 10, 10])
    for flt in (MovingAverage(3), LowPass(0.2), OneEuro(1.0, 0.05)):
        y = filter_sequence(x, flt, t_ms=np.arange(6) * 33.3)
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


# --- 1-euro filter (task 14) ---------------------------------------------------------------

def t30(n):
    return np.arange(n) * 1000 / 30


def test_one_euro_first_frame_passes_through():
    x = np.array([[3.0, 4.0], [5.0, 6.0]])
    assert np.array_equal(OneEuro(1.0, 0.1)(x, 0.0), x)


@pytest.mark.parametrize("cutoff", [0.5, 1.0, 3.0])
def test_one_euro_without_beta_is_the_low_pass(cutoff):
    seq = np.random.default_rng(4).normal(size=(60, 21, 3))
    lp = filter_sequence(seq, LowPass(alpha_from_cutoff(cutoff, 30)))
    assert np.allclose(filter_sequence(seq, OneEuro(cutoff, 0.0), t30(60)), lp)
    assert np.allclose(filter_sequence(seq, OneEuro(cutoff, 0.0, fps=30)), lp)  # no timestamps


def test_one_euro_follows_the_formula():
    """Two steps by hand: speed from the previous output, smoothed, then the adaptive cutoff."""
    fc_min, beta, fc_d, te = 1.0, 0.1, 1.0, 1 / 30

    def alpha(fc):
        return 1 / (1 + 1 / (2 * math.pi * fc) / te)

    y, dx = 0.0, 0.0
    expected = [y]
    for x in (10.0, 10.0):
        dx = dx + alpha(fc_d) * ((x - y) / te - dx)
        y = y + alpha(fc_min + beta * abs(dx)) * (x - y)
        expected.append(y)
    out = filter_sequence(np.array([0.0, 10.0, 10.0]), OneEuro(fc_min, beta, fc_d), t30(3))
    assert np.allclose(out, expected)


def test_one_euro_uses_the_time_between_frames():
    flt = OneEuro(2.0, 0.0)
    flt(np.array(0.0), 0.0)
    y = flt(np.array(1.0), 100.0)                  # 100 ms later, not 33 ms
    tau = 1 / (2 * math.pi * 2.0)
    assert y == pytest.approx(1 / (1 + tau / 0.1))
    assert y > OneEuro(2.0, 0.0)(np.array(0.0), 0.0) + alpha_from_cutoff(2.0, 30)


def test_one_euro_keeps_the_last_step_when_time_does_not_advance():
    seq = np.array([0.0, 5.0, 7.0, 8.0])
    steady = filter_sequence(seq, OneEuro(1.0, 0.05), np.array([0, 33.3, 66.6, 99.9]))
    repeated = filter_sequence(seq, OneEuro(1.0, 0.05), np.array([0, 33.3, 33.3, 66.6]))
    assert np.all(np.isfinite(repeated))
    assert np.allclose(steady, repeated)


def test_one_euro_beta_cuts_the_lag_of_fast_moves():
    x = ramp(200, slope=10.0)                       # 10 px per frame, like a throw
    lags = [x[-1] - filter_sequence(x, OneEuro(1.0, b), t30(200))[-1] for b in (0.0, 0.01, 0.1)]
    assert lags[0] > lags[1] > lags[2] > 0


def test_one_euro_still_hand_is_smoothed_like_the_low_pass():
    """When the hand does not move the cutoff stays near min_cutoff, so small beta adds little jitter."""
    noise = np.random.default_rng(5).normal(scale=0.5, size=20_000)
    var_lp = filter_sequence(noise, OneEuro(1.0, 0.0), t30(len(noise)))[100:].var()
    var_oe = filter_sequence(noise, OneEuro(1.0, 0.003), t30(len(noise)))[100:].var()
    assert var_lp < var_oe < 1.5 * var_lp


def test_one_euro_streaming_matches_filter_sequence():
    seq = np.random.default_rng(6).normal(size=(25, 21, 3))
    flt = OneEuro(1.5, 0.02)
    live = np.array([flt(frame, t) for frame, t in zip(seq, t30(25))])
    assert np.allclose(live, filter_sequence(seq, OneEuro(1.5, 0.02), t30(25)))


def test_one_euro_by_name_and_repr():
    flt = make_filter("oe", min_cutoff=0.7, beta=0.1)
    assert isinstance(flt, OneEuro) and flt.d_cutoff == 1.0
    assert repr(flt) == "OneEuro(min_cutoff=0.7, beta=0.1, d_cutoff=1)"


@pytest.mark.parametrize("kwargs", [dict(min_cutoff=0), dict(min_cutoff=-1), dict(min_cutoff=float("nan")),
                                    dict(min_cutoff=True), dict(min_cutoff="1"), dict(beta=-0.1),
                                    dict(d_cutoff=0), dict(fps=0)])
def test_bad_one_euro_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        OneEuro(**kwargs)


def test_chosen_one_euro_setting():
    flt = OneEuro(**ONE_EURO_PX)
    assert (flt.min_cutoff, flt.beta, flt.d_cutoff) == (1.0, 0.03, 1.0)
