import csv

import numpy as np
import pytest

from src import replay as rp
from src.classify import load_dataset
from src.decision import Prediction, RuleSettings
from src.live_eval import FrameRow
from src.normalize import UPRIGHT_COLS


def _rows(labels, step=33, confidence=0.9):
    return [FrameRow(i, i * step + 20, lab, confidence if lab else 0.0, None, i * step)
            for i, lab in enumerate(labels)]


def _stream(*runs):
    return [lab for lab, n in runs for _ in range(n)]


def test_window_one_changes_nothing_and_bad_windows_raise():
    p = [Prediction("palm", 0.9), Prediction(None, 0.0)]
    assert rp.smooth_predictions(p, 1) == p
    for bad in (0, 2.5, True):
        with pytest.raises(ValueError):
            rp.smooth_predictions(p, bad)


def test_smoothing_averages_the_past_and_bridges_a_gap():
    p = [Prediction("palm", 0.9)] * 3 + [Prediction(None, 0.0)] + [Prediction("palm", 0.9)] * 3
    s = rp.smooth_predictions(p, 3)
    assert s[0].confidence == pytest.approx(0.3) and s[2].confidence == pytest.approx(0.9)
    assert s[3] == Prediction("palm", pytest.approx(0.6))
    rule = RuleSettings(min_frames=5, threshold=0.5)
    assert rp.fires(p, rule) == []
    assert rp.fires(p, rule, window=3) == [(5, "play_pause")]


def test_smoothing_keeps_the_majority_label():
    p = [Prediction("palm", 0.8)] * 2 + [Prediction("peace", 0.9)]
    assert rp.smooth_predictions(p, 3)[-1].label == "palm"


def test_attempts_and_delays_match_the_live_measure():
    rows = _rows(_stream((None, 30), ("palm", 20), (None, 30), ("palm", 20), (None, 30)))
    attempts = rp.find_attempts(rows, "palm", 2)
    assert [a.onset_ms for a in attempts] == [30 * 33, 80 * 33]
    preds = rp.rows_to_predictions(rows)
    fired = [(rows[i].time_ms, c) for i, c in rp.fires(preds, RuleSettings())]
    s = rp.score_attempts(fired, attempts, "play_pause")
    assert s["hits"] == 2 and s["wrong"] == s["double"] == 0
    assert s["delays"] == [5 * 33 + 20] * 2


def test_extra_fires_are_doubles_and_misses_are_not_hits():
    attempts = [rp.Attempt(1000, 500, 4500), rp.Attempt(5000, 4500, np.inf)]
    fired = [(1200, "next"), (2000, "next"), (2500, "previous")]
    s = rp.score_attempts(fired, attempts, "next")
    assert (s["hits"], s["double"], s["wrong"], s["delays"]) == (1, 1, 1, [200])


def test_surplus_events_are_merged_into_the_closest_attempt():
    rows = _rows(_stream((None, 60), ("palm", 20), (None, 5), ("palm", 20), (None, 80), ("palm", 20)))
    assert len(rp.find_attempts(rows, "palm", 3)) == 3
    assert [a.onset_ms for a in rp.find_attempts(rows, "palm", 2)] == [60 * 33, 185 * 33]


def test_poisson_interval_and_frame_conversion():
    low, high = rp.poisson_interval(11, 30.5)
    assert (round(low, 2), round(high, 2)) == (0.18, 0.65)
    assert rp.poisson_interval(0, 10)[0] == 0
    assert [rp.frames_for(200, f) for f in (30, 15, 10, 7.5, 5)] == [6, 3, 2, 2, 1]


def _clip(labels_present, person="a", seconds=60.0):
    d = np.array(labels_present, dtype=bool)
    seg = np.ones(len(d), dtype=bool)
    seg[:2] = False
    return rp.Clip(person, "train", seconds, seg, d, np.array(["Right"] * len(d)),
                   np.zeros((len(d), 21, 3)), np.arange(len(d)) * 33.0)


def test_segment_stream_drops_the_padding_and_a_hold_that_began_in_it():
    clip = _clip([1] * 6)
    palm, peace = Prediction("palm", 0.9), Prediction("peace", 0.9)
    none = Prediction(None, 0.0)
    assert rp.segment_stream(clip, [palm] * 4 + [peace] * 2) == [none, none, peace, peace]
    assert rp.segment_stream(clip, [peace] * 2 + [palm] * 4) == [palm] * 4
    assert rp.segment_stream(clip, [none] * 2 + [palm] * 4) == [palm] * 4


def test_false_commands_count_holds_and_subsample():
    stream = [Prediction("palm", 0.9)] * 20
    assert rp.false_commands([stream, []], RuleSettings()) == [1, 0]
    assert rp.false_commands([stream], RuleSettings(), step=4) == [0]
    assert rp.false_commands([stream], RuleSettings(min_frames=3), step=4) == [1]
    assert rp.false_commands([stream], RuleSettings(min_frames=5), step=4, phase=1) == [1]


def test_rates_are_pooled_by_person():
    clips = [_clip([1] * 5, "a"), _clip([1] * 5, "b"), _clip([1] * 5, "a")]
    n, minutes = rp.rate_per_person(clips, [1, 0, 2])
    assert n.tolist() == [3, 0] and minutes.tolist() == [2, 1]
    low, high = rp.bootstrap_rate(n, minutes)
    assert low == 0 and high == pytest.approx(1.5)
    assert rp.bootstrap_rate(n, minutes, other=n) == (0, 0)


def test_features_match_the_training_tables(tmp_path):
    from src.features import features_csv
    from src.normalize import normalize_csv

    rng = np.random.default_rng(0)
    lm = rng.normal(0, 40, (6, 21, 3)) + 300
    hands = ["Left", "Right"] * 3
    raw = tmp_path / "raw.csv"
    cols = ["image_id", "hand_idx", "label", "source", "user_id", "split", "path", "handedness",
            "hand_score", "hagrid_diff", "detected"] + [f"{a}{i}" for i in range(21) for a in "xyz"]
    with open(raw, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for k in range(6):
            w.writerow([k, 0, "palm", "class", f"u{k}", "train", "", hands[k], 1, "", 1]
                       + lm[k].reshape(-1).tolist())
    normalize_csv(raw, tmp_path / "norm.csv")
    features_csv(tmp_path / "norm.csv", tmp_path / "dist.csv")
    data = load_dataset(tmp_path / "norm.csv", tmp_path / "dist.csv")
    assert len(UPRIGHT_COLS) == 63
    for name, table in data["X"].items():
        assert np.allclose(rp.feature_matrix(lm, hands, name), table, atol=2e-4), name
    with pytest.raises(ValueError):
        rp.feature_matrix(lm, hands, "other")


def test_classify_clips_leaves_frames_without_a_hand_empty():
    class Model:
        classes_ = np.array(["no_gesture", "palm"])

        def predict_proba(self, X):
            return np.tile([0.2, 0.8], (len(X), 1))

    rng = np.random.default_rng(1)
    clip = _clip([1, 0, 1])
    clip = rp.dataclasses.replace(clip, landmarks=rng.normal(0, 30, (3, 21, 3)))
    assert rp.classify_clips([clip], Model()) == [
        [Prediction("palm", 0.8), Prediction(None, 0.0), Prediction("palm", 0.8)]]
