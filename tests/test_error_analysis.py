import math

import numpy as np

from src.error_analysis import (binned_rate, confusion_by_kind, frame_speeds, hand_kind,
                                label_shares, landmarks_in_crop, loss_events, top_confusions)


def _hand_at(x, y, spread=10):
    """21 landmarks scattered around (x, y), in pixels."""
    rng = np.random.default_rng(0)
    return np.array([x, y]) + rng.uniform(-spread, spread, (21, 2))


def test_landmarks_in_crop_own_hand_and_other_hand():
    # 1000 x 500 image, box 100 x 100 px at (200, 100): centre (250, 150), crop side 150
    bbox = (0.2, 0.2, 0.1, 0.2)
    assert landmarks_in_crop(_hand_at(250, 150), bbox, 1000, 500)
    assert landmarks_in_crop(_hand_at(320, 150, spread=1), bbox, 1000, 500)    # inside the margin
    assert not landmarks_in_crop(_hand_at(700, 300), bbox, 1000, 500)          # the other hand
    assert not landmarks_in_crop(_hand_at(330, 150, spread=1), bbox, 1000, 500, margin=1.5)
    assert landmarks_in_crop(_hand_at(330, 150, spread=1), bbox, 1000, 500, margin=2.0)


def test_hand_kind_separates_resting_hands():
    assert hand_kind("no_gesture", "idle_hand") == "idle"
    assert hand_kind("no_gesture", "class") == "no_gesture"
    assert hand_kind("palm", "class") == "palm"


def test_confusion_by_kind_counts_rows_and_columns():
    kinds = ["palm", "palm", "idle", "idle", "no_gesture", "other"]
    pred = ["palm", "no_gesture", "palm", "no_gesture", "no_gesture", "palm"]
    table = confusion_by_kind(kinds, pred, ["palm", "no_gesture", "idle"], ["palm", "no_gesture"])
    assert table.tolist() == [[1, 1], [0, 1], [1, 1]]          # unknown kind "other" left out


def test_top_confusions_ignores_right_answers():
    labels = ["like", "like", "like", "call", "call", "palm"]
    pred = ["call", "call", "like", "like", "call", "palm"]
    assert top_confusions(labels, pred) == [("like", "call", 2), ("call", "like", 1)]


def test_binned_rate_bins_and_skips_nan():
    values = np.array([5, 15, 15, 25, 30, math.nan])
    hits = np.array([1, 1, 0, 0, 1, 1])
    out = binned_rate(values, hits, [0, 10, 20, 30])
    assert [b["n"] for b in out] == [1, 2, 2]                  # 30 falls in the last, closed bin
    assert [b["rate"] for b in out] == [1.0, 0.5, 0.5]
    assert math.isnan(binned_rate(values, hits, [100, 200])[0]["rate"])


def test_frame_speeds():
    xy = np.array([[0, 0], [3, 4], [np.nan, np.nan], [3, 4]], dtype=float)
    s = frame_speeds(xy)
    assert math.isnan(s[0]) and s[1] == 5.0 and math.isnan(s[2]) and math.isnan(s[3])


def test_loss_events_speed_edge_and_gap():
    detected = np.array([1, 1, 1, 0, 0, 1, 0], dtype=bool)
    xy = np.array([[100, 100], [110, 100], [130, 100], [np.nan] * 2, [np.nan] * 2,
                   [30, 200], [np.nan] * 2])
    ev = loss_events(detected, xy, img_w=640, img_h=480)
    assert [e["frame"] for e in ev] == [3, 6]
    assert ev[0]["speed_before"] == 20.0                        # 110 -> 130
    assert ev[0]["edge_px"] == 100.0                            # y = 100 from the top border
    assert ev[0]["gap"] == 2
    assert ev[1]["edge_px"] == 30.0 and ev[1]["gap"] == 1       # lost until the end of the clip
    assert math.isnan(ev[1]["speed_before"])                    # previous frame had no hand


def test_loss_events_mask():
    detected = np.array([1, 0, 1, 0], dtype=bool)
    xy = np.array([[10, 10], [np.nan] * 2, [10, 10], [np.nan] * 2])
    ev = loss_events(detected, xy, 100, 100, mask=np.array([0, 0, 1, 1], dtype=bool))
    assert [e["frame"] for e in ev] == [3]


def test_label_shares_leaves_out_frames_without_hand():
    shares = label_shares(["palm", "palm", "", "no_gesture", ""])
    assert shares == {"palm": 2 / 3, "no_gesture": 1 / 3}
    assert label_shares(["", ""]) == {}


def test_script_live_part_writes_figures(tmp_path):
    """Part 3 of scripts/error_analysis.py runs on the committed task 22 results."""
    from scripts.error_analysis import main

    assert main(["--only-live", "--out", str(tmp_path)]) == 0
    for name in ("task26_live_labels.csv", "task26_live_false.png", "task26_live_delay.png",
                 "task26_tradeoff.png"):
        assert (tmp_path / name).stat().st_size > 0
