"""Tests for the table helpers of scripts/confidence_study.py, on tiny hand-made inputs."""
import numpy as np

from scripts import confidence_study as cs

CLASSES = ["like", "no_gesture", "palm"]


def test_threshold_rows_count_no_gesture_class_hands_that_fire():
    # four hands: a right palm, a wrong palm (predicted like), an idle hand predicted palm,
    # and a HaGRID no_gesture-class hand predicted like
    y = np.array(["palm", "palm", "no_gesture", "no_gesture"])
    source = np.array(["class", "class", "idle_hand", "class"])
    probabilities = np.array([
        [0.1, 0.0, 0.9],   # palm, right
        [0.8, 0.0, 0.2],   # like, wrong
        [0.0, 0.3, 0.7],   # palm, idle hand fires
        [0.6, 0.4, 0.0],   # like, no_gesture-class hand fires
    ])
    rows = cs.threshold_rows("m", probabilities, CLASSES, y, source)
    at_zero = rows[0]
    assert at_zero["gesture_right_accepted"] == 0.5
    assert at_zero["gesture_wrong_accepted"] == 0.5
    assert at_zero["idle_fires"] == 1.0
    assert at_zero["no_gesture_class_fires"] == 1.0
    at_0_7 = next(r for r in rows if r["threshold"] == 0.7)
    assert at_0_7["no_gesture_class_fires"] == 0.0   # its confidence is 0.6


def test_cue_shares_count_ties_separately():
    pairs_values = [(0.2, 0.5), (0.5, 0.2), (0.4, 0.4), (0.1, 0.9)]   # (gesturing, idle)
    wins, ties = cs.cue_shares(pairs_values, gesturing_wins=lambda g, i: g < i)
    assert wins == 0.5
    assert ties == 0.25
