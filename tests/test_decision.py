"""Tests for the task 15 decision rule.

Each stream is written as a timeline of `frames(label, count)` blocks, so a test reads as
"palm for 6 frames, then no hand for 1 frame, ...". Frame indices in the expected commands
are 0-based. Unless a test says otherwise the default settings apply: 6 frames in a row,
confidence >= 0.75, re-arm after 3 frames, volume repeats after 18 frames and then every 9.
"""
import numpy as np
import pytest

from src.decision import DecisionRule, Prediction, RuleSettings, pick_hand, to_commands


def frames(label, count, confidence=0.9):
    """`count` identical predictions, so a test stream reads like a timeline."""
    return [Prediction(label, confidence)] * count


# --- Firing once ------------------------------------------------------------------------------------

def test_gesture_held_long_enough_fires_once():
    assert to_commands(frames("palm", 30)) == [(5, "play_pause")]


def test_gesture_shorter_than_min_frames_does_not_fire():
    assert to_commands(frames("palm", 5)) == []


def test_confidence_equal_to_threshold_counts():
    assert to_commands(frames("palm", 6, confidence=0.75)) == [(5, "play_pause")]


def test_low_confidence_frame_breaks_the_run():
    stream = frames("palm", 3) + frames("palm", 1, confidence=0.5) + frames("palm", 6)
    assert to_commands(stream) == [(9, "play_pause")]


def test_nan_confidence_breaks_the_run():
    stream = frames("palm", 3) + frames("palm", 1, confidence=float("nan")) + frames("palm", 3)
    assert to_commands(stream) == []


def test_other_class_frame_restarts_the_count():
    stream = frames("palm", 4) + frames("peace", 1) + frames("palm", 6)
    assert to_commands(stream) == [(10, "play_pause")]


def test_no_gesture_and_no_hand_never_fire():
    assert to_commands(frames("no_gesture", 30) + frames(None, 30)) == []


def test_label_without_command_never_fires():
    assert to_commands(frames("stop", 30)) == []


def test_short_flicker_does_not_fire_again():
    stream = frames("palm", 6) + frames(None, 1) + frames("palm", 6)
    assert to_commands(stream) == [(5, "play_pause")]


def test_same_gesture_fires_again_after_rearm():
    stream = frames("palm", 6) + frames(None, 3) + frames("palm", 6)
    assert to_commands(stream) == [(5, "play_pause"), (14, "play_pause")]


def test_confidence_dip_of_the_held_gesture_does_not_rearm():
    # still the same palm, only less sure: the hand never left the gesture
    stream = frames("palm", 8) + frames("palm", 3, confidence=0.7) + frames("palm", 8)
    assert to_commands(stream) == [(5, "play_pause")]


def test_switching_gesture_fires_the_new_command():
    stream = frames("palm", 6) + frames("peace", 6)
    assert to_commands(stream) == [(5, "play_pause"), (11, "next")]


def test_custom_settings_are_used():
    settings = RuleSettings(min_frames=2, threshold=0.5)
    assert to_commands(frames("call", 2, confidence=0.6), settings) == [(1, "previous")]


def test_update_returns_command_on_the_firing_frame_only():
    rule = DecisionRule()
    outputs = [rule.update(p) for p in frames("peace", 7)]
    assert outputs == [None] * 5 + ["next", None]


def test_reset_forgets_the_current_run():
    rule = DecisionRule()
    for p in frames("palm", 5):
        rule.update(p)
    rule.reset()
    assert rule.update(Prediction("palm", 0.9)) is None


def updates(rule, predictions):
    return [rule.update(p) for p in predictions]


def test_interrupt_does_not_join_frames_before_and_after_the_gap():
    rule = DecisionRule()
    updates(rule, frames("palm", 5))
    rule.interrupt()
    assert updates(rule, frames("palm", 6)) == [None] * 5 + ["play_pause"]


def test_interrupt_does_not_fire_a_held_gesture_again():
    rule = DecisionRule()
    updates(rule, frames("palm", 6))
    rule.interrupt()
    assert updates(rule, frames("palm", 30)) == [None] * 30
    updates(rule, frames(None, 3))                 # the hand really leaves: re-armed
    assert updates(rule, frames("palm", 6))[-1] == "play_pause"


def test_interrupt_needs_all_rearm_frames_after_the_gap():
    rule = DecisionRule()
    updates(rule, frames("palm", 6) + frames(None, 2))
    rule.interrupt()
    assert updates(rule, frames(None, 1) + frames("palm", 6)) == [None] * 7


def test_held_volume_repeats_again_after_an_interrupt():
    rule = DecisionRule()
    updates(rule, frames("like", 6))
    rule.interrupt()
    sent = updates(rule, frames("like", 24))
    assert [i for i, command in enumerate(sent) if command] == [23]


@pytest.mark.parametrize("bad", [
    {"min_frames": 0}, {"threshold": 0.0}, {"threshold": 1.5},
    {"rearm_frames": -1}, {"repeat_delay": 0}, {"repeat_every": 0},
    # frame counts must be whole numbers: with 2.5 the run would never equal min_frames
    {"min_frames": 2.5}, {"rearm_frames": 1.0}, {"repeat_delay": "18"}, {"repeat_every": True},
])
def test_invalid_settings_raise_value_error(bad):
    with pytest.raises(ValueError):
        RuleSettings(**bad)


# --- Repeating volume commands while held ---------------------------------------------------

def test_volume_repeats_while_held():
    # fires at 5, then 5 + 18 = 23, then every 9 frames: 32 (41 is past the end)
    assert to_commands(frames("like", 40)) == [(5, "volume_up"), (23, "volume_up"), (32, "volume_up")]


def test_repeat_stops_when_gesture_is_released():
    stream = frames("dislike", 24) + frames(None, 20)
    assert to_commands(stream) == [(5, "volume_down"), (23, "volume_down")]


def test_one_shot_gesture_does_not_repeat_when_held():
    assert to_commands(frames("peace", 60)) == [(5, "next")]


def test_repeat_classes_are_a_setting():
    settings = RuleSettings(repeat_classes=frozenset())
    assert to_commands(frames("like", 60), settings) == [(5, "volume_up")]


def test_flicker_inside_a_volume_hold_does_not_fire_twice():
    stream = frames("like", 10) + frames(None, 1) + frames("like", 10)
    assert to_commands(stream) == [(5, "volume_up")]


def test_volume_keeps_repeating_after_a_dropped_frame():
    # the hold continues after the gap: its new run counts as already fired, so it repeats
    # once that run reaches 6 + 18 = 24 frames (frames 11..34)
    stream = frames("like", 10) + frames(None, 1) + frames("like", 30)
    assert to_commands(stream) == [(5, "volume_up"), (34, "volume_up")]


# --- Choosing which hand to listen to -------------------------------------------------------

def hand_with_wrist_y(y):
    """A hand whose only meaningful point is the wrist (landmark 0) at image height y."""
    landmarks = np.zeros((21, 3))
    landmarks[0, 1] = y
    return landmarks


def test_pick_hand_chooses_the_highest_wrist():
    assert pick_hand([hand_with_wrist_y(0.8), hand_with_wrist_y(0.3)]) == 1


def test_pick_hand_with_one_hand_returns_it():
    assert pick_hand([hand_with_wrist_y(0.5)]) == 0


def test_pick_hand_with_no_hands_returns_none():
    assert pick_hand([]) is None


def test_pick_hand_tie_returns_the_first():
    assert pick_hand([hand_with_wrist_y(0.4), hand_with_wrist_y(0.4)]) == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_pick_hand_skips_a_wrist_that_is_not_finite(bad):
    assert pick_hand([hand_with_wrist_y(bad), hand_with_wrist_y(0.5)]) == 1
    assert pick_hand([hand_with_wrist_y(bad)]) is None


def test_pick_hand_rejects_wrong_shape():
    with pytest.raises(ValueError):
        pick_hand([np.zeros((5, 3))])
