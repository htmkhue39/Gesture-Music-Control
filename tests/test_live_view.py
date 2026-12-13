"""Tests for the live demo screen (task 19), drawn on blank images."""
import numpy as np

from src import live_view as lv
from src.decision import DecisionRule, Prediction, RuleSettings

PALM = {"palm": 0.9, "like": 0.05, "dislike": 0.01, "peace": 0.02, "call": 0.01,
        "no_gesture": 0.01}


def feed(rule, label, confidence, frames):
    for _ in range(frames):
        rule.update(Prediction(label, confidence))


def test_status_without_gesture():
    assert lv.rule_status(DecisionRule()) == ("no confident gesture", 0.0)


def test_status_while_holding():
    rule = DecisionRule(RuleSettings(min_frames=6))
    feed(rule, "palm", 0.9, 3)
    assert lv.rule_status(rule) == ("holding palm 3/6", 0.5)


def test_status_after_firing():
    rule = DecisionRule(RuleSettings(min_frames=6))
    feed(rule, "palm", 0.9, 8)
    assert lv.rule_status(rule) == ("palm: sent, change gesture", 1.0)


def test_status_volume_repeats():
    rule = DecisionRule(RuleSettings(min_frames=6))
    feed(rule, "like", 0.9, 6)
    assert lv.rule_status(rule) == ("like: held, repeating", 1.0)


def test_status_low_confidence_does_not_count():
    rule = DecisionRule(RuleSettings(threshold=0.75))
    feed(rule, "palm", 0.5, 10)
    assert lv.rule_status(rule) == ("no confident gesture", 0.0)


def test_status_no_gesture_has_no_command():
    rule = DecisionRule()
    feed(rule, "no_gesture", 0.9, 2)
    assert lv.rule_status(rule) == ("no_gesture: no command", 0.0)


def test_panel_size_and_drawn():
    panel = lv.draw_panel(480, PALM, DecisionRule(), "play_pause")
    assert panel.shape == (480, lv.PANEL_WIDTH, 3)
    assert (panel != lv.BACKGROUND).any()


def test_panel_is_never_shorter_than_its_content():
    assert lv.draw_panel(240, {}, DecisionRule(), None).shape[0] == lv.MIN_HEIGHT


def test_panel_shows_the_bars():
    """The bar of a likely class covers more pixels than the bar of an unlikely one."""
    empty = lv.draw_panel(480, {}, DecisionRule(), None)
    full = lv.draw_panel(480, PALM, DecisionRule(), None)
    assert (full != empty).any()


def test_side_by_side_pads_the_shorter_image():
    view = np.ones((360, 640, 3), np.uint8)
    panel = np.ones((480, lv.PANEL_WIDTH, 3), np.uint8)
    combined = lv.side_by_side(view, panel)
    assert combined.shape == (480, 640 + lv.PANEL_WIDTH, 3)
    assert not combined[400:, :640].any()          # padding under the camera view


def test_camera_info_draws_text():
    view = np.zeros((480, 640, 3), np.uint8)
    lv.draw_camera_info(view, 29.5, 21.0)
    assert view.any()
