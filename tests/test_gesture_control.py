"""Tests for the live gesture-control loop (task 16), without a camera."""
import csv
import time

import numpy as np
import pytest

from scripts import gesture_control as gc
from src.decision import DecisionRule, Prediction, RuleSettings
from src.landmarks import Hand


LIKE = {"like": 0.9, "palm": 0.1}


class FakeClassifier:
    """Always gives the same probabilities and remembers the features it was given."""

    def __init__(self, probabilities=LIKE):
        self.result = probabilities
        self.seen = []

    def probabilities(self, features):
        self.seen.append(np.asarray(features))
        return self.result


def make_hand(wrist_y: float, spread: float = 0.2) -> Hand:
    """A hand in normalized image coordinates whose wrist is at height wrist_y."""
    angles = np.linspace(-0.6, 0.6, 21)
    radii = np.linspace(0.0, spread, 21)
    x = 0.5 + radii * np.sin(angles)
    y = wrist_y - radii * np.cos(angles)
    points = np.column_stack([x, y, np.zeros(21)]).astype(np.float32)
    return Hand(landmarks=points, world=points.copy(), handedness="Right", score=0.9)


def test_no_hand_gives_no_probabilities():
    assert gc.classify_frame([], 640, 480, FakeClassifier()) == ({}, None)


def test_highest_hand_is_classified():
    low, high = make_hand(0.9), make_hand(0.6, spread=0.3)
    classifier = FakeClassifier()
    probabilities, chosen = gc.classify_frame([low, high], 640, 480, classifier)
    assert chosen == 1
    assert probabilities == LIKE
    expected = gc.hand_features(gc.hand_to_pixels(high, 640, 480), "Right")
    np.testing.assert_allclose(classifier.seen[0], expected)


def test_degenerate_hand_counts_as_no_hand():
    points = np.full((21, 3), 0.5, dtype=np.float32)
    flat = Hand(landmarks=points, world=points.copy(), handedness="Right", score=0.9)
    assert gc.classify_frame([flat], 640, 480, FakeClassifier()) == ({}, None)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_hand_with_invalid_landmark_counts_as_no_hand(bad):
    hand = make_hand(0.8)
    hand.landmarks[8, 0] = bad                          # index fingertip: palm size stays valid
    classifier = FakeClassifier()
    assert gc.classify_frame([hand], 640, 480, classifier) == ({}, None)
    assert classifier.seen == []


def test_step_fires_after_min_frames():
    rule = DecisionRule(RuleSettings(min_frames=3))
    classifier = FakeClassifier()
    results = [gc.step([make_hand(0.8)], 640, 480, classifier, rule) for _ in range(3)]
    assert [r.command for r in results] == [None, None, "volume_up"]
    assert results[0].prediction == Prediction("like", 0.9)
    assert results[0].probabilities == LIKE and results[0].chosen == 0


def test_step_without_hand():
    result = gc.step([], 640, 480, FakeClassifier(), DecisionRule())
    assert result == gc.FrameResult({}, Prediction(None, 0.0), None, None)


def test_latency_summary():
    stats = gc.LatencyStats()
    for ms in range(1, 101):
        stats.add("frame", float(ms))
    median, p95 = stats.summary()["frame"]
    assert median == pytest.approx(50.5)
    assert p95 == pytest.approx(95.05)


def test_frame_log_writes_rows(tmp_path):
    path = tmp_path / "log.csv"
    with gc.FrameLog(path) as log:
        log.write(0, 12, Prediction("like", 0.9), "volume_up", capture_ms=3)
        log.write(1, 45, Prediction(None, 0.0), None)
    lines = path.read_text().splitlines()
    assert lines == ["frame,time_ms,label,confidence,command,capture_ms",
                     "0,12,like,0.9,volume_up,3",
                     "1,45,,0.0,,"]


class FakeCamera:
    """Returns the given read results in order, then keeps failing."""

    def __init__(self, results):
        self.results = list(results)
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.results and self.results.pop(0):
            return True, np.zeros((4, 4, 3), np.uint8)
        return False, None


def test_read_frame_waits_through_failed_reads():
    camera = FakeCamera([False, False, True])
    frame = gc.read_frame(camera, timeout_s=1.0)
    assert frame is not None and camera.reads == 3


def test_read_frame_gives_up_after_timeout():
    assert gc.read_frame(FakeCamera([]), timeout_s=0.05) is None


def test_camera_view_mirrors_or_hides():
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    frame[:, 0] = 255                                   # left column white
    assert gc.camera_view(frame)[:, 2].min() == 255     # mirrored: now the right column
    hidden = gc.camera_view(frame, hide=True)
    assert hidden.shape == frame.shape and hidden.max() == 0
    assert gc.parse_args(["--hide-camera"]).hide_camera and not gc.parse_args([]).hide_camera


class FakeDetector:
    """Sees the same hand in every frame."""

    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def detect(self, frame, timestamp_ms):
        return [make_hand(0.8)]


class SlowCamera(FakeCamera):
    """Good frames, with a pause of `pause_s` before read number `pause_at` (from 0)."""

    def __init__(self, frames, pause_at=None, pause_s=0.0):
        super().__init__([True] * frames)
        self.pause_at, self.pause_s = pause_at, pause_s

    def read(self):
        if self.reads == self.pause_at:
            time.sleep(self.pause_s)
        return super().read()

    def release(self):
        pass


def run_main(monkeypatch, tmp_path, camera, send_works=True):
    """Run the demo without camera, model, window or keys.

    Returns the commands in the log and the last command shown by the panel in every frame.
    """
    shown = []

    class FakeSender:
        def send(self, command):
            return send_works

    def fake_panel(height, probabilities, rule, last_command):
        shown.append(last_command)
        return np.zeros((height, 4, 3), np.uint8)

    monkeypatch.setattr(gc, "open_camera", lambda index: camera)
    monkeypatch.setattr(gc, "HandDetector", FakeDetector)
    monkeypatch.setattr(gc.GestureClassifier, "load", lambda path: FakeClassifier({"palm": 0.9}))
    monkeypatch.setattr(gc, "PrintSender", FakeSender)
    monkeypatch.setattr(gc, "draw_panel", fake_panel)
    monkeypatch.setattr(gc, "CAMERA_GAP_SECONDS", 0.2)
    monkeypatch.setattr(gc, "read_frame", lambda cap: cap.read()[1])
    monkeypatch.setattr(gc.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(gc.cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(gc.cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(gc.cv2, "destroyAllWindows", lambda: None)
    log = tmp_path / "log.csv"
    assert gc.main(["--dry-run", "--log", str(log)]) == 0
    with open(log, newline="", encoding="utf-8") as f:
        return [row["command"] for row in csv.DictReader(f)], shown


def test_sent_command_is_shown(monkeypatch, tmp_path):
    logged, shown = run_main(monkeypatch, tmp_path, SlowCamera(6))
    assert logged == [""] * 5 + ["play_pause"]
    assert shown == [None] * 5 + ["play_pause"]


def test_refused_command_is_logged_but_not_shown(monkeypatch, tmp_path):
    logged, shown = run_main(monkeypatch, tmp_path, SlowCamera(6), send_works=False)
    assert logged == [""] * 5 + ["play_pause"]          # the log records the decision rule
    assert shown == [None] * 6


def test_camera_gap_starts_the_gesture_again(monkeypatch, tmp_path):
    logged, _ = run_main(monkeypatch, tmp_path, SlowCamera(9, pause_at=3, pause_s=0.3))
    assert logged == [""] * 8 + ["play_pause"]          # 3 frames before the gap do not count
