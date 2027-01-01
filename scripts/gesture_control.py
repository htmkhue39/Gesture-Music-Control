"""Task 16: control the music player with hand gestures from the webcam.

    python scripts/gesture_control.py --dry-run     # print the commands, press no keys
    python scripts/gesture_control.py               # press the media keys for real

Every frame: MediaPipe finds up to 2 hands -> the highest hand is chosen (task 15) ->
the SVM gives a label and a confidence -> the decision rule (task 15) decides whether to
send a command -> the command is pressed as a media key (palm = play/pause, like = volume up,
dislike = volume down, peace = next, call = previous). q or Esc quits.

The window (task 19) shows the camera with the chosen hand in green (other hands in gray)
and a side panel: the probability of every class for this frame, what the decision rule is
doing, the last command and the gesture list (`src/live_view.py`). With --hide-camera the
camera image is replaced by black, so only the hand skeletons are shown: for recording the
demo without faces (task 27).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from scripts.webcam_demo import draw_hands, mirror_hands, open_camera
from src.decision import DecisionRule, Prediction, RuleSettings, pick_hand
from src.gesture_model import (DEFAULT_MODEL_PATH, GestureClassifier, best_prediction,
                               hand_features, hand_to_pixels)
from src.landmarks import Hand, HandDetector
from src.live_view import draw_camera_info, draw_panel, side_by_side
from src.media_keys import PERMISSION_HINT, MediaKeySender, PrintSender

WINDOW = "Gesture Music Control"
OTHER_HAND_COLOUR = (150, 150, 150)    # hands that are not classified are drawn in gray
COMMAND_SHOWN_SECONDS = 1.0
# A Mac camera sometimes fails a few reads (often right after opening): wait this long
# for a good frame before giving up.
CAMERA_TIMEOUT_SECONDS = 2.0
# Two frames further apart than this are not "in a row" for the decision rule. Normal frames
# come every 33-67 ms (30-15 fps).
CAMERA_GAP_SECONDS = 0.5


def read_frame(cap, timeout_s: float = CAMERA_TIMEOUT_SECONDS) -> np.ndarray | None:
    """The next camera frame, retrying failed reads for up to timeout_s; None if none came."""
    deadline = time.monotonic() + timeout_s
    while True:
        ok, frame = cap.read()
        if ok:
            return frame
        if time.monotonic() > deadline:
            return None
        time.sleep(0.01)


def camera_view(frame: np.ndarray, hide: bool = False) -> np.ndarray:
    """The image to draw the hands on: the mirrored camera frame, or black if `hide`."""
    return np.zeros_like(frame) if hide else cv2.flip(frame, 1)


def classify_frame(hands: list[Hand], width: int, height: int,
                   classifier) -> tuple[dict[str, float], int | None]:
    """Classify the highest hand of one frame.

    Returns {class: probability} and the index of the chosen hand. No hand, or a hand whose
    landmarks cannot be normalized (all points on top of each other) or are not finite numbers,
    gives ({}, None).
    """
    chosen = pick_hand([hand.landmarks for hand in hands])
    if chosen is None:
        return {}, None
    hand = hands[chosen]
    try:
        features = hand_features(hand_to_pixels(hand, width, height), hand.handedness)
    except ValueError:
        return {}, None
    if not np.isfinite(features).all():
        return {}, None
    return classifier.probabilities(features), chosen


@dataclass(frozen=True)
class FrameResult:
    """Everything one frame of the loop produced."""

    probabilities: dict[str, float]    # of the chosen hand; empty without a hand
    prediction: Prediction             # the raw prediction: most likely class
    command: str | None                # what the decision rule sends, if anything
    chosen: int | None                 # index of the classified hand in `hands`


def step(hands: list[Hand], width: int, height: int, classifier,
         rule: DecisionRule) -> FrameResult:
    """One frame of the loop: classify (raw prediction), then let the decision rule decide."""
    probabilities, chosen = classify_frame(hands, width, height, classifier)
    prediction = best_prediction(probabilities)
    return FrameResult(probabilities, prediction, rule.update(prediction), chosen)


class LatencyStats:
    """Collect timings in milliseconds per stage and summarize them at the end."""

    def __init__(self):
        self.times: dict[str, list[float]] = defaultdict(list)

    def add(self, name: str, ms: float) -> None:
        self.times[name].append(ms)

    def summary(self) -> dict[str, tuple[float, float]]:
        """{stage: (median ms, 95th percentile ms)}."""
        return {name: (float(np.median(values)), float(np.percentile(values, 95)))
                for name, values in self.times.items()}


class FrameLog:
    """Write one CSV row per frame, to tune the decision rule later on real clips.

    time_ms is when the frame was classified, capture_ms when the program received it from the
    camera (both `time.monotonic()` in ms). The live evaluation (task 22,
    `scripts/live_eval.py`) measures the gesture-to-command delay from capture_ms of the first
    gesture frame.
    """

    COLUMNS = ["frame", "time_ms", "label", "confidence", "command", "capture_ms"]

    def __init__(self, path: Path):
        self.path = Path(path)

    def __enter__(self) -> "FrameLog":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.COLUMNS)
        return self

    def write(self, frame: int, time_ms: int, prediction: Prediction, command: str | None,
              capture_ms: int | None = None) -> None:
        self._writer.writerow([frame, time_ms, prediction.label or "",
                               round(prediction.confidence, 4), command or "",
                               "" if capture_ms is None else capture_ms])

    def __exit__(self, *exc) -> None:
        self._file.close()


def parse_args(argv: list[str] | None):
    defaults = RuleSettings()
    parser = argparse.ArgumentParser(description="Control the music player with hand gestures.")
    parser.add_argument("--dry-run", action="store_true", help="print commands, press no keys")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--threshold", type=float, default=defaults.threshold,
                        help=f"minimum confidence for a frame to count (default {defaults.threshold})")
    parser.add_argument("--min-frames", type=int, default=defaults.min_frames,
                        help=f"frames in a row before a command (default {defaults.min_frames})")
    parser.add_argument("--log", type=Path, help="write every frame's prediction to this CSV")
    parser.add_argument("--hide-camera", action="store_true",
                        help="show only the hand skeletons on black, not the camera image")
    return parser.parse_args(argv)


def print_latency(stats: LatencyStats) -> None:
    print("\nLatency per frame (ms): median / 95th percentile")
    for name, (median, p95) in stats.summary().items():
        print(f"  {name:<10}{median:7.1f} / {p95:.1f}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model.exists():
        print(f"{args.model} not found: run python scripts/train_final_model.py first.")
        return 1
    classifier = GestureClassifier.load(args.model)
    rule = DecisionRule(RuleSettings(min_frames=args.min_frames, threshold=args.threshold))
    sender = PrintSender() if args.dry_run else MediaKeySender()
    print("Dry run: commands are printed, no keys are pressed." if args.dry_run
          else "Commands are pressed as media keys. Keep one music player open.")
    if not args.dry_run and sys.platform == "darwin":
        print("If nothing happens: " + PERMISSION_HINT)

    try:
        cap = open_camera(args.camera)
    except RuntimeError as e:
        print(e)
        return 1

    stats = LatencyStats()
    frame_times: deque[float] = deque(maxlen=30)
    last_command, last_command_time = None, 0.0
    last_frame_time = None
    log_context = FrameLog(args.log) if args.log else nullcontext()
    try:
        with log_context as log, HandDetector(video=True, num_hands=2) as detector:
            frame_index = 0
            while True:
                frame = read_frame(cap)
                if frame is None:
                    print(f"Camera {args.camera} sent no frames for {CAMERA_TIMEOUT_SECONDS:.0f} s. "
                          "Check that your terminal/IDE may use the camera (System Settings > "
                          "Privacy & Security > Camera), that no other app is using it, "
                          "or try another camera with --camera 1.")
                    break
                start = time.perf_counter()
                frame_time = time.monotonic()
                capture_ms = int(frame_time * 1000)
                if last_frame_time is not None and frame_time - last_frame_time > CAMERA_GAP_SECONDS:
                    rule.interrupt()
                last_frame_time = frame_time
                height, width = frame.shape[:2]
                # Detect on the raw frame (correct handedness); show a mirror view.
                hands = detector.detect(frame, timestamp_ms=int(time.monotonic() * 1000))
                detected = time.perf_counter()
                result = step(hands, width, height, classifier, rule)
                classified = time.perf_counter()
                # Show only commands that were really sent; the log keeps every decision.
                if result.command is not None and sender.send(result.command):
                    last_command, last_command_time = result.command, time.monotonic()
                if log:
                    log.write(frame_index, int(time.monotonic() * 1000), result.prediction,
                              result.command, capture_ms)

                stats.add("detect", (detected - start) * 1000)
                stats.add("classify", (classified - detected) * 1000)
                stats.add("frame", (classified - start) * 1000)
                frame_times.append(time.monotonic())
                fps = 0.0
                if len(frame_times) > 1 and frame_times[-1] > frame_times[0]:
                    fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                if time.monotonic() - last_command_time > COMMAND_SHOWN_SECONDS:
                    last_command = None

                view = camera_view(frame, args.hide_camera)
                others = [hand for i, hand in enumerate(hands) if i != result.chosen]
                draw_hands(view, mirror_hands(others), colour=OTHER_HAND_COLOUR)
                if result.chosen is not None:
                    draw_hands(view, mirror_hands([hands[result.chosen]]))
                draw_camera_info(view, fps, (classified - start) * 1000)
                panel = draw_panel(height, result.probabilities, rule, last_command)
                cv2.imshow(WINDOW, side_by_side(view, panel))
                frame_index += 1
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if stats.times:
            print_latency(stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
