"""Decision rule (task 15): turn per-frame predictions into music commands.

The classifier gives one (label, confidence) per video frame. Acting on every frame would
fire commands on noise, so a command is sent only when the same gesture is predicted for
several frames in a row, each above a confidence threshold. A held gesture fires once;
to fire it again the hand must leave the gesture for a few frames ("re-arm"). Volume
gestures are the exception: holding them repeats the command, like holding a key.

Research and the reasons for the default values: docs/task15-decision-rule.md.
"""
from __future__ import annotations

import numbers
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

# Gesture -> command, as chosen in task 4. Labels that are not keys here (no_gesture,
# backup classes) never send a command.
DEFAULT_COMMANDS: dict[str, str] = {
    "palm": "play_pause",
    "like": "volume_up",
    "dislike": "volume_down",
    "peace": "next",
    "call": "previous",
}


@dataclass(frozen=True)
class Prediction:
    """The classifier's output for one frame.

    label: the predicted class, or None when no hand was found in the frame.
    confidence: the probability of that class, between 0 and 1.
    """

    label: str | None
    confidence: float


@dataclass(frozen=True)
class RuleSettings:
    """Settings of the decision rule. All durations are counted in frames.

    The milliseconds in the comments assume a webcam at 30 frames per second.
    """

    # Frames in a row the same gesture must be seen before its command is sent (~200 ms).
    min_frames: int = 6
    # Lowest confidence for a frame to count. Frames below it break the run.
    threshold: float = 0.75
    # Frames without a gesture before that same gesture can fire again (~100 ms).
    # Stops a one-frame detection gap from toggling play/pause twice.
    rearm_frames: int = 3
    # Gestures whose command repeats while the gesture is held (volume up and down).
    repeat_classes: frozenset[str] = frozenset({"like", "dislike"})
    # Frames after the first command before the first repeat (~600 ms).
    repeat_delay: int = 18
    # Frames between two repeats after that (~300 ms).
    repeat_every: int = 9
    # Gesture -> command map.
    commands: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_COMMANDS))

    def __post_init__(self) -> None:
        _check_frame_count("min_frames", self.min_frames, minimum=1)
        _check_frame_count("rearm_frames", self.rearm_frames, minimum=0)
        _check_frame_count("repeat_delay", self.repeat_delay, minimum=1)
        _check_frame_count("repeat_every", self.repeat_every, minimum=1)
        if not 0 < self.threshold <= 1:
            raise ValueError(f"threshold must be in (0, 1], got {self.threshold}")


def _check_frame_count(name: str, value: object, minimum: int) -> None:
    """Raise ValueError unless `value` is a whole number of frames >= minimum.

    Frame counts are compared with `==` (a run fires when it *equals* min_frames), so a
    value like 2.5 would silently never fire. NumPy integers are fine; bool is rejected,
    although Python treats it as an int.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be a whole number of frames, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


class DecisionRule:
    """Stateful decision rule: feed it one prediction per frame with `update`.

    Use this in a live loop (one call per webcam frame). For a recorded list of predictions,
    `to_commands` does the loop for you.
    """

    def __init__(self, settings: RuleSettings | None = None) -> None:
        self.settings = settings if settings is not None else RuleSettings()
        self.reset()

    def reset(self) -> None:
        """Forget everything seen so far, e.g. when the camera restarts."""
        # The gesture seen in the current run of frames, and how many frames in a row.
        self.run_label: str | None = None
        self.run_length = 0
        # Whether the current run has already sent its command (needed for repeats).
        self.run_has_fired = False
        # The gesture that fired last; it cannot fire again until it is re-armed.
        self.locked_label: str | None = None
        self.frames_without_locked = 0

    def interrupt(self) -> None:
        """The video stopped for a while: frames before and after the gap are not in a row.

        The current run starts again from zero. Unlike `reset`, the last fired gesture stays
        locked: the hand may have been held through the gap, and then it must not fire twice.
        """
        self._extend_run(None)
        self.frames_without_locked = 0

    def update(self, prediction: Prediction) -> str | None:
        """Take the prediction for the next frame; return a command to send, or None."""
        frame_label = self._counted_label(prediction)
        self._extend_run(frame_label)
        self._update_lock(prediction.label)
        self._resume_held_gesture()
        if self._should_fire() or self._should_repeat():
            self.run_has_fired = True
            self.locked_label = self.run_label
            self.frames_without_locked = 0
            return self.settings.commands[self.run_label]
        return None

    def _counted_label(self, prediction: Prediction) -> str | None:
        """The frame's label if it is confident enough to count, else None.

        Written as `confidence >= threshold` on purpose: a NaN confidence compares False,
        so a broken model output simply does not count.
        """
        if prediction.label is None:
            return None
        if prediction.confidence >= self.settings.threshold:
            return prediction.label
        return None

    def _extend_run(self, frame_label: str | None) -> None:
        """Grow the current run if the frame continues it, otherwise start a new one."""
        if frame_label is not None and frame_label == self.run_label:
            self.run_length += 1
        elif frame_label is None:
            self.run_label = None
            self.run_length = 0
            self.run_has_fired = False
        else:
            self.run_label = frame_label
            self.run_length = 1
            self.run_has_fired = False

    def _update_lock(self, raw_label: str | None) -> None:
        """Release the last fired gesture after enough frames without it.

        Uses the raw label, whatever its confidence: a less confident frame of the same
        gesture means the hand is still there, so it must not re-arm (otherwise a held palm
        whose confidence dips would toggle play/pause twice).
        """
        if self.locked_label is None:
            return
        if raw_label == self.locked_label:
            self.frames_without_locked = 0
            return
        self.frames_without_locked += 1
        if self.frames_without_locked >= self.settings.rearm_frames:
            self.locked_label = None

    def _resume_held_gesture(self) -> None:
        """Treat a locked gesture that builds a full run again as the same, continuing hold.

        After a short gap (a dropped or uncertain frame) the gesture starts a new run while it
        is still locked. That run must not fire again, but it must still repeat for volume
        gestures, so it is marked as already fired.
        """
        if self.run_label is None or self.run_label != self.locked_label:
            return
        if self.run_length == self.settings.min_frames:
            self.run_has_fired = True

    def _should_fire(self) -> bool:
        """True on the frame where an unlocked gesture with a command reaches min_frames."""
        if self.run_label not in self.settings.commands:
            return False
        if self.run_label == self.locked_label:
            return False
        return self.run_length == self.settings.min_frames

    def _should_repeat(self) -> bool:
        """True on the frames where a held volume gesture sends its command again.

        Only a run that already fired repeats: first after `repeat_delay` more frames, then
        every `repeat_every` frames, for as long as the run lasts.
        """
        if not self.run_has_fired:
            return False
        if self.run_label not in self.settings.repeat_classes:
            return False
        frames_after_first_repeat = (self.run_length - self.settings.min_frames
                                     - self.settings.repeat_delay)
        if frames_after_first_repeat < 0:
            return False
        return frames_after_first_repeat % self.settings.repeat_every == 0


def to_commands(predictions: Iterable[Prediction],
                settings: RuleSettings | None = None) -> list[tuple[int, str]]:
    """Run the decision rule over a stream of predictions.

    Returns (frame index, command) for every command sent, frame indices counted from 0.
    This is the end product of task 15: predictions in, commands out.
    """
    rule = DecisionRule(settings)
    sent = []
    for frame_index, prediction in enumerate(predictions):
        command = rule.update(prediction)
        if command is not None:
            sent.append((frame_index, command))
    return sent


def pick_hand(hand_landmarks: Sequence[np.ndarray]) -> int | None:
    """Choose which detected hand to classify: the one whose wrist is highest in the image.

    hand_landmarks: one (21, 3) array per detected hand, in normalized image coordinates
    (`hand.landmarks` from src/landmarks.py), so a smaller y is higher in the image.
    Returns the index of the chosen hand (the first one on a tie), or None if there is no hand.
    A hand whose wrist height is NaN or infinite is skipped.

    Why: an idle second hand is often classified as a gesture with high confidence, so a
    threshold cannot filter it. In 1,319 HaGRID images with a gesturing and an idle hand,
    the gesturing hand had the higher wrist 90.6 % of the time. HaGRID photos are posed;
    check this on webcam clips (task 16).
    """
    best_index = None
    best_wrist_y = None
    for index, landmarks in enumerate(hand_landmarks):
        landmarks = np.asarray(landmarks)
        if landmarks.ndim != 2 or landmarks.shape[0] != 21 or landmarks.shape[1] < 2:
            raise ValueError(f"expected (21, 2 or 3) landmarks per hand, got {landmarks.shape}")
        wrist_y = landmarks[0, 1]
        if not np.isfinite(wrist_y):           # NaN would win: no later hand compares below it
            continue
        if best_wrist_y is None or wrist_y < best_wrist_y:
            best_index = index
            best_wrist_y = wrist_y
    return best_index
