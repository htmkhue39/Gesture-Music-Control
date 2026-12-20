"""Live evaluation (task 22): false commands per minute and gesture-to-command delay.

Input: frame logs written by the demo, `python scripts/gesture_control.py --dry-run --log X.csv`
(one row per webcam frame: frame, time_ms, label, confidence, command, capture_ms).

Two kinds of session, told apart by the file name `<person>_<kind>[_<detail>].csv`:

- **normal** (`linh_normal_typing.csv`): the person uses the computer and makes no control
  gesture on purpose. Every command in it is a false activation.
- **gesture** (`linh_palm.csv`, kind = palm, like, dislike, peace or call): the person shows
  that gesture a fixed number of times (the "attempts"), lowering the hand in between. Gives
  how many attempts fired the right command and the delay of each.

An **event** is a command that starts a hold. A held like or dislike repeats its key press
(task 15): those repeats are key presses but not new events. Events are found by replaying the
logged predictions through the decision rule with repeats switched off, which fires exactly
the commands that are not repeats.

**Delay** of an event: from the moment the program received the first frame of the hold
(the first frame of the unbroken run of frames whose raw label is the gesture, whatever its
confidence) to the moment the command is issued (the end of the processing of the frame that
fired it). It contains the
decision rule's wait and the processing time; the camera's own latency and the player's
reaction are not in it.
"""
from __future__ import annotations

import csv
import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from src.decision import DEFAULT_COMMANDS, Prediction, RuleSettings, to_commands

NORMAL = "normal"
GESTURES = tuple(DEFAULT_COMMANDS)            # palm, like, dislike, peace, call
NAME_PATTERN = re.compile(r"^(?P<person>[a-z0-9]+)_(?P<kind>[a-z]+)(?:_(?P<detail>[a-z0-9_-]+))?$")


@dataclass(frozen=True)
class FrameRow:
    """One row of a frame log."""

    frame: int
    time_ms: int                   # when the frame was classified
    label: str | None              # most likely class, None without a hand
    confidence: float
    command: str | None            # what the live decision rule sent on this frame
    capture_ms: int | None         # when the program received the frame (newer logs only)

    @property
    def start_ms(self) -> int:
        """When the frame entered the pipeline: capture time if logged, else classification time."""
        return self.capture_ms if self.capture_ms is not None else self.time_ms


@dataclass(frozen=True)
class SessionInfo:
    """What a log file name says about the session."""

    person: str
    kind: str                      # "normal" or a gesture name
    detail: str = ""               # activity or take number, free text


@dataclass(frozen=True)
class Event:
    """A command that starts a hold."""

    index: int                     # row index in the log where it fired
    command: str
    onset: int                     # row index of the first frame of the hold
    delay_frames: int
    delay_ms: int


def parse_name(path: str | Path) -> SessionInfo:
    """Read person, kind and detail from `<person>_<kind>[_<detail>].csv`.

    Raises ValueError for names that do not follow the pattern or have an unknown kind.
    """
    stem = Path(path).stem.lower()
    match = NAME_PATTERN.match(stem)
    if match is None:
        raise ValueError(f"{Path(path).name}: expected <person>_<kind>[_<detail>].csv, "
                         f"for example linh_normal_typing.csv or linh_palm.csv")
    kind = match["kind"]
    if kind != NORMAL and kind not in GESTURES:
        raise ValueError(f"{Path(path).name}: kind must be '{NORMAL}' or one of "
                         f"{', '.join(GESTURES)}, got '{kind}'")
    return SessionInfo(match["person"], kind, match["detail"] or "")


def _optional_int(text: str | None) -> int | None:
    return int(text) if text not in (None, "") else None


def read_log(path: str | Path) -> list[FrameRow]:
    """Read a frame log written by `scripts/gesture_control.py --log`."""
    with open(path, newline="", encoding="utf-8") as f:
        return [FrameRow(frame=int(row["frame"]), time_ms=int(row["time_ms"]),
                         label=row["label"] or None, confidence=float(row["confidence"]),
                         command=row["command"] or None,
                         capture_ms=_optional_int(row.get("capture_ms")))
                for row in csv.DictReader(f)]


def predictions(rows: Sequence[FrameRow]) -> list[Prediction]:
    """The logged per-frame predictions, ready for the decision rule."""
    return [Prediction(row.label, row.confidence) for row in rows]


def minutes(rows: Sequence[FrameRow]) -> float:
    """Length of the session in minutes, from the first to the last frame."""
    if len(rows) < 2:
        return 0.0
    return (rows[-1].time_ms - rows[0].time_ms) / 60_000


def frames_per_second(rows: Sequence[FrameRow]) -> float:
    length_s = minutes(rows) * 60
    return (len(rows) - 1) / length_s if length_s > 0 else 0.0


def hand_share(rows: Sequence[FrameRow]) -> float:
    """Share of frames in which a hand was classified."""
    return sum(row.label is not None for row in rows) / len(rows) if rows else 0.0


def key_presses(rows: Sequence[FrameRow], settings: RuleSettings) -> list[tuple[int, str]]:
    """(row index, command) for every key press the rule sends, repeats included."""
    return to_commands(predictions(rows), settings)


def events(rows: Sequence[FrameRow], settings: RuleSettings) -> list[Event]:
    """The commands that start a hold, each with its onset and delay."""
    no_repeats = dataclasses.replace(settings, repeat_classes=frozenset())
    gesture_of = {command: gesture for gesture, command in settings.commands.items()}
    found = []
    for index, command in to_commands(predictions(rows), no_repeats):
        gesture = gesture_of[command]
        onset = index
        while onset > 0 and rows[onset - 1].label == gesture:
            onset -= 1
        found.append(Event(index, command, onset, delay_frames=index - onset,
                           delay_ms=rows[index].time_ms - rows[onset].start_ms))
    return found


def logged_mismatches(rows: Sequence[FrameRow], settings: RuleSettings) -> int:
    """How many frames' logged command differs from replaying the rule with `settings`.

    0 means the session ran with these settings. A few can come from the confidence being
    rounded to 4 decimals in the log.
    """
    replayed = dict(key_presses(rows, settings))
    return sum(row.command != replayed.get(index) for index, row in enumerate(rows))


def normal_summary(rows: Sequence[FrameRow], settings: RuleSettings) -> dict:
    """False activations of a normal-use session."""
    found = events(rows, settings)
    presses = key_presses(rows, settings)
    length = minutes(rows)
    by_command = {command: sum(e.command == command for e in found)
                  for command in settings.commands.values()}
    return {"minutes": length, "events": len(found), "key_presses": len(presses),
            "events_per_min": len(found) / length if length > 0 else float("nan"),
            "presses_per_min": len(presses) / length if length > 0 else float("nan"),
            **{f"events_{command}": n for command, n in by_command.items()}}


def gesture_summary(rows: Sequence[FrameRow], gesture: str, attempts: int,
                    settings: RuleSettings) -> tuple[dict, list[Event]]:
    """Hits, wrong commands and delays of a session where `gesture` was shown `attempts` times.

    hits = right-command events, at most `attempts`; extra = right-command events beyond the
    attempts (an attempt that fired twice); wrong = events of any other command.
    """
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    expected = settings.commands[gesture]
    found = events(rows, settings)
    right = [e for e in found if e.command == expected]
    wrong = [e for e in found if e.command != expected]
    hits = min(len(right), attempts)
    delays = [e.delay_ms for e in right]
    return ({"attempts": attempts, "hits": hits, "recall": hits / attempts,
             "extra": max(0, len(right) - attempts), "wrong": len(wrong),
             "wrong_commands": " ".join(e.command for e in wrong),
             "delay_median_ms": float(np.median(delays)) if delays else float("nan"),
             "delay_p90_ms": float(np.percentile(delays, 90)) if delays else float("nan")},
            right)


def pooled_delays(delays: Iterable[float]) -> dict:
    """Median, 90th percentile, mean and count of a set of delays in ms."""
    values = np.asarray(list(delays), dtype=float)
    if values.size == 0:
        return {"n": 0, "median_ms": float("nan"), "p90_ms": float("nan"),
                "mean_ms": float("nan")}
    return {"n": int(values.size), "median_ms": float(np.median(values)),
            "p90_ms": float(np.percentile(values, 90)), "mean_ms": float(values.mean())}
