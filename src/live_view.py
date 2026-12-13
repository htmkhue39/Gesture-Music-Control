"""Task 19: the screen of the live demo.

Next to the camera view (mirrored, hands drawn on top) a side panel shows, from top to
bottom, what happens to every frame:

1. THIS FRAME: the classifier's probability for every class (the raw prediction), with
   the confidence threshold of the decision rule as a red line.
2. DECISION RULE: the gesture being held and how many of the needed frames it has, or why
   nothing is sent.
3. COMMAND: the last command that was sent.
4. GESTURES: which gesture does what.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.classify import CLASSES
from src.decision import DecisionRule

PANEL_WIDTH = 330
MIN_HEIGHT = 480                       # the panel needs this much room; a smaller view is padded

FONT = cv2.FONT_HERSHEY_SIMPLEX
# Colours are BGR, as OpenCV expects.
WHITE = (255, 255, 255)
GRAY = (150, 150, 150)
GREEN = (0, 200, 0)
ORANGE = (0, 165, 255)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
BACKGROUND = (30, 30, 30)
BAR_BACKGROUND = (70, 70, 70)

COMMAND_TEXT = {
    "play_pause": "play / pause",
    "volume_up": "volume up",
    "volume_down": "volume down",
    "next": "next track",
    "previous": "previous track",
}

MARGIN = 12
LABEL_WIDTH = 100                      # room for the class name left of its bar
BAR_HEIGHT = 14
ROW = 22                               # height of one text or bar row


def rule_status(rule: DecisionRule) -> tuple[str, float]:
    """What the decision rule is doing, as a short text and a progress between 0 and 1."""
    settings = rule.settings
    label = rule.run_label
    if label is None:
        return "no confident gesture", 0.0
    if label not in settings.commands:
        return f"{label}: no command", 0.0
    if label == rule.locked_label:
        if label in settings.repeat_classes:
            return f"{label}: held, repeating", 1.0
        return f"{label}: sent, change gesture", 1.0
    held = min(rule.run_length, settings.min_frames)
    return f"holding {label} {held}/{settings.min_frames}", held / settings.min_frames


def draw_panel(height: int, probabilities: dict[str, float], rule: DecisionRule,
               last_command: str | None) -> np.ndarray:
    """The side panel as a BGR image of the given height (at least MIN_HEIGHT).

    probabilities: {class: probability} of the chosen hand; empty when no hand was found.
    last_command: the command to show in big letters, or None.
    """
    panel = np.full((max(height, MIN_HEIGHT), PANEL_WIDTH, 3), BACKGROUND, np.uint8)
    y = _draw_probabilities(panel, MARGIN + 16, probabilities, rule.settings.threshold)
    y = _draw_rule(panel, y + 12, rule)
    y = _draw_command(panel, y + 12, last_command)
    _draw_legend(panel, y + 12, rule.settings.commands)
    return panel


def draw_camera_info(view: np.ndarray, fps: float, frame_ms: float) -> None:
    """Frame rate and time per frame at the top of the camera view, the quit keys at the bottom."""
    _text(view, f"FPS {fps:.1f}   {frame_ms:.0f} ms/frame", 10, 25, WHITE, 0.6, 2)
    _text(view, "q / Esc to quit", 10, view.shape[0] - 10, WHITE, 0.5)


def side_by_side(view: np.ndarray, panel: np.ndarray) -> np.ndarray:
    """The camera view with the panel on its right; the shorter one is padded at the bottom."""
    height = max(view.shape[0], panel.shape[0])
    return np.hstack([_pad_to_height(view, height), _pad_to_height(panel, height)])


def _draw_probabilities(panel: np.ndarray, y: int, probabilities: dict[str, float],
                        threshold: float) -> int:
    """One bar per class; the most likely class is green when it passes the threshold."""
    _heading(panel, y, "THIS FRAME" if probabilities else "THIS FRAME: no hand")
    best = max(probabilities, key=probabilities.get) if probabilities else None
    bar_left = MARGIN + LABEL_WIDTH
    bar_width = PANEL_WIDTH - bar_left - MARGIN - 40          # leave room for the number
    for label in CLASSES:
        y += ROW
        p = probabilities.get(label, 0.0)
        if label == best:
            colour = GREEN if p >= threshold else ORANGE
        else:
            colour = GRAY
        _text(panel, label, MARGIN, y, WHITE if colour == GRAY else colour, 0.5)
        _bar(panel, bar_left, y, bar_width, p, colour)
        _text(panel, f"{p:.2f}", bar_left + bar_width + 6, y, WHITE, 0.45)
    # The threshold as a red line across all bars.
    x = bar_left + int(threshold * bar_width)
    cv2.line(panel, (x, y - len(CLASSES) * ROW), (x, y + 2), RED, 2)
    return y + ROW


def _draw_rule(panel: np.ndarray, y: int, rule: DecisionRule) -> int:
    """The status of the decision rule and a bar that fills while a gesture is held."""
    _heading(panel, y, f"DECISION RULE (>= {rule.settings.threshold:.2f}, "
                       f"{rule.settings.min_frames} frames)")
    text, progress = rule_status(rule)
    y += ROW
    _text(panel, text, MARGIN, y, WHITE, 0.55)
    y += ROW
    _bar(panel, MARGIN, y, PANEL_WIDTH - 2 * MARGIN, progress, GREEN if progress >= 1 else ORANGE)
    return y + ROW


def _draw_command(panel: np.ndarray, y: int, command: str | None) -> int:
    _heading(panel, y, "COMMAND")
    y += 34
    if command is not None:
        _text(panel, COMMAND_TEXT.get(command, command), MARGIN, y, YELLOW, 0.9, 2)
    return y + 16


def _draw_legend(panel: np.ndarray, y: int, commands: dict[str, str]) -> None:
    _heading(panel, y, "GESTURES")
    for label, command in commands.items():
        y += ROW - 2
        _text(panel, label, MARGIN, y, GRAY, 0.45)
        _text(panel, COMMAND_TEXT.get(command, command), MARGIN + LABEL_WIDTH, y, GRAY, 0.45)


def _bar(panel: np.ndarray, left: int, y: int, width: int, fraction: float, colour) -> None:
    """A horizontal bar on text line y, filled for `fraction` (0..1) of its width."""
    top = y - BAR_HEIGHT + 2
    cv2.rectangle(panel, (left, top), (left + width, top + BAR_HEIGHT), BAR_BACKGROUND, -1)
    filled = int(fraction * width)
    if filled > 0:
        cv2.rectangle(panel, (left, top), (left + filled, top + BAR_HEIGHT), colour, -1)


def _heading(panel: np.ndarray, y: int, text: str) -> None:
    _text(panel, text, MARGIN, y, YELLOW, 0.5)


def _text(image: np.ndarray, text: str, x: int, y: int, colour, scale: float,
          thickness: int = 1) -> None:
    cv2.putText(image, text, (x, y), FONT, scale, colour, thickness, cv2.LINE_AA)


def _pad_to_height(image: np.ndarray, height: int) -> np.ndarray:
    missing = height - image.shape[0]
    if missing <= 0:
        return image
    return np.vstack([image, np.zeros((missing, image.shape[1], 3), image.dtype)])
