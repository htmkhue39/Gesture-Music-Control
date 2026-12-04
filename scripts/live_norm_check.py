"""Live check of the task 9 normalization with the webcam.

Usage (venv activated, repo root):
    python scripts/live_norm_check.py            # --camera 1 if the wrong camera opens

Three panels:
  1. the webcam image (mirrored for display only), with the 21 landmarks;
  2. "ux" = NOT rotated (wrist at the black dot, size 1): the direction of the hand is kept,
     so thumb up / down / left / right look different;
  3. "nx" = rotated upright (middle MCP on the grey dot): the direction is removed,
     so thumb up / down / left / right look the SAME; only `angle` differs.
Move the hand or bring it closer: panels 2 and 3 should barely change.
Turn the hand: panel 2 turns with it, panel 3 stays upright.
Panels 2 and 3 are drawn mirrored, like the webcam view. Left hands are drawn as right hands.
Press q or Esc to quit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.landmarks import HandDetector
from src.normalize import normalize_hand

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
         (17, 18), (18, 19), (19, 20)]
THUMB = {1, 2, 3, 4}
PANEL = 360
SCALE = PANEL / 6.0                     # 1 palm size in pixels on the panel


def draw_hand(out: np.ndarray, title: str, lines: list[str], rotated: bool) -> np.ndarray:
    panel = np.full((PANEL, PANEL, 3), 255, np.uint8)
    cx = PANEL // 2
    cy = int(PANEL * 0.72) if rotated else PANEL // 2        # unrotated hand can point anywhere
    cv2.line(panel, (cx, 0), (cx, PANEL), (225, 225, 225), 1)
    cv2.line(panel, (0, cy), (PANEL, cy), (225, 225, 225), 1)
    if rotated:
        cv2.circle(panel, (cx, int(cy - SCALE)), 5, (190, 190, 190), -1)   # where landmark 9 must be
    pts = [(int(cx - x * SCALE), int(cy + y * SCALE)) for x, y in out[:, :2]]   # -x: mirrored view
    for a, b in BONES:
        thumb = a in THUMB or b in THUMB
        cv2.line(panel, pts[a], pts[b], (200, 60, 0) if thumb else (0, 140, 255), 3 if thumb else 2)
    cv2.circle(panel, pts[4], 7, (200, 60, 0), -1)                        # thumb tip
    cv2.circle(panel, pts[0], 6, (0, 0, 0), -1)                           # wrist
    cv2.putText(panel, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    for i, t in enumerate(lines):
        cv2.putText(panel, t, (10, 46 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1)
    return panel


def blank(title: str, text: str) -> np.ndarray:
    panel = np.full((PANEL, PANEL, 3), 255, np.uint8)
    cv2.putText(panel, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(panel, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
    return panel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("Cannot open the camera (try --camera 1, or allow camera access for your terminal).")
    fails = 0
    with HandDetector(num_hands=1) as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                fails += 1                                  # cameras often drop the first frames
                if fails >= 60:
                    print("Camera stopped sending frames. Close other apps using it, or try --camera 1.")
                    break
                cv2.waitKey(30)
                continue
            fails = 0
            h, w = frame.shape[:2]
            hands = det.detect(frame)                       # raw frame: real handedness
            view = cv2.flip(frame, 1)                       # mirror for display only
            if hands:
                hand = hands[0]
                lm = hand.landmarks.astype(np.float64).copy()
                lm[:, 0] *= w
                lm[:, 1] *= h                               # to pixels (normalize needs square units)
                up, info = normalize_hand(lm, hand.handedness, rotate=False)
                rot, _ = normalize_hand(lm, hand.handedness, rotate=True)
                for p in lm[:, :2]:
                    cv2.circle(view, (int(w - p[0]), int(p[1])), 3, (0, 255, 0), -1)
                p_u = draw_hand(up, "ux: not rotated", [
                    f"{hand.handedness} hand, palm {info['palm_size']:.0f} px",
                    f"thumb tip ({up[4, 0]:+.2f}, {up[4, 1]:+.2f})"], rotated=False)
                p_n = draw_hand(rot, "nx: rotated upright", [
                    f"angle {np.degrees(info['angle']):+.0f} deg",
                    f"thumb tip ({rot[4, 0]:+.2f}, {rot[4, 1]:+.2f})"], rotated=True)
            else:
                p_u, p_n = blank("ux: not rotated", "no hand"), blank("nx: rotated upright", "no hand")
            view = cv2.resize(view, (int(w * PANEL / h), PANEL))
            cv2.imshow("task 9 live check (q to quit)", np.hstack([view, p_u, p_n]))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
