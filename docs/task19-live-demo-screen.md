# Task 19: Live demo, screen part

Code: `src/live_view.py` (drawing), `scripts/gesture_control.py` (the live loop, task 16),
`src/gesture_model.py` (`GestureClassifier.probabilities`, `best_prediction`).
Tests: `tests/test_live_view.py`, `tests/test_gesture_control.py`, `tests/test_gesture_model.py`.

## 1. What is on the screen

```bash
python scripts/gesture_control.py --dry-run    # screen only, no keys pressed
python scripts/gesture_control.py              # screen + media keys
```

![Example screen](../results/task19_screen.png)

*Example screen. The picture is a still photo with probabilities filled in by hand; the
live program shows the real ones.*

**Left: the camera**, mirrored like a mirror. The hand that is classified (the highest one,
`pick_hand` of task 15) is drawn in green; any other hand in gray, so you can see which hand
the program is listening to. Top: frames per second and time per frame. Bottom: `q / Esc to quit`.

**Right: the panel**, one block per step of the pipeline:

| Block | Shows | Comes from |
| --- | --- | --- |
| THIS FRAME | The probability of each of the 6 classes for this frame (the **raw prediction**). The most likely class is green when it passes the threshold, orange when it does not. The red line is the threshold. "no hand" when nothing is detected. | `GestureClassifier.probabilities` |
| DECISION RULE | What the rule (task 15) is doing, and a bar that fills while a gesture is held: `holding palm 3/6`, `palm: sent, change gesture`, `like: held, repeating`, `no_gesture: no command`, `no confident gesture`. | `rule_status(rule)` |
| COMMAND | The last command sent, for 1 s. Not shown if the key press failed. | `rule.update`, `sender.send` |
| GESTURES | Which gesture does what. | `RuleSettings.commands` |

The two upper blocks show why the decision rule is needed: the bars can jump from frame to
frame, but a command is sent only when the same gesture stays above the red line for
`min_frames` frames. Changing `--threshold` or `--min-frames` moves the red line and the
number of frames in the heading.

## 2. Changes to the task 16 code

- `GestureClassifier.probabilities(features)` returns `{class: probability}`; `predict` now
  calls it and `best_prediction` (the most likely class), so label and confidence still come
  from `predict_proba` only.
- `step` returns a `FrameResult` (probabilities, raw prediction, command, chosen hand)
  instead of a tuple, so the screen gets everything of one frame in one object.
- `draw_hands` (`scripts/webcam_demo.py`) takes a `colour`, for the gray "other" hands.
- The old one-line status text (`draw_status`) is replaced by the panel.

## 3. Checks

- Unit tests draw the panel and the camera info on blank images and check the decision rule
  texts for each state (holding, sent, repeating, low confidence, no_gesture).
- `results/task19_screen.png` is drawn by the same functions as the live window.
