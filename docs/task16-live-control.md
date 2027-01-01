# Task 16: Live control of the music player

Code: `src/gesture_model.py`, `src/media_keys.py`, `scripts/train_final_model.py`,
`scripts/gesture_control.py`. Tests: `tests/test_gesture_model.py`, `tests/test_media_keys.py`,
`tests/test_gesture_control.py`.

## 1. What it does

```
webcam frame -> MediaPipe (up to 2 hands) -> pick_hand (highest wrist, task 15)
             -> ux features -> RBF SVM: label + confidence
             -> DecisionRule (task 15) -> media key
```

| Gesture | Command | Media key |
| --- | --- | --- |
| palm | play_pause | play/pause |
| like | volume_up | volume up (repeats while held) |
| dislike | volume_down | volume down (repeats while held) |
| peace | next | next track |
| call | previous | previous track |
| no_gesture, no hand | nothing | |

The keys are the same as the media keys of a keyboard, so the player that is playing reacts:
YouTube Music in Chrome, Edge or Safari, Spotify, Apple Music, Windows media apps. Volume keys
change the computer's volume, not the slider inside the player.

## 2. How to run

```bash
python scripts/gesture_control.py --dry-run          # print the commands, press no keys
python scripts/gesture_control.py                    # press the media keys
python scripts/gesture_control.py --log recordings/session1.csv   # also log every frame
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--dry-run` | off | Print `-> command` instead of pressing keys |
| `--camera N` | 0 | Camera index |
| `--model PATH` | `models/gesture_svm.joblib` | Gesture model |
| `--threshold` | 0.75 | Minimum confidence for a frame to count (task 15) |
| `--min-frames` | 6 | Frames in a row before a command (task 15) |
| `--log CSV` | none | One row per frame: `frame,time_ms,label,confidence,command,capture_ms` (analysed by `scripts/live_eval.py`, task 22) |
| `--hide-camera` | off | Black background instead of the camera image, only the hand skeletons (task 27, backup video without faces) |

The window shows the camera with the chosen hand and a side panel with the probability of
every class, the state of the decision rule and the last command (task 19,
`docs/task19-live-demo-screen.md`). `q` or Esc quits;
the latency summary (median and 95th percentile of detection, classification and the whole
frame) is printed at exit.

Tips for the demo:

- **macOS:** the first time, allow your terminal (or IDE) in System Settings > Privacy &
  Security > Accessibility, then restart it. Without it, keys are silently not pressed; the
  program prints this hint at start-up and when a key press fails.
- **No camera frames:** the program waits 2 s for a frame, then stops with a hint. Allow your
  terminal (or IDE) in System Settings > Privacy & Security > Camera, close other apps that
  use the camera, or try `--camera 1` (an iPhone nearby can take camera 0 as Continuity
  Camera).
- **YouTube Music:** open https://music.youtube.com in Chrome, Edge or Safari, start a song,
  then run the program. Check with `--dry-run` first that the gestures are recognized, then
  run without it. Tested live on macOS with YouTube Music in a browser.
- Keep **one** music player open. With YouTube Music and Spotify both open, the system sends
  the key to the one that played last; on macOS, play/pause can open Apple Music if no other
  player is active.

## 3. The model

`scripts/train_final_model.py` trains the model chosen in tasks 11–12 on all 10,111 HaGRID
hands (sources `class` and `idle_hand`, 6 classes) and saves it to `models/gesture_svm.joblib`
(0.5 MB, about 5 s on a laptop CPU; no GPU needed):

- features: `ux`, the x, y of the 21 landmarks normalized as in task 9 without rotation
  (42 numbers);
- `StandardScaler` + `SVC(kernel="rbf", C=10, gamma="scale", probability=True)`;
- label = the class with the highest `predict_proba`, confidence = that probability. `predict`
  is not used because it can disagree with `predict_proba` (task 15 docs, Sec. 1). The
  scikit-learn 1.9 `FutureWarning` about `probability=True` is silenced on purpose.

Accuracy on people not seen in training is 0.96 (tasks 11–12). The training accuracy printed by
the script (0.968) is only a sanity check.

The model file is committed because `data/` is not in git: a teammate can run the demo without
the dataset. The file stores the class list and the feature names; a file trained on other
features or classes is refused when loading.

**Live features = training features.** The live hand goes through the same steps as the
training table: MediaPipe's 0–1 coordinates are turned into pixels (x·width, y·height,
z·width, as `scripts/extract_landmarks.py` stores them), then `normalize_hand(rotate=False)`
mirrors a left hand and scales by the palm size. `test_hand_features_match_training_table`
checks this against `data/landmarks_norm.csv`.

## 4. Checks and numbers

- Whole pipeline on whole HaGRID photos (no crop around the hand, as from a webcam):
  40 random photos per class, 0.933 correct (palm 39/40, peace 39, no_gesture 39, dislike 38,
  call 35, like 34). Most misses are photos where MediaPipe does not find the small hand in
  the full image. These photos were part of the training set, so this checks the pipeline,
  not the accuracy.
- Classification of one hand (features + SVM): 0.4 ms median on a laptop CPU. MediaPipe's
  detection takes most of the frame time; the webcam numbers are printed by the program at exit.

## 5. Known limits

- **Training and live landmarks are made differently.** Training: MediaPipe in image mode on
  tight crops around the hand. Live: video mode on the whole frame. Normalization removes
  position and scale, so the gap should be small, but live accuracy may be lower than 0.96.
  Record sessions with `--log` to measure it and to tune `--threshold` / `--min-frames`
  (replay a log with `src.decision.to_commands`).
- A replayed log does not apply the camera-gap rule of the live loop (`docs/task15-decision-rule.md`,
  Sec. 5), so it can differ from the live commands right after a gap of more than 0.5 s. The logs
  of task 22 have two such gaps, both in `linh_normal_typing.csv`, which has no command.
- No feedback from the player: the program does not know whether music is playing. The window
  hides a command if the key press raised an error, but macOS can drop a key silently when the
  Accessibility permission is missing. The log keeps every decision of the rule.
- Swipe gestures (throw left / right) are not handled here (task 18).
