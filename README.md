# Gesture-Music-Control

Control your music with hand gestures in front of a webcam. Show an open palm and the song
pauses; show a thumbs-up and the volume goes up. No extra hardware: a laptop webcam is enough.

The program presses the keyboard's **media keys**, so it works with any player that listens to
them: YouTube Music in a browser, Spotify, Apple Music, Windows media apps.

| Gesture | | Command |
| --- | --- | --- |
| palm (open hand) | ✋ | play / pause |
| like (thumb up) | 👍 | volume up (repeats while held) |
| dislike (thumb down) | 👎 | volume down (repeats while held) |
| peace | ✌️ | next track |
| call (thumb and little finger out) | 🤙 | previous track |
| any other hand, or no hand | | nothing |

Left/right swipes were studied too (task 18) but are not used by the demo: they are less
reliable than the static gestures.

## How it works

```
webcam frame
  -> MediaPipe Hand Landmarker: 21 points per hand (up to 2 hands)
  -> pick the hand that is raised highest (the other one is usually resting)
  -> normalize: wrist at (0, 0), left hand mirrored, scaled by palm size
  -> RBF SVM: gesture label + confidence
  -> decision rule: same gesture, confident, for 6 frames in a row -> one command
  -> media key
```

- **Hand landmarks** come from MediaPipe (`src/landmarks.py`). Working on 21 points instead of
  raw pixels makes the classifier small and fast, and independent of background and lighting.
- **Normalization** (`src/normalize.py`) removes where the hand is in the frame, how big it is
  and whether it is a left or right hand.
- **The classifier** (`src/gesture_model.py`) is an RBF SVM trained on about 10,000 hands from
  the HaGRIDv2 dataset. It is right 96 % of the time on people it has never seen, and takes
  under 1 ms per hand. We compared six models and four feature sets to choose it (tasks 11–12).
- **The decision rule** (`src/decision.py`) stops flickering predictions from becoming
  commands: a gesture must be held for 6 frames with confidence ≥ 0.75, fires once per hold,
  and must be released before it fires again.

The trained model is committed (`models/gesture_svm.joblib`), so you can run the demo without
downloading any dataset.

## Requirements

- Python 3.12
- Git, or download the code as a ZIP from GitHub (Code > Download ZIP)
- Windows x64, or a Mac with Apple Silicon on macOS 15 or newer (mediapipe 1.2.3 has no
  Intel-Mac wheel, and the opencv-contrib 5.1.0.95 arm64 wheels need macOS 15+)
- A webcam

## Setup

**macOS**

```bash
git clone https://github.com/htmkhue39/Gesture-Music-Control.git
cd Gesture-Music-Control
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest                      # about 3 minutes; all pass, 1 is skipped without the dataset
```

**Windows (PowerShell)**: install Python 3.12 from https://www.python.org/downloads/ and tick
**"Add python.exe to PATH"**, then:

```powershell
git clone https://github.com/htmkhue39/Gesture-Music-Control.git
cd Gesture-Music-Control
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest                      # about 3 minutes; all pass, 1 is skipped without the dataset
```

If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
once, then activate again.

## Usage

1. Open your music player and start a song, for example https://music.youtube.com in Chrome,
   Edge or Safari. Keep **only one** player open: the media keys go to the player that played
   last.
2. Check that the camera and the model work, without pressing any key:

   ```bash
   python scripts/gesture_control.py --dry-run
   ```

   Show a gesture: the terminal prints `-> play_pause`, `-> next`, ...
3. Control the player for real:

   ```bash
   python scripts/gesture_control.py
   ```

![Live demo screen](results/task19_screen.png)

The window shows the camera with your hand (green: the hand being classified), and a panel
with what the program thinks: the probability of each gesture in this frame (the red line is
the confidence threshold), how long the gesture has been held, and the last command sent.
Press `q` or `Esc` to quit; a latency summary is printed at exit.

Tips: hold the gesture still for a moment (6 frames, about a quarter of a second), with the
palm side facing the camera. If both hands are in view, the higher one is used. To send the
same command twice, lower or relax your hand in between.

| Option | Default | Meaning |
| --- | --- | --- |
| `--dry-run` | off | Print the commands instead of pressing keys |
| `--camera N` | 0 | Camera index |
| `--threshold` | 0.75 | Minimum confidence for a frame to count |
| `--min-frames` | 6 | Frames in a row before a command fires |
| `--log CSV` | none | Save one row per frame (label, confidence, command, times); see task 22 below |
| `--model PATH` | `models/gesture_svm.joblib` | Another trained gesture model |
| `--hide-camera` | off | Show only the hand skeletons on black, no camera image (to record the demo without faces) |

More options, latency numbers and known limits: [docs/task16-live-control.md](docs/task16-live-control.md).

**First run on macOS:** allow your terminal (or VS Code) in System Settings > Privacy &
Security > **Accessibility** (to press keys) and > **Camera**, then restart it. Without the
Accessibility permission the keys are silently not pressed.

**Good to know:** the volume gestures change the computer's volume, not the slider inside the
player. On macOS, play/pause can open Apple Music if no other player is active.

## Troubleshooting

- **Wrong or black camera:** try `--camera 1`. On a Mac, a nearby iPhone can take camera 0 as
  Continuity Camera.
- **Camera busy:** close Teams, Zoom and anything else using the webcam.
- **Windows, camera blocked or "Camera stopped sending frames":** enable Settings > Privacy &
  security > Camera > Let desktop apps access your camera.
- **macOS, "not authorized to capture video":** give the terminal camera permission (see above).
- **Gestures are recognized but the player does not react:** check the Accessibility
  permission (macOS) and that only one music player is open.
- **Too many or too few commands:** raise `--threshold` (e.g. 0.8) or `--min-frames` (e.g. 8)
  to make it stricter, lower them to make it react faster. Task 24 suggests `--threshold 0.85`.
- **Never run `pip install opencv-python`.** It breaks `cv2`. If it was installed:
  ```bash
  pip uninstall -y opencv-python opencv-contrib-python
  pip install -r requirements.txt
  ```
- **`module 'mediapipe' has no attribute 'solutions'`:** that is old tutorial code. This
  mediapipe version has no `mp.solutions`; use `src/landmarks.py`.

## Project layout

```
src/        reusable code
  landmarks.py      HandDetector (MediaPipe Tasks API)
  normalize.py      landmark normalization
  features.py       fingertip distances        joint_angles.py   joint angles
  classify.py       classifier experiments     gesture_model.py  the live gesture model
  decision.py       decision rule, pick_hand   filters.py        moving average, low-pass, 1€
  media_keys.py     media key presses          filter_metrics.py jitter and delay
  live_view.py      the demo screen            swipe.py          swipe detector
  live_eval.py      false commands and delay from demo logs
  error_analysis.py confusions, wrong-hand landmarks, when MediaPipe loses the hand
  replay.py         replay of logs and video with other settings (tasks 24, 25)
scripts/    runnable scripts (gesture_control.py is the app; the rest build data and models)
models/     hand_landmarker.task (MediaPipe) and gesture_svm.joblib (our SVM)
results/    result tables and figures (task22_logs/: the live evaluation logs)
docs/       one document per task: method, sources, results
tests/      pytest tests
data/       datasets and extracted landmarks (not in git; made by the scripts below)
```

## Development

Everything below is only needed to rebuild the data or the model, to reproduce the results,
or to reuse the code.

### Hand landmarks in your own code

Run from the repo root:

```python
import cv2
from src.landmarks import HandDetector

frame = cv2.imread("tests/data/hand.jpg")  # BGR image (sample photo in the repo)
with HandDetector(num_hands=1) as detector:
    for hand in detector.detect(frame):
        print(hand.handedness, hand.score, hand.landmarks.shape)  # (21, 3)
```

For video, use `HandDetector(video=True)` and pass `timestamp_ms` to `detect`. `hand.landmarks`
are normalized image coordinates, `hand.world` are metres. Pass images as they are (not
mirrored): `hand.handedness` is then the person's real hand. A simple landmark viewer:
`python scripts/webcam_demo.py [--camera N] [--hands N]`.

### Data: HaGRIDv2 and IPN Hand subsets (tasks 5 and 6)

Everything goes into `data/`, which git ignores.

```bash
# 1. HaGRIDv2: only the chosen images are fetched from the remote zips (not 205 GB).
python scripts/download_hagrid_subset.py --per-class 50      # quick test first
python scripts/download_hagrid_subset.py                     # 1500 per class (~8-11 GB of traffic)
# -> data/hagrid/images/<class>/*.jpg, data/hagrid/manifest.csv
# no_gesture also gets the idle second hand from gesture images (source=idle_hand).

# 1b. IPN Hand video frames: Throw left (G05), Throw right (G06), non-gesture (D0X).
#     Needs gdown (pip install gdown); downloads 4.6 GB of video archives.
python scripts/download_ipn_subset.py --videos 2             # quick test first
python scripts/download_ipn_subset.py                        # all 200 videos
# -> data/ipn/images/<label>/<video>_<frame>.jpg, data/ipn/manifest.csv

# 2. Landmarks: one CSV row per hand (label, source, user_id, split, 21 landmarks in pixels + world).
python scripts/extract_landmarks.py --limit 50               # quick test first
python scripts/extract_landmarks.py
# -> data/landmarks_raw.csv, data/landmarks_raw_summary.csv
```

The download scripts can be stopped with Ctrl+C and restarted; finished images are skipped.
If the server refuses partial downloads, download `<class>.zip` with a browser and add
`--local-zip-dir <folder>`.

IPN Hand is CC BY 4.0 (cite Benitez-Garcia et al., ICPR 2020). HaGRIDv2 is under a variant of
CC BY-SA 4.0, see https://github.com/hukenovs/hagrid (cite Nuzhdin et al., 2024).

### Normalization (task 9)

```bash
python scripts/normalize_landmarks.py          # data/landmarks_raw.csv -> data/landmarks_norm.csv
python scripts/live_norm_check.py              # see the normalized hand live
```

Wrist moved to (0, 0), left hands mirrored, scaled by the palm size (wrist to middle-finger
MCP). Two coordinate sets: `ux*, uy*, uz*` (not rotated) and `nx*, ny*, nz*` (rotated so the
hand points up; the direction is kept in `angle`). Details: [docs/task9-normalization.md](docs/task9-normalization.md).

### Features (task 10)

```bash
python scripts/make_distance_features.py       # data/landmarks_norm.csv -> data/features_dist.csv
```

20 fingertip distances in palm-size units (`src/features.py`), plus 15 bend and 4 spread joint
angles (`src/joint_angles.py`). Details: [docs/task10-distance-features.md](docs/task10-distance-features.md).

### Classifiers (tasks 11, 12 and 17)

```bash
python scripts/train_classifiers.py --limit 1500      # quick test on a random 1500 hands (~2 min)
python scripts/train_classifiers.py                   # all HaGRID hands, 8 models x 4 feature sets (~50 min)
python scripts/train_classifiers.py --models knn svm_rbf --features ux geom
```

Models (`src/classify.py`): k-NN, Naive Bayes, decision tree (task 11), random forest, linear SVM, RBF SVM (task 12),
gradient boosting, a small neural network (task 17),
each tuned with an inner grid search and scored with 5-fold cross-validation split by person.
Feature sets: `ux`, `nx`, `nx_angle` (normalized coordinates) and `geom` (distances + joint angles + hand angle).
Output: `results/` (`summary.csv`, `per_class.csv`, confusion matrices as PNG and CSV, `accuracy_grid.png`)
and `data/predictions_task11-12.csv` (out-of-fold predictions, for the error analysis).
Best: RBF SVM on `ux` (0.961); gradient boosting and the network reach 0.960.
Details and results: `docs/task11-12-classifiers.md`, `docs/task17-extra-classifiers.md`.

### Landmark sequences and filters (task 13)

```bash
python scripts/extract_sequences.py --videos 2   # quick test
python scripts/extract_sequences.py              # all IPN clips -> data/sequences/raw/
python scripts/filter_sequences.py               # moving average, low-pass, 1€ -> data/sequences/filtered/
```

The filters (`src/filters.py`) are causal and work frame by frame, so they can run live.
Details: [docs/task13-landmark-sequences.md](docs/task13-landmark-sequences.md).

### The 1€ filter, jitter and delay (task 14)

```bash
python scripts/jitter_delay_study.py --limit 150   # quick test on 150 clips (~15 s)
python scripts/jitter_delay_study.py               # all clips, 67 filter settings (~2.5 min)
```

`OneEuro` (`src/filters.py`) is a low-pass whose cutoff grows with the speed (Casiez et al.,
2012): smooth when the hand is still, quick when it moves. `src/filter_metrics.py` measures
**jitter** (how far a landmark jumps per frame while the hand is still) and **delay** (how late
it follows fast moves) on the IPN clips. Chosen: `OneEuro(**ONE_EURO_PX)` (min_cutoff 1 Hz,
beta 0.03 per pixel). Against the 5-frame moving average at the wrist: 0.21 instead of
0.26 px/frame of jitter, and 18 ms instead of 64 ms of delay.

```python
from src.filters import ONE_EURO_PX, OneEuro
smooth = OneEuro(**ONE_EURO_PX)    # beta is per pixel: for 0..1 coordinates use 0.03 * image width
y = smooth(landmarks_px, t_ms)     # needs the frame time; smooth.reset() when the hand is lost
```

Details: [docs/task14-jitter-delay.md](docs/task14-jitter-delay.md).

### Decision rule (task 15)

```python
from src.decision import Prediction, to_commands
to_commands([Prediction("palm", 0.9)] * 8)   # -> [(5, "play_pause")]
```

All values are settings (`RuleSettings`). The research behind them:
`python scripts/confidence_study.py`, details in [docs/task15-decision-rule.md](docs/task15-decision-rule.md).

### Final model and live control (task 16)

```bash
python scripts/train_final_model.py   # retrain models/gesture_svm.joblib on all HaGRID hands (~5 s)
```

Details: [docs/task16-live-control.md](docs/task16-live-control.md). The screen (side panel
with the raw prediction and the decision rule): [docs/task19-live-demo-screen.md](docs/task19-live-demo-screen.md).

### Swipe detector (task 18)

Needs `data/sequences/` from task 13.

```bash
python scripts/swipe_study.py --limit 300   # quick test on 300 random clips (~1 min)
python scripts/swipe_study.py               # all IPN clips: 3 landmarks x 4 filters x 88 settings (~5 min)
```

`src/swipe.py` fires `swipe_left` / `swipe_right` (the person's left/right, camera not mirrored) when a landmark moves sideways
faster than a threshold, in palm sizes per second, for a few frames. A cooldown stops the hand's way back from firing the opposite swipe.

```python
from src.swipe import SwipeDetector
detector = SwipeDetector()                     # middle fingertip, low-pass 1/3, 10 palm sizes/s, 2 frames
event = detector.update(landmarks_px, t_ms)    # (21, 3) in pixels, or None when no hand
```

On the IPN test people the detector finds 42 % of the throws, with 1 % wrong direction and 0.3 false swipes per minute.
IPN throws are hand flicks, so the fingertip works and the wrist (as in the plan) does not; the filter choice hardly matters.
Swipes therefore stay an extra: next/previous keep their static gestures.
Output: `results/task18_swipe_*.csv/png` and `data/predictions_task18.csv`. Details: `docs/task18-swipe-detector.md`.

### Live evaluation (task 22)

```bash
python scripts/gesture_control.py --dry-run --log results/task22_logs/linh_normal_typing.csv
python scripts/live_eval.py        # false commands per minute and delay, from all logs
```

Record normal computer use and deliberate gestures with the demo's `--log`, then analyse the
logs: false commands per minute, the share of gestures that fired the right command, and the
delay from gesture to command. Protocol and file names: [docs/task22-live-evaluation.md](docs/task22-live-evaluation.md).

Result (three people, 30.5 minutes of normal use, 150 gestures): 0.36 false commands per
minute, almost all play/pause from an open hand; 150 of 150 gestures fired the right command;
median delay 234 ms (185 ms at 30 fps, 360 ms with a 15 fps camera).

### Final figures and error analysis (task 26)

```bash
python scripts/error_analysis.py                # ~2 min; needs data/
python scripts/error_analysis.py --only-live    # only the live figures, from results/task22_*
```

Writes `results/task26_*.csv` and `.png`: the confusions of the final model, the hands that
MediaPipe finds against hand size and brightness, the hand speed before a loss in IPN video,
and the live figures (false commands, delay, replay trade-off). Figure list for the report and
error notes: [docs/task26-figures-errors.md](docs/task26-figures-errors.md).

300 of the 10,111 HaGRID hands (3 %) carry the landmarks of another hand: when MediaPipe
finds no hand in the crop, `extract_landmarks.py` takes the best hand of the whole image.
Without them the final model is 98.9 % right instead of 96.1 %; the model itself barely
changes when retrained without them.

### Settings, frame rate and features (tasks 24 and 25)

```bash
python scripts/settings_study.py                  # threshold, frames, smoothing (~2 min; needs data/)
python scripts/settings_study.py --no-ipn         # only our live logs, no data/ needed
python scripts/rate_feature_study.py              # frame rate, feature sets (~2 min; needs data/)
python scripts/rate_feature_study.py --only-live  # only the frame rate on our logs
```

Replays the live logs and 114 minutes of IPN non-gesture video with other settings
(`src/replay.py`). A threshold of 0.85 instead of 0.75 cuts the false commands (0.36 to 0.13 per
minute in our logs, 1.87 to 1.19 on IPN) with the same median delay, for 2 missed gestures in
150. On a 15 fps camera, `--min-frames 3` brings the delay back to that of a 30 fps camera.
Details: [docs/task24-smoothing-threshold.md](docs/task24-smoothing-threshold.md),
[docs/task25-frame-rate-features.md](docs/task25-frame-rate-features.md).
