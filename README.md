# Gesture-Music-Control

A project that controls music with hand gestures seen by a webcam. This repo contains the shared setup: a pinned Python environment, a reusable hand-landmark detector (`src/landmarks.py`, built on the MediaPipe Tasks API), a webcam demo and tests.

## Requirements

- We use Python 3.12 (the environment is built and tested on it)
- Windows x64, or a Mac with Apple Silicon on macOS 15 or newer (mediapipe 1.2.3 has no Intel-Mac wheel, and the opencv-contrib 5.1.0.95 arm64 wheels need macOS 15+)
- A webcam
- git

## Setup on Windows (PowerShell)

1. Install Python 3.12 from https://www.python.org/downloads/ and tick **"Add python.exe to PATH"** in the installer.
2. Clone and create a virtual environment:

```powershell
git clone https://github.com/htmkhue39/Gesture-Music-Control.git
cd Gesture-Music-Control
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activate script, run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

3. Install the dependencies and run the tests:

```powershell
pip install -r requirements.txt
pytest
```

All tests should pass.

## Setup on macOS

```bash
git clone https://github.com/htmkhue39/Gesture-Music-Control.git
cd Gesture-Music-Control
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

All tests should pass.

## Run the demo

With the virtual environment activated:

```bash
python scripts/webcam_demo.py
python scripts/webcam_demo.py --camera 1 --hands 2
```

`--camera N` picks the camera (default 0), `--hands N` the maximum number of hands (default 1). Press `q` or `Esc` (or close the window) to quit.

## Check your setup (teammates)

Post in the group chat: a screenshot of the demo showing **your hand only (no face)**, and the output of `pytest`.

## Troubleshooting

- **Wrong or black camera:** try `python scripts/webcam_demo.py --camera 1`.
- **Camera busy:** close Teams, Zoom and anything else using the webcam.
- **Windows, camera blocked or "Camera stopped sending frames":** enable Settings > Privacy & security > Camera > Let desktop apps access your camera.
- **macOS, "not authorized to capture video":** Terminal or VS Code has no camera permission. Open System Settings -> Privacy & Security -> Camera, enable the app, then restart it.
- **Windows, `py -3.12` not found:** install Python 3.12 (see Setup).
- **Never run `pip install opencv-python`.** It breaks `cv2`. If it was installed:
  ```bash
  pip uninstall -y opencv-python opencv-contrib-python
  pip install -r requirements.txt
  ```
- **`AttributeError: module 'mediapipe' has no attribute 'solutions'` (or a `ModuleNotFoundError` about `mediapipe.solutions`):** that is old tutorial code. This mediapipe version has no `mp.solutions`; use `src/landmarks.py`.

## Using the landmarks in your own code

Run from the repo root (the image path is relative to it):

```python
import cv2
from src.landmarks import HandDetector

frame = cv2.imread("tests/data/hand.jpg")  # BGR image (sample photo in the repo)
with HandDetector(num_hands=1) as detector:
    for hand in detector.detect(frame):
        print(hand.handedness, hand.score, hand.landmarks.shape)  # (21, 3)
```

For video, use `HandDetector(video=True)` and pass `timestamp_ms` to `detect`. `hand.landmarks` are normalized image coordinates, `hand.world` are metres. Pass images as they are (not mirrored): `hand.handedness` is then the person's real hand. Flipping an image before `detect` swaps Left/Right. The demo mirrors only what it shows on screen.

## Data: HaGRIDv2 subset and landmarks (tasks 5 and 6)

Gestures (task 4): palm = play/pause, like = volume up, dislike = volume down, peace = next, call = previous, plus no_gesture.
Everything goes into `data/`, which git ignores.

```bash
# 1. Download a subset: only the chosen images are fetched from the remote zips (not 205 GB).
python scripts/download_hagrid_subset.py --per-class 50      # quick test first
python scripts/download_hagrid_subset.py                     # 1500 per class (~8-11 GB of traffic)
python scripts/download_hagrid_subset.py --classes palm like dislike peace call no_gesture stop rock ok   # with backups
# -> data/hagrid/images/<class>/*.jpg, data/hagrid/manifest.csv, data/hagrid/download_summary.csv
# no_gesture also gets the idle second hand from gesture images (source=idle_hand), 300 per class.

# 1b. IPN Hand video frames: Throw left (G05) -> throw_left, Throw right (G06) -> throw_right,
#     non-gesture (D0X) -> no_gesture. Downloads the 5 video archives (4.6 GB) from the official
#     Google Drive with gdown (pip install gdown), then saves only the frames of those segments.
python scripts/download_ipn_subset.py --videos 2             # quick test first
python scripts/download_ipn_subset.py                        # all 200 videos (every 3rd D0X frame)
# -> data/ipn/images/<label>/<video>_<frame>.jpg, data/ipn/manifest.csv, data/ipn/download_summary.csv
#    person = first two parts of the video name (e.g. 1CM1_1): 50 people x 4 videos.

# 2. Landmarks: one CSV row per hand sample (label, source, user_id, split, 21 landmarks in pixels + world landmarks).
#    Reads data/hagrid/manifest.csv and data/ipn/manifest.csv (whichever exist).
python scripts/extract_landmarks.py --limit 50               # quick test first
python scripts/extract_landmarks.py                          # all samples
# -> data/landmarks_raw.csv and data/landmarks_raw_summary.csv
#    (hand-found rate per class, and hagrid_diff = how close our landmarks are to HaGRID's own)
```

IPN Hand is CC BY 4.0 (cite Benitez-Garcia et al., ICPR 2020). HaGRIDv2 is CC BY-SA 4.0-like (cite Nuzhdin et al., 2024).

Both scripts can be stopped with Ctrl+C and restarted; finished images are skipped.
If the server refuses partial downloads, download `<class>.zip` with a browser and add `--local-zip-dir <folder>`.

## Normalization (task 9)

```bash
python scripts/normalize_landmarks.py          # data/landmarks_raw.csv -> data/landmarks_norm.csv
```

Each detected hand (`src/normalize.py`): wrist moved to (0, 0), left hands mirrored to look like right hands,
scaled by the palm size (wrist to middle-finger MCP). Two coordinate sets are written:
`ux0, uy0, uz0, ..., uz20` (not rotated: the direction of the hand is kept) and
`nx0, ny0, nz0, ..., nz20` (also rotated so the middle MCP sits at (0, -1); the direction is then only in `angle`).
Other columns: the meta columns, `palm_size`, `angle` (radians, 0 = fingers up, plus `angle_sin`, `angle_cos`).
Rows without a hand are dropped. In code: `normalize_hand(landmarks, handedness, rotate=...)` for one hand,
`normalize_batch` for many. Details and sources: `docs/task9-normalization.md`.
Live check with the webcam: `python scripts/live_norm_check.py`.

## Fingertip-distance features (task 10)

```bash
python scripts/make_distance_features.py       # data/landmarks_norm.csv -> data/features_dist.csv
```

20 distances per hand in palm-size units (`src/features.py`): 10 fingertip pairs (`tt_*`), 5 fingertip to wrist (`tw_*`),
5 fingertip to the base of the finger (`tb_*`). The table also carries `palm_size`, `angle_sin`, `angle_cos`:
distances cannot see the direction of the hand (thumb up vs down), so use them together with the angle.
Details and first results: `docs/task10-distance-features.md`.

## Classifiers (tasks 11, 12 and 17)

```bash
python scripts/train_classifiers.py --limit 1500      # quick test on a random 1500 hands (~2 min)
python scripts/train_classifiers.py                   # all HaGRID hands, 8 models x 4 feature sets (~50 min)
python scripts/train_classifiers.py --models knn svm_rbf --features ux geom
```

Joint angles (`src/joint_angles.py`): 15 bend angles (3 joints per finger) and 4 spread angles between neighbouring fingers, in 3-D.
Models (`src/classify.py`): k-NN, Naive Bayes, decision tree (task 11), random forest, linear SVM, RBF SVM (task 12),
gradient boosting, a small neural network (task 17),
each tuned with an inner grid search and scored with 5-fold cross-validation split by person.
Feature sets: `ux`, `nx`, `nx_angle` (normalized coordinates) and `geom` (distances + joint angles + hand angle).
Output: `results/` (`summary.csv`, `per_class.csv`, confusion matrices as PNG and CSV, `accuracy_grid.png`)
and `data/predictions_task11-12.csv` (out-of-fold predictions, for the error analysis).
Best: RBF SVM on `ux` (0.961); gradient boosting and the network reach 0.960.
Details and results: `docs/task11-12-classifiers.md`, `docs/task17-extra-classifiers.md`.

## Landmark sequences and filters (task 13)

Needs the IPN archives and annotations from `download_ipn_subset.py` (step 1b above).

```bash
python scripts/extract_sequences.py --videos 2   # quick test: 2 videos, 14 clips
python scripts/extract_sequences.py              # all IPN throw_left / throw_right / no_gesture clips
python scripts/filter_sequences.py               # moving average (5 frames) and low-pass (alpha 1/3)
```

Each IPN segment becomes one clip: every frame (plus 15 frames before and after) goes through a video-mode `HandDetector`, giving `data/sequences/raw/<clip_id>.npz` (landmarks in pixels per frame, NaN without a hand) and the index `data/sequences/clips.csv`. The videos are unpacked once to `data/ipn/videos/` (~4.8 GB).
`filter_sequences.py` writes `data/sequences/filtered/<clip_id>.npz` (`lm`, `lm_ma`, `lm_lp`, and the 1€ output `lm_oe` from task 14), `results/task13_sequences_summary.csv` and `results/task13_wrist_example.png`.

The filters (`src/filters.py`) are causal and work frame by frame, so the live demo can use them too:

```python
from src.filters import MovingAverage, LowPass, filter_sequence
smooth = LowPass(alpha=1/3)
y = smooth(hand.landmarks)                       # live, one frame at a time
y_all = filter_sequence(z["lm"], MovingAverage(5))   # a whole clip; NaN frames reset the filter
```

Details (file format, filter formulas and their lag): `docs/task13-landmark-sequences.md`.

## The 1€ filter, jitter and delay (task 14)

Needs `data/sequences/` from task 13.

```bash
python scripts/jitter_delay_study.py --limit 150   # quick test on 150 clips (~15 s)
python scripts/jitter_delay_study.py               # all clips, 67 filter settings (~2.5 min with 7 workers)
python scripts/filter_sequences.py                 # rerun: adds lm_oe (1€ filter) to the filtered clips
```

`OneEuro` in `src/filters.py` is a low-pass whose cutoff grows with the speed (Casiez et al., 2012): smooth when the hand is still, quick when it moves. `src/filter_metrics.py` measures every filter on the IPN clips against zero-phase references (the clips have no ground truth): **jitter** = how far a landmark jumps from frame to frame while the hand is still, **slow-move jitter** = the same while it moves slowly, **delay** = how late it follows fast moves.
Output: `results/task14_jitter_delay.csv`, `task14_same_jitter.csv`, `task14_jitter_delay.png`, `task14_example.png`.

Chosen: `OneEuro(min_cutoff=1, beta=0.03)` (`ONE_EURO_PX`, for pixel coordinates). Against the 5-frame moving average at the wrist: 0.21 instead of 0.26 px/frame of jitter when still, about the same during slow moves, and 18 ms instead of 64 ms of delay on fast moves.

```python
from src.filters import ONE_EURO_PX, OneEuro
smooth = OneEuro(**ONE_EURO_PX)              # beta is per pixel: for 0..1 coordinates use 0.03 * image width
y = smooth(landmarks_px, t_ms)               # needs the frame time; smooth.reset() when the hand is lost
```

Details (formulas, how jitter and delay are measured, why this setting, limits): `docs/task14-jitter-delay.md`.

## Decision rule (task 15)

`src/decision.py` turns per-frame predictions into music commands: a gesture fires only after 6 frames in a row
with confidence >= 0.75, fires once per hold (volume gestures repeat while held), and must be released for 3 frames
before it can fire again. All values are settings (`RuleSettings`). `pick_hand` chooses the hand with the highest wrist.

```python
from src.decision import Prediction, to_commands
to_commands([Prediction("palm", 0.9)] * 8)   # -> [(5, "play_pause")]
```

Research behind the values (confidence sources, thresholds, idle hands): `python scripts/confidence_study.py`,
details in `docs/task15-decision-rule.md`.

## Swipe detector (task 18)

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

## Project layout

- `src/` - reusable code (`landmarks.py`: `HandDetector`, `normalize.py`: landmark normalization, `features.py`: distance features, `joint_angles.py`: joint angles, `classify.py`: classifier experiments, `decision.py`: decision rule, `filters.py`: moving average, low-pass and 1€ filters, `filter_metrics.py`: jitter and delay, `swipe.py`: swipe detector)
- `scripts/` - runnable scripts (`webcam_demo.py`, data download, `extract_landmarks.py`, `normalize_landmarks.py`, `make_distance_features.py`, `live_norm_check.py`, `train_classifiers.py`, `confidence_study.py`, `extract_sequences.py`, `filter_sequences.py`, `jitter_delay_study.py`, `swipe_study.py`)
- `results/` - result tables and figures (committed, small)
- `models/` - MediaPipe model file `hand_landmarker.task` (committed)
- `tests/` - pytest tests
- `docs/` - project documents
- `requirements.txt` - pinned dependencies
