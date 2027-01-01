# Task 15: Decision rule

> Send a command only if the same class is predicted over several frames in a row, above a
> confidence threshold. Keep the number of frames and the threshold as settings.
> End: a function that turns a stream of predictions into commands.

Code: `src/decision.py`. Tests: `tests/test_decision.py`. Research script:
`scripts/confidence_study.py` (tables of Sections 1–3, written to `results/task15_*.csv`).

```bash
python scripts/confidence_study.py --limit 1500   # quick check (~1 min)
python scripts/confidence_study.py                # full run (~5 min on a laptop CPU)
```

Gesture → command mapping (task 4, README): palm = play/pause, like = volume up,
dislike = volume down, peace = next, call = previous, no_gesture = nothing.

## 1. Where the confidence comes from

Setup: the HaGRID part of the landmark table (10,111 hands from 7,541 people: 7,304 gesture
hands, 1,327 idle second hands, 1,480 hands of the no_gesture class), `ux` features, fixed hyperparameters from task 12 (RBF SVM C = 10,
γ = scale), out-of-fold probabilities from `StratifiedGroupKFold` (5 folds, groups = person).
ECE = expected calibration error with 15 bins (lower is better). "Single" = one
`predict_proba` call on one hand, as in the live demo.

| Confidence source | Accuracy | ECE | Log loss | Single hand | `predict` ≠ argmax |
| --- | --- | --- | --- | --- | --- |
| `SVC(probability=True)` (libsvm Platt scaling) | 0.961 | **0.005** | **0.173** | 0.26 ms | 30 |
| `CalibratedClassifierCV(SVC(), method="sigmoid", ensemble=False)` | 0.962 | 0.030 | 0.246 | 0.89 ms | 0 |
| Random forest, 300 trees, `n_jobs=1` | 0.957 | 0.027 | 0.256 | 10.3 ms | 0 |
| k-NN, k = 15, distance weights | 0.955 | 0.027 | 0.668 | 0.94 ms | 0 |

Findings:

1. **`SVC(probability=True)` gives the best-calibrated and fastest confidence.** It is
   deprecated in scikit-learn 1.9 and will be removed in 1.11. The project pins 1.9.1, so it
   works, but it raises a `FutureWarning`.
2. **`predict` and `predict_proba` can disagree** with `probability=True` (scikit-learn docs;
   30 of 10,111 hands here). The rule must take the label as the argmax of `predict_proba`,
   so that the label and its confidence always match.
3. **The replacement scikit-learn recommends is not usable for a threshold.** With
   `CalibratedClassifierCV(SVC(), ensemble=False)` almost every confidence sits just below
   0.95: a threshold of 0.9 keeps 98 % of the gestures and 0.95 keeps 0.2 %. The probabilities
   are calibrated on average but carry almost no ranking information.
4. Random forest and k-NN give usable but less sharp confidences. Random forest is also slow
   for one hand at a time (10.3 ms with 300 trees).

## 2. What a threshold buys

Out-of-fold, per hand. "Right" and "wrong" are shares of the 7,304 gesture hands; the last
two columns are shares of the 1,327 idle second hands and of the 1,480 no_gesture-class
hands that are predicted as a gesture.

`SVC(probability=True)`:

| Threshold | Gesture right and accepted | Gesture wrong and accepted | Idle hands that fire | no_gesture-class hands that fire |
| --- | --- | --- | --- | --- |
| 0 | 0.982 | 0.0025 | 0.186 | 0.011 |
| 0.5 | 0.981 | 0.0019 | 0.185 | 0.010 |
| 0.6 | 0.979 | 0.0018 | 0.183 | 0.006 |
| 0.7 | 0.976 | 0.0010 | 0.180 | 0.004 |
| 0.8 | 0.967 | 0.0008 | 0.177 | 0.003 |
| 0.9 | 0.941 | 0.0003 | 0.170 | 0.003 |
| 0.95 | 0.836 | 0.0000 | 0.150 | 0.002 |

Random forest, for comparison: at 0.7, 0.953 / 0.0005 / 0.173 / 0.004; at 0.8,
0.925 / 0.0000 / 0.163 / 0.002.

Findings:

1. **A threshold of 0.7–0.8 removes most wrong-gesture errors** (0.25 % → 0.08–0.10 %)
   and keeps 97–98 % of the correct gestures.
2. **A threshold does not stop idle hands.** The idle hands that the model gets wrong, it
   gets wrong with high confidence: 18.6 % fire at threshold 0, still 17.0 % at 0.9.
3. **The no_gesture class itself is not the problem.** Only 1.1 % of those hands are
   predicted as a gesture, and a threshold of 0.8 cuts that to 0.3 %. The false-activation
   risk is the idle second hand.
4. **Several frames in a row will not stop them either** if the idle hand stays still, since it
   then gives the same wrong class frame after frame. This cannot be measured on still
   images; it needs the webcam clips of task 16.

> **Correction (task 26).** Findings 2 and 3 are caused by a data error. Most of the idle
> hands that "fire" carry the landmarks of the other, gesturing hand of the image: when
> MediaPipe found no hand in the crop, `extract_landmarks.py` kept the best hand of the whole
> image (300 of the 10,111 hands, 239 of them idle hands). This is also why they are misread
> with high confidence: their landmarks are those of a real gesture. On the hands with their
> own landmarks, 0.4 % of the idle hands fire at threshold 0.75, not 17.8 %. The highest-hand
> rule of Sec. 3 is still useful in the live demo, where both hands can be in view. The
> same error lowers its score in Sec. 3: 280 of the 1,319 pairs contain a wrong-hand
> landmark, which compares the gesturing hand with itself (the 23 ties are all such pairs).
> On the 1,039 pairs where both hands have their own landmarks, the highest wrist picks the
> gesturing hand in **99.4 %** of them (90.6 % on all pairs). Details:
> `docs/task26-figures-errors.md`, Sec. 3.1.

## 3. Which hand to listen to

In the 1,319 HaGRID images with both a gesturing hand and an idle hand
(`data/landmarks_raw.csv`), how often does a simple cue pick the gesturing hand?

| Cue | Picks the gesturing hand | Tie |
| --- | --- | --- |
| Wrist (landmark 0) higher in the image (smaller y) | **0.906** | 0.017 |
| Middle-finger MCP (landmark 9) higher | 0.877 | 0.018 |
| Larger palm size | 0.651 | 0.017 |
| Higher MediaPipe hand score | 0.486 | 0.019 |

A tie (equal values) is counted as not picking the gesturing hand; `pick_hand` then takes
the first hand. The ties are 23 pairs (1.7 %) whose two rows hold identical landmarks: the
landmark extraction matched the same detected hand to both HaGRID boxes, so these pairs
cannot be decided by any cue.

**Listening only to the hand whose wrist is highest** is a strong, cheap cue against idle
hands. HaGRID images are posed photos, so the figure must be checked on webcam clips
(task 16).

## 4. Holding a gesture

Prior art:

- **Two-threshold debouncer** (US patent 12632123, radar gestures): fire when the class
  probability is above a first threshold for several consecutive frames, then block the next
  event until the probabilities have fallen below a second, lower threshold for one or more
  frames (hysteresis). A higher first threshold lowers false positives but makes the system
  less responsive.
- **Single-time activation** (Köpüklü et al., FG 2019): one decision per gesture, however long
  the gesture lasts.
- **Midas touch problem**: background movements read as commands (arXiv:1509.06109).
  Requiring the pose to persist acts as a low-pass filter: fewer false activations for some
  added delay.
- **Keyboard auto-repeat** as a model for "hold to keep changing": Linux console default
  250 ms delay then ~10.9 repeats per second (`kbdrate`); Windows allows 250 ms–1 s delay.

No source gives standard values for the number of frames. At 30 fps, 5–8 frames is
170–270 ms.

Proposal for this project:

- **palm, peace, call**: one command per hold. The rule re-arms only after another class or
  no_gesture has been seen for some frames. Otherwise holding palm toggles play/pause on and
  off.
- **like, dislike**: one command, then auto-repeat while the gesture is held (for example
  first repeat after ~600 ms, then every ~300 ms), so that holding a thumb up keeps raising
  the volume.
- All of these values are settings, to be tuned on the webcam clips of task 16.

## 5. Design

Each frame gives a `Prediction(label, confidence)`; `label=None` means no hand. A frame
*counts* for its label only if `confidence >= threshold` (a NaN confidence does not count).

1. **Run.** Consecutive counted frames of the same label form a run. A frame of another
   label, a low-confidence frame or a frame without a hand ends it.
2. **Fire.** When a run reaches `min_frames` and its label has a command, the command is sent
   and the label is *locked*. Holding the gesture longer sends nothing more.
3. **Re-arm.** The locked label is released after `rearm_frames` frames in a row without it.
   A frame of the locked label below the threshold still counts as "with it": the hand has
   not left the gesture, it is only less certain (the two-threshold idea of Sec. 4). A short
   detection gap inside a hold therefore does not fire again. Another gesture is not
   blocked: it fires as soon as its own run reaches `min_frames`.
4. **Repeat.** For `repeat_classes` (like, dislike) a run that fired sends its command again
   after `repeat_delay` more frames, then every `repeat_every` frames, until the run ends.
   If a short gap splits the hold, the new run of the still-locked gesture continues
   repeating (counted from the new run) instead of stopping.
5. **Camera gap.** `interrupt()` ends the run but keeps the lock. The live loop calls it when
   two frames are more than 0.5 s apart: the frames before and after the gap are not in a row,
   and a gesture held through the gap does not fire twice. To fire the same gesture again, the
   hand must leave it for `rearm_frames` frames after the gap.

Settings (`RuleSettings`), in frames; milliseconds at 30 fps:

| Setting | Default | At 30 fps | Why |
| --- | --- | --- | --- |
| `min_frames` | 6 | 200 ms | Long enough to skip single-frame errors, short enough to feel immediate |
| `threshold` | 0.75 | | Removes most wrong-gesture frames, keeps ~97 % of right ones (Sec. 2) |
| `rearm_frames` | 3 | 100 ms | Bridges short detection gaps |
| `repeat_classes` | like, dislike | | Holding a thumb keeps changing the volume |
| `repeat_delay` | 18 | 600 ms | First repeat, slower than a keyboard (Sec. 4) |
| `repeat_every` | 9 | 300 ms | About 3 volume steps per second |
| `commands` | task 4 map | | Labels not in it never fire |

These are starting values; they are to be tuned on webcam clips (task 16).

`pick_hand(hand_landmarks)` returns the index of the hand whose wrist is highest in the
image (Sec. 3), or `None` when there is no hand.

Not part of this task: getting the confidence from the model (task 16; Sec. 1 recommends
`SVC(probability=True)` and taking the label as the argmax of `predict_proba`) and sending
the command to the music player.

## 6. Usage

Live, one call per webcam frame:

```python
from src.decision import DecisionRule, Prediction, RuleSettings, pick_hand

rule = DecisionRule()                       # or DecisionRule(RuleSettings(min_frames=8))
for frame in camera:
    hands = detector.detect(frame)
    chosen = pick_hand([hand.landmarks for hand in hands])
    if chosen is None:
        prediction = Prediction(None, 0.0)
    else:
        label, confidence = classify(hands[chosen])   # task 16
        prediction = Prediction(label, confidence)
    command = rule.update(prediction)
    if command is not None:
        send(command)                       # e.g. "volume_up"
```

On a recorded list of predictions:

```python
from src.decision import Prediction, to_commands

to_commands([Prediction("like", 0.9)] * 30)
# -> [(5, "volume_up"), (23, "volume_up")]
```

## References

- scikit-learn, `SVC` and SVM user guide: `predict_proba` may be inconsistent with `predict`;
  `probability` deprecated in 1.9 (warning text in 1.9.1).
- Niculescu-Mizil, A. & Caruana, R. (2005). *Predicting Good Probabilities with Supervised
  Learning*. ICML, 625–632.
- Köpüklü, O., Gunduz, A., Kose, N. & Rigoll, G. (2019). *Real-time Hand Gesture Detection
  and Classification Using Convolutional Neural Networks*. FG 2019. arXiv:1901.10323.
- US patent 12632123, *Training a machine-learned module for radar-based gesture detection in
  an ambient compute environment* (gesture debouncer).
- *A Dataset of Naturally Occurring, Whole-Body Background Activity to Reduce Gesture
  Conflicts* (2015). arXiv:1509.06109.
- `kbdrate(8)`, Linux manual page.
