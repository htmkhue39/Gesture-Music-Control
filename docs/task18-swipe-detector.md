# Task 18: Swipe detector

> Detect left/right swipes from the speed of the filtered wrist position (the difference between frames).
> Choose a speed threshold and test it on the clips. End: a swipe detector with measured results.

Code: `src/swipe.py` (detector), `scripts/swipe_study.py` (tuning and test). Tests: `tests/test_swipe.py`.
Input: the IPN clips of task 13 (`data/sequences/clips.csv` and `data/sequences/raw/*.npz`).
Output: `results/task18_swipe_grid.csv`, `task18_swipe_results.csv`, `task18_swipe_curve.png`,
`task18_swipe_example.png`, and the per-clip outcome `data/predictions_task18.csv`.

```bash
python scripts/swipe_study.py --limit 300     # quick test on 300 random clips (~1 min)
python scripts/swipe_study.py                 # all 1,705 clips, 12 landmark/filter pairs x 88 settings (~5 min)
```

```python
import numpy as np
from src.swipe import SwipeDetector

detector = SwipeDetector()                              # the setting chosen below
px = hand.landmarks * np.array([width, height, width])  # HandDetector gives 0..1 coordinates
event = detector.update(px, t_ms)                       # None instead of px when no hand
# event is "swipe_left", "swipe_right" or None
```

## 1. The detector

Every frame:

1. Take one landmark (setting `point`) and the four palm points (0, 5, 9, 17) in pixels.
2. Smooth them with a causal filter from task 13/14 (setting `filter`). A frame without a hand resets the filter and the stroke.
3. Speed = difference to the previous frame divided by the time step, in **palm sizes per second**.
   The palm size is the one of task 9 (the larger of wrist → middle knuckle and index knuckle → pinky knuckle),
   so the threshold does not depend on how far the person sits from the camera.
4. A frame belongs to a **stroke** when its horizontal speed is at least `speed` and at least `ratio` × the vertical speed (mostly sideways).
   A stroke ends at the first frame that does not qualify or that changes direction.
5. A swipe fires once per stroke, as soon as the stroke has `min_frames` frames and has travelled `min_travel` palm sizes,
   unless the last swipe was less than `cooldown_ms` ago. The cooldown hides the hand coming back after a swipe, which would
   otherwise fire the opposite swipe (`tests/test_swipe.py`).

**Direction.** The camera image is not mirrored, so the person's right is the left of the image: a stroke towards smaller x is
`swipe_right`. This matches the IPN labels (task 13, Sec. 4). With a mirrored image, set `mirrored=True`.

The live `SwipeDetector.update` and the offline `detect` give the same events (unit test with all filters).

## 2. Data and method

- **Clips:** IPN Hand, task 13: 200 throw_left, 200 throw_right and 1,305 non-gesture segments from 50 people,
  640 × 480 at 30 fps, with 15 frames of padding.
- **Split by person, as IPN does:** the settings are chosen on the 37 training people (296 throws, 85 min of non-gesture video)
  and tested once on the 13 other people (104 throws, 28 min).
- **A throw counts as detected** if the first swipe between the start of the segment and 10 frames after its end
  has the right direction; a swipe in the other direction is **wrong**, no swipe is **missed**.
- **False swipes** are swipes inside non-gesture segments, per minute of non-gesture video.
- **Grid:** 3 landmarks (wrist, middle knuckle 9, middle fingertip 12) × 4 filters (none, moving average 5, low-pass α = 1/3,
  1€ filter of task 14) × speed ∈ {2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30} palm sizes/s × min_frames ∈ {2, 3} ×
  min_travel ∈ {0.5, 1, 1.5, 2} palm sizes. `ratio` = 1 and `cooldown_ms` = 700 are fixed.
- **Choice rule:** most throws detected (right minus wrong) with at most **0.5 false swipes per minute** on the training people.
  One false "next track" every two minutes of normal hand movement is the most we would accept in the demo; `--max-false` changes it.

## 3. Results

### 3.1 The wrist is the wrong point to track

IPN throws are mostly a **flick of the hand**, not a movement of the arm. Over a throw the wrist moves only about 1.1 palm sizes
(median), at a peak of about 7 palm sizes/s, which is no faster than ordinary non-gesture movement. The middle fingertip sweeps
about 3 palm sizes at about 30 palm sizes/s, 5 times faster than in non-gesture segments, and its fastest frame points the right way
in more than 90 % of throws.

Test people, each landmark with its best filter setting chosen on the training people:

| Landmark | Filter | Speed | Detected | Wrong | Missed | False / min |
| --- | --- | --- | --- | --- | --- | --- |
| Wrist (plan) | 1€ | 3 | 0.02 | 0.00 | 0.98 | 0.28 |
| Middle knuckle | low-pass | 8 | 0.15 | 0.00 | 0.85 | 0.18 |
| **Middle fingertip** | **low-pass** | **10** | **0.42** | **0.01** | **0.57** | **0.32** |

At this false-swipe limit the wrist detects almost nothing. Lowering its threshold to catch throws mainly adds false swipes
(left panel of `results/task18_swipe_curve.png`).

### 3.2 The filter matters little

Middle fingertip, test people:

| Filter | Speed | Frames | Travel | Detected | Wrong | False / min | Delay (median) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| None | 6 | 2 | 1.5 | 0.43 | 0.04 | 0.25 | 1,068 ms |
| Moving average (5) | 10 | 2 | 0.5 | 0.44 | 0.02 | 0.46 | 1,101 ms |
| **Low-pass (1/3)** | **10** | **2** | **0.5** | **0.42** | **0.01** | **0.32** | **1,068 ms** |
| 1€ (task 14) | 12 | 2 | 1.0 | 0.45 | 0.03 | 0.35 | 1,068 ms |

All four lie on the same curve (right panel of the figure). The fingertip moves so fast in a throw that frame-to-frame noise
is small next to it. The filter helps a little with wrong directions: without one, a single noisy frame can start a stroke.
The low-pass setting was best on the training people (0.49 detected, 0.04 wrong, 0.41 false/min) and is the **default** of
`SwipeSettings`: middle fingertip, low-pass α = 1/3, 10 palm sizes/s, 2 frames, 0.5 palm sizes, 700 ms cooldown.

Per direction on the test people: throw_right 0.54 detected, throw_left 0.31.

### 3.3 The trade-off

Allowing more false swipes buys more detections, but not many: on the test people, 1 false swipe per minute gives 0.54–0.60,
and 2 per minute 0.60–0.66. Even with no limit, about a third of the throws are never detected with the right direction.

### 3.4 Why throws are missed

For the chosen setting (all 400 throws):

- **Too slow.** 71 % of the missed throws never reach 10 palm sizes/s after filtering (median peak 8.6, against 14.9 for detected throws).
  Some people throw gently, and the slower throws look like ordinary hand movement.
- **Hand lost during the flick.** 39 % of the missed throws have a gap of 3 or more frames without a hand inside the throw,
  against 11 % of the detected ones. Motion blur in the fast part makes MediaPipe lose the hand, and a lost frame ends the stroke.
- **Wrong direction (3 %).** The hand swings back before the throw, and that backswing is fast enough to fire first.

### 3.5 Delay

The median time from the start of the annotated segment to the swipe is about 1 s. Most of this is not detector lag. The IPN
segment includes the slow lead-in, and the flick itself comes near its end (`results/task18_swipe_example.png`). From the
fast frame to the swipe takes the 2 frames of `min_frames`, plus the 2-frame lag of the low-pass, about 130 ms in total.

## 4. Conclusions

1. **Swipes work only as an extra.** With 0.3 false swipes per minute the detector catches 42 % of the test throws, with almost no
   wrong directions. That is too unreliable for next/previous on its own, so we keep the static gestures (peace = next,
   call = previous) and report swipes as an extra result. This is the fallback the plan gives for the risk "swipes are unreliable".
2. **Track the fingertip, not the wrist.** On IPN throws the wrist speed hardly separates throws from other movement.
   If our own swipes are arm movements rather than flicks, the wrist may work better; the `point` setting lets the live demo choose.
3. **The filter choice is not critical for swipes.** Any of the task 13/14 filters works; low-pass α = 1/3 is the default.
4. **The non-gesture segments are hard.** IPN asks people to make natural, gesture-like movements in them,
   so these false-swipe rates are probably pessimistic for normal computer use. The live evaluation (task 22) will measure that.

## 5. Limitations

- Only IPN Hand: one camera setup, people seated close to the camera. Our own clips (task 8) were dropped.
- The test set is small (104 throws from 13 people), so each rate is uncertain by about ± 0.1.
- The IPN annotation of where a throw starts and ends is loose, so the delay is measured from the annotated start, not from the flick.
- Only one landmark is used at a time. Combining the fingertip and the wrist, or letting the stroke survive a 1–2 frame gap,
  might reduce misses. Neither is tried here.

## 6. References

- Benitez-Garcia, G. et al. (2020). *IPN Hand: A Video Dataset and Benchmark for Real-Time Continuous Hand Gesture Recognition*. ICPR 2020.
- Casiez, G., Roussel, N. & Vogel, D. (2012). *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems*. CHI 2012.
- Task documents: `docs/task13-landmark-sequences.md` (clips, filters), `docs/task14-jitter-delay.md` (1€ filter),
  `docs/task9-normalization.md` (palm size).
