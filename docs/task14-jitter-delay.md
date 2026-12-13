# Task 14: The 1€ filter, jitter and delay

> Implement the 1€ filter. For each of the three filters measure the jitter (how much the points
> shake) and the delay (how late they follow the real movement).
> End: a plot or table of jitter against delay for each filter.

Code: `src/filters.py` (`OneEuro` and the chosen setting `ONE_EURO_PX`, next to the task 13
filters), `src/filter_metrics.py` (the measurement), `scripts/jitter_delay_study.py` (all settings
over all clips, tables and plots), `scripts/filter_sequences.py` (now also writes the 1€ output
`lm_oe`).
Tests: `tests/test_filters.py`, `tests/test_filter_metrics.py`, `tests/test_jitter_delay_study.py`.

```bash
# needs data/sequences/ from task 13 (scripts/extract_sequences.py)
python scripts/jitter_delay_study.py --limit 150   # quick test on 150 clips (~15 s)
python scripts/jitter_delay_study.py               # all 1,705 clips (~2.5 min with 7 workers)
python scripts/filter_sequences.py                 # adds lm_oe to data/sequences/filtered/
```

Outputs in `results/`: `task14_jitter_delay.csv` (every setting; `chosen` marks the chosen one),
`task14_same_jitter.csv` (each filter at the jitter of the 5-frame moving average),
`task14_jitter_delay.png` (the plot) and `task14_example.png` (one throw, the task 13 filters and
the chosen 1€ filter).

## 1. The 1€ filter

A first-order low-pass whose cutoff frequency grows with the speed of the signal
(Casiez, Roussel & Vogel, CHI 2012). For every frame, with Te the time since the previous frame:

| Step | Formula |
| --- | --- |
| smoothing factor for a cutoff fc | α(fc) = 1 / (1 + τ / Te), τ = 1 / (2π fc) |
| speed | dx = (x − y_prev) / Te |
| smoothed speed | edx = edx_prev + α(d_cutoff) (dx − edx_prev) |
| cutoff | fc = min_cutoff + β · \|edx\| |
| output | y = y_prev + α(fc) (x − y_prev) |

- When the hand is still, the speed is near 0 and the cutoff is `min_cutoff`: strong smoothing,
  little jitter. When the hand moves fast, the cutoff rises: little smoothing, little lag.
  The moving average and the low-pass cannot do this: their single setting makes them either
  smooth and slow or quick and shaky.
- It follows the authors' Python implementation (github.com/casiez/OneEuroFilter): the speed
  uses the previous **output**, the first frame passes through with speed 0, and the defaults are
  min_cutoff = 1 Hz, β = 0, d_cutoff = 1 Hz. Every coordinate gets its own speed and cutoff.
- It uses the frame times (`t_ms`), so it also works when the live frame rate varies. If a
  timestamp does not increase, the previous Te is kept.
- With β = 0 it is exactly `LowPass(alpha_from_cutoff(min_cutoff, fps))` (tested).
- **β depends on the unit.** Our sequences are in pixels (640 × 480), so β is per pixel. For
  coordinates normalized to 0..1, multiply β by the image width (β = 0.03 per pixel is 19.2 per
  normalized unit at 640 px wide).

## 2. How jitter and delay are measured

The IPN clips have no ground truth, only MediaPipe's noisy landmarks. The real movement is
estimated with **zero-phase references**: Savitzky–Golay fits centred on each frame, which look as
far forward as back and so are not late. They can only be computed after the fact, so they are a
yardstick, not a filter for the live demo.

| Reference | Window | Follows | Used for |
| --- | --- | --- | --- |
| fast | 9 frames, order 3 | a throw | the speed, the delay |
| mid | 15 frames, order 2 | a slow movement | the jitter during slow moves |
| drift | 31 frames, order 2 | only the drift of a resting hand | the jitter when still |

A reference value exists only where its whole window lies inside one run of frames with a hand.
Every landmark is measured on its own x, y (z is left out).

**Frames.** Each frame of each landmark is put in a group by the speed of the fast reference:

- **still**: slower than 1 px per frame (30 px/s) for the 30 frames before (1 s) and the
  15 frames after. The wait before lets a slow filter finish catching up with the last movement;
  the frames after keep the next movement out of the drift reference's window.
- **slow**: between 1.5 and 6 px per frame (45 to 180 px/s), with the hand found for the 15
  frames before (the filter has warmed up after a gap).
- **moving**: faster than 8 px per frame (240 px/s), like a throw.

The same frames are used for every filter, so the comparison is fair.

**Jitter** (px per frame) is the RMS length, over still frames, of

  (y[n] − y[n−1]) − (s[n] − s[n−1])

with y the filtered point and s the drift reference: how far the point jumps from one frame to
the next beyond the drift of the hand. Three reasons for this form:

1. A filter that lags but does not shake scores 0, so jitter and delay stay separate. Measured as
   the distance to a reference instead, a slow filter scored worse than the raw signal, because it
   trails the slow drift of a "still" hand.
2. Subtracting the drift reference removes the drift of the hand itself (a hand at rest still
   moves a little), which otherwise sets a floor that hides the differences between filters.
3. It is the noise a speed-based swipe detector (task 18) sees: speed is the frame-to-frame step.

**Slow-move jitter** (px per frame) is the same on slow frames, against the mid reference. It shows
what the 1€ filter gives up: it smooths less as the hand speeds up. Two things besides shaking end
up in it: details of the real movement that the 15-frame reference does not follow, and, for a
lagging filter, acceleration × delay. So it is **only a fair comparison between filters with a
similar delay** (for example the 1€ settings with each other). A filter with a long delay scores
badly here because of its lag (MovingAverage(9): 2.83 px/frame, against 1.96 for MovingAverage(5)).

**Delay** (ms) is the time shift d that best lines up the filtered point with the fast reference
on moving frames: the d that minimises the sum of |y[n] − r(n − d)|², with r(n − d) interpolated
linearly between frames, d from −3 to 15 frames. Between whole frames this error is a quadratic,
so the best d is found exactly, to a fraction of a frame.

All are pooled over all clips and landmarks. **Wrist** (landmark 0) matters for swipes, **all 21
landmarks** for the classifier.

**Checks** (synthetic signals in `tests/test_filter_metrics.py`): on a steady ramp the measured delay
of MovingAverage(N) is exactly (N − 1) / 2 frames and of LowPass(α) (1 − α) / α frames; a pure shift
of 3.4 frames reads 3.4; for white noise the jitter of the raw signal is 2σ and a 5-frame mean cuts
it 5 times, still or moving slowly; a lagging filter on a steady, noise-free movement has jitter 0.

**Data used.** 1,180 of the 1,705 clips have frames in at least one group (in the others the hand
is missing too often for a long enough run).

| Samples | Still | Slow | Moving |
| --- | --- | --- | --- |
| wrist | 4,462 | 37,164 | 6,501 |
| all landmarks | 72,796 | 775,695 | 280,799 |

## 3. Settings tried

| Filter | Settings |
| --- | --- |
| Moving average | N = 1, 2, 3, 4, 5, 6, 7, 9, 11, 15 frames |
| Low-pass | α = 1, 0.7, 0.5, 0.4, 1/3, 0.25, 0.2, 0.15, 0.1 |
| 1€ | min_cutoff = 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5 Hz × β = 0, 0.003, 0.01, 0.03, 0.1, 0.3; d_cutoff = 1 Hz |

N = 1 and α = 1 are the raw signal. min_cutoff below 0.3 Hz is left out: such a slow filter is still
creeping toward the hand a second after a move, which the jitter would count as shaking.

## 4. Results

Selected settings, wrist (all settings, also for all landmarks: `results/task14_jitter_delay.csv`):

| Filter | Jitter when still (px/frame) | Slow-move jitter (px/frame) | Delay, fast moves (ms) |
| --- | --- | --- | --- |
| raw (no filter) | 0.92 | 3.38 | 0 |
| MovingAverage(3) | 0.40 | 1.95 | 33 |
| MovingAverage(5) (task 13 default) | 0.26 | 1.96 | 64 |
| MovingAverage(9) | 0.18 | 2.83 | 122 |
| LowPass(0.5) | 0.42 | 1.88 | 30 |
| LowPass(1/3) (task 13 default) | 0.29 | 1.77 | 56 |
| LowPass(0.2) | 0.19 | 2.12 | 96 |
| OneEuro(1 Hz, β = 0.01) | 0.19 | 1.80 | 33 |
| **OneEuro(1 Hz, β = 0.03) (chosen)** | **0.21** | **1.97** | **18** |
| OneEuro(0.5 Hz, β = 0.03) | 0.18 | 1.99 | 19 |
| OneEuro(1.5 Hz, β = 0.03) | 0.25 | 1.97 | 17 |
| OneEuro(0.7 Hz, β = 0.1) | 0.26 | 2.36 | 8 |
| OneEuro(0.3 Hz, β = 0.3) | 0.35 | 2.76 | 3 |

All 21 landmarks give the same picture; the chosen setting has a jitter of 0.22 px/frame when still,
2.67 during slow moves and a delay of 14 ms (MovingAverage(5): 0.26, 2.67, 65 ms).

Each filter at the same jitter as MovingAverage(5), 0.264 px/frame at the wrist
(`results/task14_same_jitter.csv`, interpolated between neighbouring settings):

| Filter | Delay, wrist (ms) | Delay, all (ms) | Slow-move jitter, wrist (px/frame) |
| --- | --- | --- | --- |
| moving average | 64.2 | 64.5 | 1.96 |
| low-pass | 65.8 | 66.9 | 1.84 |
| 1€, β = 0.003 | 43.3 | 38.5 | 1.72 |
| 1€, β = 0.01 | 28.5 | 23.8 | 1.78 |
| 1€, β = 0.03 | 16.7 | 13.2 | 1.98 |
| 1€, β = 0.1 | 7.8 | 5.8 | 2.36 |
| 1€, β = 0.3 | never this smooth | never this smooth | – |

![Jitter against delay](../results/task14_jitter_delay.png)

What the numbers say:

1. **Moving average and low-pass are the same trade-off.** At equal jitter their delays differ by
   2 ms, and the two curves lie on top of each other. On the real throws the moving average lags
   (N − 1) / 2 frames, as on a ramp (1.93 frames for N = 5).
2. **Strong smoothing stops paying off.** Beyond about MovingAverage(9) or LowPass(0.15) the jitter
   stays between 0.15 and 0.17 px/frame while the delay keeps growing (MovingAverage(11) to (15):
   151 to 209 ms, and the jitter even rises a little). Part of MediaPipe's noise is slow (it is not
   white noise), and a filter cannot tell slow noise from a slow movement.
3. **The 1€ filter gets the same smoothness for a fraction of the delay.** At the jitter of the
   5-frame moving average it lags 17 ms (β = 0.03) or 8 ms (β = 0.1) at the wrist instead of 64 ms.
4. **What a large β costs.** The bigger β, the less the 1€ filter smooths a slow movement: at the
   same still jitter, β = 0.1 shakes about 20 % more during slow moves than β = 0.03 (2.36 against
   1.98 px/frame). With β = 0.3 even the speed of the noise raises the cutoff, and the filter never
   gets as smooth as MovingAverage(5), whatever min_cutoff.

![One throw with the task 13 filters and the chosen 1€ filter](../results/task14_example.png)

The example (the fully detected throw clip with the widest wrist movement): the moving average and
the low-pass of task 13 trail the throw visibly, the chosen 1€ filter stays on the raw points.

## 5. Choice

**OneEuro(min_cutoff = 1 Hz, β = 0.03, d_cutoff = 1 Hz)** for pixel coordinates at 30 fps
(`ONE_EURO_PX` in `src/filters.py`, the default of `lm_oe`). How it was chosen:

1. **A 1€ filter, not the moving average or the low-pass.** Every 1€ curve with β between 0.01 and
   0.1 lies far left of the other two: the same jitter for a fraction of the delay.
2. **Delay no longer decides between the 1€ settings.** β = 0.03 and β = 0.1 differ by 10 ms (18
   against 8 ms), a third of a frame (33 ms) and small next to the 6 frames (200 ms) the decision
   rule of task 15 waits anyway.
3. **Slow-move jitter does.** At the same still jitter β = 0.1 shakes about 20 % more during slow moves
   (finding 4). The two have a similar delay, so this comparison is fair.
4. **Away from the edges of what was tried.** β = 0.1 is close to where the jitter comes back
   (β = 0.3); a min_cutoff much below 1 Hz brings the slow creep after a move. 1 Hz is the authors'
   default, so the only number tuned here is β = 0.03.

Against MovingAverage(5), the task 13 default, the chosen filter shakes 19 % less when the hand is
still (0.21 against 0.26 px/frame), about as much during slow moves (1.97 against 1.96, where the
moving average's number also holds its larger lag), and lags 18 ms instead of 64 ms on fast moves.

```python
from src.filters import ONE_EURO_PX, OneEuro
smooth = OneEuro(**ONE_EURO_PX)           # pixels; for 0..1 coordinates use beta=0.03 * image width
xy = hand.landmarks[:, :2] * (w, h)       # pixels, as in the study
y = smooth(xy, t_ms)                      # the frame time in ms; smooth.reset() when the hand is lost
```

## 6. Limits

- **A yardstick, not ground truth.** The references are estimates of the real movement. They are the
  same for every filter, so the comparison holds, but the absolute numbers depend on them.
- **Slow-move jitter mixes shaking with lag** (section 2): use it to compare filters with a similar
  delay, not as the size of the noise.
- **Delay is measured only on fast moves** (faster than 240 px/s, mostly throws). The delay of the
  1€ filter grows as the movement slows down; the moving average and the low-pass lag the same at
  every speed.
- **Pixels.** A hand near the camera is bigger and moves more pixels (median palm about 85 px in the
  throws, about 110 px in no_gesture), so one β acts a little differently on near and far hands.
- IPN Hand only: one camera type, 50 people, indoor light. The live demo (tasks 22 and 24) is the
  check on our own webcams.

## 7. Notes for the next tasks

- **Task 18** (swipes, Nhi): `lm_oe[:, 0, :2]` in `data/sequences/filtered/<clip_id>.npz` is the
  1€-filtered wrist in pixels. Its frame step is 0.21 px/frame when the hand is still (raw: 0.92)
  and it lags about 18 ms on throws. The direction note of task 13 still applies (unmirrored camera).
- **Task 19** (live demo, Khue): `OneEuro(**ONE_EURO_PX)` with the frame times; one filter per hand,
  reset when the hand is lost; scale β if the landmarks are not in pixels (section 1).
- **Task 24** (window and threshold study): `src/filter_metrics.py` measures any filter with the
  `f(x, t_ms)` / `reset()` interface; `--still-speed` and `--moving-speed` change the frame groups.
