# Task 13: Clips to landmark sequences and the first two filters

> Run MediaPipe on the clips, so each landmark coordinate becomes a signal over time.
> Implement the moving average and the first-order low-pass filter.
> End: filtered landmark sequences for each clip.

Code: `src/filters.py` (filters), `scripts/extract_sequences.py` (clips → sequences),
`scripts/filter_sequences.py` (sequences → filtered sequences, summary, plot).
Tests: `tests/test_filters.py`, `tests/test_sequences.py`.

```bash
# needs data/ipn/raw/videos0N.tgz and data/ipn/annotations/ipnall.json (download_ipn_subset.py)
python scripts/extract_sequences.py --videos 2     # quick test: 2 videos, 14 clips
python scripts/extract_sequences.py                # all 200 videos (unpacks ~4.8 GB to data/ipn/videos/)
python scripts/filter_sequences.py                 # moving average 5 frames, low-pass alpha 1/3
python scripts/filter_sequences.py --ma-window 9 --lp-cutoff 2   # other settings
```

## 1. Which clips

Task 8 (own recordings) was dropped, so the clips are the IPN Hand videos (task 2): 200 videos,
50 people, 640 × 480 at 30 fps, camera not mirrored. Each annotated segment of a chosen class
becomes one clip:

| IPN class | Label | Segments |
| --- | --- | --- |
| G05 Throw left | `throw_left` | 200 |
| G06 Throw right | `throw_right` | 200 |
| D0X Non-gesture | `no_gesture` | 1,305 |

Choices:

- **Every frame, read from the video.** `data/ipn/images` (task 5) keeps only every 3rd
  no_gesture frame, which is not a time signal.
- **15 frames (0.5 s) of padding before and after each segment.** The filters need a few frames
  to settle, and the swipe detector (task 18) needs to see the hand before and after the throw.
  `in_segment` marks the annotated frames. Padded clips can overlap a neighbouring clip.
- **One video-mode `HandDetector` per clip** (as the README asks), with `num_hands=1`:
  MediaPipe then tracks one hand from frame to frame. `--hands 2` follows the hand with the
  highest wrist instead (the rule of task 15).
- **Pixel coordinates** (x · width, y · height, z · width), as in `data/landmarks_raw.csv`, so
  x and y have the same unit. Frames without a hand are NaN.

## 2. File format

`data/sequences/clips.csv`: one row per clip (`clip_id`, `video`, `label`, `user_id`, `split`,
`start`, `end`, frames read, frames in the segment, hand-found rate in the segment, `fps`, size, path).

`data/sequences/raw/<clip_id>.npz` (one per clip; T = frames of the clip):

| Key | Shape | Meaning |
| --- | --- | --- |
| `frame` | (T,) | video frame number, 1-based as in the IPN annotations |
| `t_ms` | (T,) | time in ms from the start of the video, `(frame - 1) * 1000 / fps` |
| `in_segment` | (T,) | True inside the annotated segment, False in the padding |
| `detected` | (T,) | a hand was found |
| `lm` | (T, 21, 3) | landmarks in pixels (NaN when no hand) |
| `world` | (T, 21, 3) | world landmarks in metres |
| `score`, `handedness`, `n_hands` | (T,) | MediaPipe's handedness score and label, hands found |
| `clip_id`, `video`, `label`, `user_id`, `split`, `start`, `end`, `fps`, `img_w`, `img_h` | () | clip information |

`data/sequences/filtered/<clip_id>.npz`: the same clip information and per-frame keys, `lm`
(raw), `lm_ma` (moving average), `lm_lp` (low-pass) and `filters` (the settings used).

```python
import numpy as np
z = np.load("data/sequences/filtered/1CM1_1_R_#217_000757.npz")
wrist_x = z["lm_lp"][:, 0, 0]          # landmark 0 = wrist, coordinate 0 = x
t = z["t_ms"] / 1000                   # seconds
```

## 3. The filters

Both are causal: frame n uses only frames n, n-1, ... (the live demo cannot see the future).
Each filter works one frame at a time (`f(x)`, `f.reset()`); `filter_sequence` runs one over a clip.

| Filter | Formula | Lag on a steady movement | White-noise variance |
| --- | --- | --- | --- |
| Moving average, N frames | y[n] = (x[n] + … + x[n−N+1]) / N | (N − 1) / 2 frames | × 1 / N |
| First-order low-pass | y[n] = y[n−1] + α (x[n] − y[n−1]), y[0] = x[0] | (1 − α) / α frames | × α / (2 − α) |

- **Matched settings.** With α = 2 / (N + 1) both numbers in the table are equal for the two
  filters, so they are a fair pair. The default is N = 5 and α = 1/3: a lag of 2 frames (67 ms
  at 30 fps) and the noise variance divided by 5. They still differ in shape: the moving
  average forgets a frame completely after N frames, the low-pass forgets it slowly.
  Task 14 measures jitter and delay on the real clips.
- **From a cutoff frequency.** `alpha_from_cutoff(fc, fps)` = 1 / (1 + τ · fps), τ = 1 / (2π fc),
  the sampled RC filter (the same formula the 1€ filter uses). At 30 fps, α = 1/3 is
  fc ≈ 2.4 Hz.
- **Lost hand.** A frame without a hand stays NaN and resets the filter, so the next frame
  starts fresh instead of averaging positions from before the gap.
- The lags above are tested in `tests/test_filters.py`.

`results/task13_wrist_example.png` shows the wrist x position of one throw_left and one
throw_right clip, raw and filtered: both filtered lines follow the movement about 2 frames late.
`results/task13_sequences_summary.csv` has the clip counts and hand-found rates per label.

## 4. Notes for the next tasks

- **Task 14** (1€ filter, jitter and delay): give the 1€ filter the same interface
  (`f(x, t_ms)`, `f.reset()`; it needs `t_ms`) and add it to `FILTERS` in `src/filters.py`.
  Jitter can be measured where the hand is still; the delay on the throws.
- **Task 18** (swipes): in an unmirrored camera the person's right is the left of the image, so
  a throw_right moves the wrist to smaller x. In the 2-video test one throw_left segment also
  moved the wrist to smaller x for most of the segment (the arm swings back first), so check the
  direction on all clips before picking a speed threshold.
- **no_gesture hand-found rate is low** (35 % in the 2-video test): in many IPN non-gesture
  segments the hand is lowered or out of the picture. That is the data, not a detection failure.
