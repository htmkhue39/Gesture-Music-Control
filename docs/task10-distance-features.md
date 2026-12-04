# Task 10: Fingertip-distance features

Code: `src/features.py`, `scripts/make_distance_features.py`. Tests: `tests/test_features.py`.
Input: `data/landmarks_norm.csv` (task 9). Output: `data/features_dist.csv` (used by tasks 11, 12).

## 1. Purpose

Task 9 gives the hand shape as 21 normalized points. Task 10 turns that shape into a few
**geometric features** that describe the gesture directly: which fingertips are close
together (pinch, fist), which are far from the wrist (fingers stretched out). The plan asks
to compare these features with the normalized coordinates (tasks 11–12).

## 2. Features

All distances are measured in the normalized frame of task 9, so the unit is the **palm
size** (the larger of wrist → middle-finger MCP and index MCP → pinky MCP, see task 9 docs). The features therefore do not depend on hand size or
on the distance to the camera.

| Group | Columns | Count | What it captures |
| --- | --- | --- | --- |
| Tip–tip | `tt_thumb_index`, `tt_thumb_middle`, …, `tt_ring_pinky` | 10 (all pairs of the 5 tips) | fingers together or spread (peace: index and middle apart; fist: all tips close) |
| Tip–wrist | `tw_thumb`, `tw_index`, `tw_middle`, `tw_ring`, `tw_pinky` | 5 | finger stretched out (far) or curled in (close) |
| Tip–base | `tb_thumb`, `tb_index`, `tb_middle`, `tb_ring`, `tb_pinky` | 5 | how far each finger is extended from its own base (MCP). For the thumb: distance to the **index** MCP, i.e. whether the thumb is tucked in or sticks out |

Tip landmarks: thumb 4, index 8, middle 12, ring 16, pinky 20. Bases (MCP): index 5,
middle 9, ring 13, pinky 17.

The first two groups are what the plan asks for. The third group was added because it gave
a clear gain (Sec. 5) for little cost. The groups have separate names (`TIP_TIP`,
`TIP_WRIST`, `TIP_BASE` in `src/features.py`), so task 11 can use the 15 planned features
alone or all 20.

### 2.1 Design choices

- **2-D (x, y) by default.** MediaPipe's z is a relative depth estimate and is noisy.
  Cucurull & Garrell (2023) got their best results without z. On our sample, 3-D was not
  better (0.861 vs 0.864 k-NN on a 338-hand sample). `--dims 3` is available.
- **Computed from `ux` (unrotated) coordinates.** A distance does not change under rotation,
  so `ux` and `nx` give exactly the same values.
- **Orientation is carried along.** The table also has `angle_sin`, `angle_cos` and
  `palm_size` from task 9 (see Sec. 3).

## 3. Main limitation: distances cannot see direction

A distance between two points does not change when the hand is **rotated** or
**mirrored** (unit test `test_invariant_to_rotation_and_mirror`). As a result:

- thumb up, thumb sideways and thumb down give the **same** distances if the hand is only
  turned;
- like and dislike differ mostly by a mirror-like change (the thumb is on the other side of
  the hand, see task 9 docs Sec. 3.2), and a mirror keeps every distance.

So distance features alone separate like from dislike poorly (0.871 with the 15 planned
features, Sec. 5). Adding the hand angle from task 9 raises it to 0.949. For the classifier
experiments: **distance features should be used together with `angle_sin` and
`angle_cos`**. The joint-angle features of task 11 have the same blindness, since they too
are rotation- and mirror-invariant.

The same idea appears in related work. Gil-Martín et al. (2025) use pairwise Euclidean
distances between landmarks ("anthropometric measures") as one of their input formats.
Cucurull & Garrell (2023) found that distances to the wrist alone ("WristEuclidean",
84.87%) did much worse than wrist-relative coordinates ("WristDiff", 98.27%) on their
17-gesture set.

## 4. Code

| Component | Role |
| --- | --- |
| `fingertip_distances(landmarks, dims=2)` | `(N, 21, 2 or 3)` → `(N, 20)`, columns in the order of `FEATURE_NAMES` |
| `features_csv(src, dst, dims=2)` | Reads `landmarks_norm.csv`, writes the feature table |
| `scripts/make_distance_features.py` | CLI: `--in`, `--out`, `--dims` |

Columns of `features_dist.csv` (33): `image_id, hand_idx, label, source, user_id, split, path,
handedness, hand_score, hagrid_diff, palm_size, angle_sin, angle_cos`, then the 20 features.
Rows are in the same order as `landmarks_norm.csv`.

```bash
python scripts/normalize_landmarks.py        # task 9: landmarks_raw.csv -> landmarks_norm.csv
python scripts/make_distance_features.py     # task 10: -> features_dist.csv
```

## 5. Verification

### 5.1 Unit tests (`tests/test_features.py`, 5 tests, all pass)

- 20 unique feature names, in the documented group order.
- Distances on a hand-made example (3-4-5 triangles), in 2-D (z ignored) and in 3-D.
- Rotation and mirror invariance (this documents the limitation of Sec. 3).
- A wrong input shape raises `ValueError`.
- The CSV step: one row per hand, meta and orientation columns kept, no coordinate
  columns, distances in palm-size units.

### 5.2 Full data

The table is built for all 64,836 hands (HaGRID and IPN). No NaN; the largest feature value
is 8.6 palm sizes.

The comparison below uses the HaGRID part: 10,111 hands from 7,541 people, 6 classes. (The
IPN throw classes are motions, left to the swipe detector of task 18.) 5-fold
cross-validation **split by person** (`GroupKFold` on `user_id`). k-NN (k = 5, standardized
features) and random forest (200 trees) with default settings. These are quick first
comparisons, not the tuned results of tasks 11–12.

| Feature set | k-NN | RF | like vs dislike (k-NN) |
| --- | --- | --- | --- |
| 15 distances (plan) | 0.899 | 0.911 | 0.871 |
| 20 distances (+ tip–base) | 0.921 | 0.924 | 0.907 |
| 20 distances + angle | 0.940 | 0.939 | 0.949 |
| `nx` coordinates (task 9, rotated) | 0.947 | 0.952 | 0.985 |
| `nx` + angle | 0.952 | 0.954 | 0.988 |
| `ux` coordinates (task 9, not rotated) | 0.957 | 0.957 | 0.991 |

Findings:

1. The tip–base group adds about 1.5–2 points over the 15 planned features.
2. Adding the angle helps the distance features most on like vs dislike (0.907 → 0.949).
3. With these default models, the normalized coordinates are still ahead (by about
   1.5–2 points). Tasks 11–12 should check whether joint angles plus distances plus angle
   close that gap. Geometric features have fewer dimensions (20 + 2 vs 42), which may matter
   for the slower models and for the live demo.

## 6. References

- Gil-Martín, M., Marini, M. R., Martín-Fernández, I., Esteban-Romero, S. & Cinque, L. (2025). *Hand Gesture Recognition Using MediaPipe Landmarks and Deep Learning Networks*. ICAART 2025. doi:10.5220/0013053500003890
- Cucurull, X. & Garrell, A. (2023). *Continual Learning of Hand Gestures for Human-Robot Interaction*. arXiv:2304.06319.
- Task 9 documentation: `docs/task9-normalization.md`.
