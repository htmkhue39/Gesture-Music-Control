# Task 9: Landmark normalization

Code: `src/normalize.py`, `scripts/normalize_landmarks.py`. Tests: `tests/test_normalize.py`.
Input: `data/landmarks_raw.csv` (task 6). Output: `data/landmarks_norm.csv` (used by tasks 10, 11, 12).

## 1. Purpose

MediaPipe Hands gives 21 points (x, y, z) per hand, in image pixels. Raw coordinates mix the gesture with things that have nothing to do with it:

| Nuisance factor | Example |
| --- | --- |
| Position of the hand in the image | The same palm gesture in the left corner and in the centre differs by hundreds of pixels in x |
| Size | Hand close to or far from the camera, 1280 px or 640 px images |
| In-plane tilt | The hand leans a bit to the left or right |
| Left or right hand | The two are mirror images |

Task 9 removes these four factors geometrically, so the classifier only has to learn the **shape of the hand**.

## 2. Theory

**Similarity transform.** In the plane, $p' = s\,R(\theta)\,p + t$ with translation $t$, scale $s$ and rotation angle $\theta$. The "shape" of a point set is what is left after removing $t$, $s$ and $\theta$. This is the definition used in statistical shape analysis (Kendall; Dryden & Mardia) and the alignment step of Procrustes analysis.

Instead of solving a Procrustes problem (aligning to a template), we use a simpler approach: **attach a coordinate frame to the hand itself**, using palm landmarks:

- origin = wrist (landmark 0): fixes $t$;
- unit length = **palm size** $s = \max(\lVert p_9 - p_0 \rVert,\ \lVert p_{17} - p_5 \rVert)$, the larger of wrist → middle-finger MCP and index MCP → pinky MCP (the knuckle line): fixes $s$;
- "up" axis = direction $p_0 \to p_9$: fixes $\theta$.

Landmarks 0, 5, 9 and 17 are chosen because they lie on the palm and barely move when the fingers bend. Fingertips move completely between a fist and an open hand, so they cannot serve as reference points. The original MediaPipe Hands pipeline uses the vector $p_0 \to p_9$ to estimate hand rotation and scale (Sung et al., 2021, Sec. 2.1).

**Why the larger of two distances.** Google reports that the wrist → middle-MCP distance becomes "very unstable as the normalization distance approaches zero" in some views (Sung et al., 2021). We saw the same on our data: when the fingers point at the camera, $\lVert p_9 - p_0 \rVert$ shrinks (foreshortening). In 698 of 64,836 hands (1.1%) it was below 0.2 × the hand extent, the smallest 0.005, and dividing by it gave coordinates up to 184 instead of the usual range below about 6. The knuckle line $p_5 \to p_{17}$ is roughly perpendicular to $p_0 \to p_9$, so when one is foreshortened the other usually is not, and their maximum never gets close to zero (smallest ratio 0.125). Comparison on the full data (Sec. 5.2) of four definitions: the max of the two was the most stable and as accurate as the others.

**Reflection.** $x \mapsto -x$ turns a left hand into a right hand, so each gesture has only one form.

## 3. Steps (function `normalize_batch`)

Notation: $p_i = (x_i, y_i, z_i)$, $i = 0..20$. The image y axis **points down**.

1. **Translate:** $p_i \leftarrow p_i - p_0$. The wrist becomes (0, 0, 0).
2. **Mirror left hands:** if `handedness == "Left"`, $x_i \leftarrow -x_i$. Handedness comes from MediaPipe run on the **unmirrored** image (see task 1), so it is the person's real hand.
3. **Scale:** $s = \max(\lVert (x_9, y_9) \rVert,\ \lVert (x_{17} - x_5,\ y_{17} - y_5) \rVert)$, using x and y only, because MediaPipe's z is a relative depth estimate and noisier. Then $p_i \leftarrow p_i / s$, including z to keep the same unit. If $s \approx 0$ the result is NaN and the row is dropped.
4. **Angle:** $\theta = \operatorname{atan2}(x_9,\,-y_9)$. An angle of 0 means the fingers point straight up; positive means tilted clockwise on screen. `atan2` covers all four quadrants and returns values in $(-\pi, \pi]$.
5. **Rotate by $-\theta$** about the z axis:
   $$\begin{pmatrix}x'\\y'\end{pmatrix} = \begin{pmatrix}\cos\theta & \sin\theta\\ -\sin\theta & \cos\theta\end{pmatrix}\begin{pmatrix}x\\y\end{pmatrix}$$
   Check: $p_9 = r(\sin\theta, -\cos\theta)$ becomes $(0, -r)$, with $r = \lVert p_9 - p_0 \rVert / s \le 1$. z is unchanged.
6. **Keep the angle:** columns `angle`, `angle_sin`, `angle_cos`. sin/cos are stored too because $\theta$ jumps from $+\pi$ to $-\pi$, while (sin, cos) is continuous.

Result: wrist at (0, 0), landmark 9 on the negative y axis at (0, −r): at (0, −1) for 85% of hands, closer to the wrist when the knuckle line set the scale (15%). Every hand becomes a "right hand, upright, size 1".

Both stages are written to the output (see Sec. 3.1): `ux..` after step 3, `nx..` after step 5.

The transform loses no information. Given the wrist position, `palm_size`, `angle` and the handedness, the raw landmarks can be rebuilt exactly. Task 9 only changes the representation into **shape** (the normalized coordinates) plus **pose** (position, size, angle, which hand).

### 3.1 Rotation removes direction, so both coordinate sets are kept

Rotation makes every hand upright. As a result, the rotated coordinates alone cannot tell apart poses that differ only by an in-plane turn of the whole hand:

| Pose | Rotated `nx, ny` | `angle` (approx.) |
| --- | --- | --- |
| Index finger pointing up | shape A | 0° |
| Index finger pointing right (hand turned 90°) | **shape A** | +90° |
| Index finger pointing down | **shape A** | 180° |
| Index finger pointing left | **shape A** | −90° |
| Thumb up (like) | shape B | about +70° |
| Thumb pointing sideways (like turned 90°) | **shape B** | about −20° or +160° |

The direction is still in `angle`: the direction of a finger in the image = `angle` + the finger's direction in the rotated frame. But a classifier then has to learn to combine the two, which k-NN, Naive Bayes and linear SVM do poorly. For this project, direction is part of the meaning of the gestures: like vs dislike, and a sideways thumb must be `no_gesture`, not volume up. So the output holds **both**:

- `ux0 … uz20`: steps 1–3 (translate, mirror, scale), **not rotated**, so the direction is kept;
- `nx0 … nz20`: steps 1–5, rotated upright, so the direction is only in `angle`.

Tasks 11–12 compare three feature sets: `ux`, `nx`, and `nx` + `angle_sin`/`angle_cos`.

Keeping the angle as a feature follows Google's design. They split features into *intrinsic* (hand shape with the palm pose removed) and *extrinsic* (palm pose), and still use the rotation part of the extrinsic features ("we only use the rotation pose component of the palm represented by its three Euler angles", Sung et al., 2021, Sec. 2.2). The `nx` + angle set is the 2-D version of that idea.

### 3.2 Why like and dislike stay separable after rotation (in HaGRID)

If dislike were just like turned 180° in the image plane, rotation would make them identical. People do not make dislike that way, though: they **twist the forearm**, which turns the palm or the back of the hand towards the camera. In the 2-D image, the result is close to a **mirror image** of like, and a mirror swaps the side of the thumb relative to the wrist → middle-MCP axis. Rotation cannot undo that. On the full HaGRID subset (1,446 like and 1,442 dislike hands):

| | like | dislike |
| --- | --- | --- |
| Thumb tip `nx4` | median −1.12, **left** of the axis in 97.3% | median +1.13, **right** of the axis in 98.7% |
| `angle` | median 70° | median 101° |
| Accuracy with one threshold | `nx4` alone: **0.981** | `angle` alone: 0.883 |

This only holds because mirroring uses the **handedness**, not the image. Two caveats:

1. If MediaPipe gets the handedness wrong, the hand is mirrored by mistake and like becomes dislike (and vice versa). This is most likely when the back of the hand faces the camera.
2. A person who makes dislike by turning the whole arm upside down keeps the thumb on the same side as like. Only `angle` (or the unrotated `ux` set) separates the two then.

## 4. Code

| Component | Role |
| --- | --- |
| `normalize_batch(hands, handedness, mirror_left=True, rotate=True)` | `(N,21,3)` → `(out, palm_size, angle)`, vectorized with numpy; `rotate=False` gives steps 1–3 only |
| `normalize_hand(lm, handedness, rotate=True)` | One hand (for the live demo, task 19); raises `ValueError` on a degenerate hand |
| `normalize_csv(src, dst)` | Reads the task 6 CSV, drops rows with `detected=0`, writes both coordinate sets |
| `scripts/normalize_landmarks.py` | CLI: `--in`, `--out`, `--no-mirror` |
| `scripts/live_norm_check.py` | Webcam check: the live image next to the unrotated (`ux`) and the rotated (`nx`) hand, with `palm_size` and `angle` |

Columns of `landmarks_norm.csv` (140): `image_id, hand_idx, label, source, user_id, split, path, handedness, hand_score, hagrid_diff, palm_size, angle, angle_sin, angle_cos, ux0, uy0, uz0, …, uz20, nx0, ny0, nz0, …, nz20`.

```bash
python scripts/normalize_landmarks.py          # data/landmarks_raw.csv -> data/landmarks_norm.csv
python scripts/live_norm_check.py              # webcam check (q to quit)
```

## 5. Verification

### 5.1 Unit tests (`tests/test_normalize.py`, 11 tests, all pass)

- Wrist at (0, 0), landmark 9 at (0, −1), correct `palm_size` and `angle`.
- Fingers pointing at the camera (wrist → MCP9 only 2 px): the knuckle line sets the palm size, and no coordinate blows up.
- Invariant to translation and to scaling by 2.5.
- Invariant to rotations of 30°, −75° and 180°, and the reported angle equals the applied rotation.
- `rotate=False` keeps the orientation.
- A left hand equals the mirrored right hand; with `mirror_left` off they differ.
- The batch version matches the single-hand version; a degenerate hand raises; the CSV step drops rows without a hand.
- The CSV holds both sets: `nx..` is always upright, while `ux..` keeps the direction (a hand turned 90° has its middle MCP at (±1, 0)).

### 5.2 On the full data

Input: 105,643 samples (HaGRID 10,373 hands; IPN 95,270 frames). Hands found by MediaPipe: 64,836, all normalized without NaN. Detection rate per class: HaGRID 96–99%; IPN throw_left 91.4%, throw_right 89.7%, no_gesture 44.6%. The low IPN no_gesture rate is expected: those segments include frames where the hand is lowered or out of view.

**Choice of palm size** (all 64,836 hands; accuracy: HaGRID part, 6 classes, k-NN k = 5 on standardized `ux, uy`, 5-fold split by person):

| Palm size definition | Smallest ratio to hand extent | Largest coordinate | k-NN accuracy |
| --- | --- | --- | --- |
| wrist → middle MCP (first version) | 0.005 | 183.8 | 0.955 |
| **max(wrist → middle MCP, index MCP → pinky MCP)** (used) | 0.125 | **8.0** | **0.957** |
| max of 5 palm distances (0–5, 0–9, 0–13, 0–17, 5–17) | 0.125 | 8.0 | 0.956 |
| Google's new scheme: centre of MCPs 5, 9, 17 → farthest MCP | 0.009 | 111.5 | 0.954 |

**Checks with the chosen palm size:**

| Check | Result |
| --- | --- |
| NaN after normalization | none |
| Largest absolute x, y coordinate | 8.02 (99.9th percentile 2.41), in palm-size units |
| Hands where the knuckle line set the scale | 14.7% |
| Thumb side, like vs dislike (one threshold on `nx4`) | 0.981 |

**First comparison of coordinate sets** (HaGRID part: 10,111 hands, 7,541 people; 6 classes; 5-fold split by person; default k-NN k = 5 and random forest 200 trees; not the tuned results of tasks 11–12):

| Coordinates | k-NN | RF | like vs dislike (k-NN) |
| --- | --- | --- | --- |
| `nx` (rotated) | 0.947 | 0.952 | 0.985 |
| `nx` + angle | 0.952 | 0.954 | 0.988 |
| `ux` (not rotated) | **0.957** | **0.957** | **0.991** |

The unrotated set is slightly ahead, which fits Sec. 3.1. The IPN throw classes are motions, not static poses, so they are left to the swipe detector (task 18) and not used here.

## 6. Comparison with related work

| Source | Translation | Scale | Rotation | Left/right mirroring | Notes |
| --- | --- | --- | --- | --- | --- |
| **Ours (task 9)** | wrist | $\max(\lVert p_9 - p_0\rVert, \lVert p_{17} - p_5\rVert)$ (2-D) | both: unrotated set `ux`, and rotated set `nx` + angle column | yes | |
| Sung et al. 2021 (Google, MediaPipe gestures) | original: not stated; new: centre = mean of index, middle and pinky MCPs | original: wrist → middle MCP vector; new: centre → farthest MCP | original: same vector; new: sum of (middle MCP → wrist) + (index MCP → pinky MCP) | — | The original is *the same* as ours. The new one raised tracker quality from 66.5 to 71.3 mAP |
| Gil-Martín et al. 2025 (ICAART, IPN Hand) | wrist of the current frame, or wrist of the first frame | tried, **no improvement** | no | not stated | 80.56% (raw) → 83.67% (current-frame wrist) → 84.66% (first-frame wrist) |
| Cucurull & Garrell 2023 (arXiv 2304.06319) | difference to the wrist ("WristDiff") | no | deliberately **kept orientation-dependent** | not stated | Raw 94.4% → WristDiff 98.27% (UniPd); dropping z gave the best results |
| kinivi/hand-gesture-recognition-mediapipe (GitHub) | wrist | divide by the largest absolute value | no | no (flips the image for display only) | Popular example project |
| GRLib (Warchocki et al. 2023) | — | — | — | — | Rotates and changes brightness of the **image** before MediaPipe (augmentation) to raise detection rates; no landmark normalization step found in the paper |

### Observations

1. **Translation to the wrist:** every source does it, and two papers measured a gain (+3–4 points in Gil-Martín, +4 points in Cucurull).
2. **Scaling:** Gil-Martín found no gain on IPN and explains that the subjects sat at a nearly fixed distance from the laptop. Our data mixes HaGRID (varied distances and image sizes) with IPN, so scaling is still reasonable. It should be checked with an ablation in task 11.
3. **Rotation:** sources disagree. Cucurull keeps the orientation; Google removes it from the shape but adds it back as an angle feature. Our output holds both an unrotated set (`ux`) and a rotated set with the angle (`nx` + `angle`), so tasks 11–12 can test both.
4. **Unstable scale (found and fixed):** Google reports that the wrist → middle-MCP vector becomes "very unstable as the normalization distance approaches zero". A 338-hand sample did not show it, but the full data did (1.1% of hands, coordinates up to 184). Taking the larger of wrist → middle MCP and the knuckle line removed it (largest coordinate 8.0) without losing accuracy. Google's newer scheme (centre → farthest MCP) did not help on our data (Sec. 5.2).

## 7. Limitations (for the Methods/Discussion sections of the report)

- Normalization is only in the image plane (2-D). When the hand turns out of the plane (pointing at the camera, seen from the side), palm distances are foreshortened. The max of two roughly perpendicular distances limits this for the scale.
- The rotation still uses only $p_0 \to p_9$. When that vector is very short (about 1% of hands, mostly IPN no_gesture and throw frames), `angle` and the rotated `nx` set are unreliable. The unrotated `ux` set does not depend on it.
- The whole frame depends on a few palm landmarks (0, 5, 9, 17). If MediaPipe places them wrongly, the whole hand is misaligned.
- Mirroring relies on MediaPipe's handedness. If MediaPipe gets the hand wrong, the hand is mirrored by mistake.
- z is scaled but not rotated, and is less reliable to begin with (Cucurull & Garrell found that dropping z gave better results).

## 8. References

- Sung, G., Sokal, K., Uboweja, E., Bazarevsky, V., Baccash, J., Bazavan, E. G., Chang, C.-L. & Grundmann, M. (2021). *On-device Real-time Hand Gesture Recognition*. arXiv:2111.00038. <https://arxiv.org/abs/2111.00038>
- Gil-Martín, M., Marini, M. R., Martín-Fernández, I., Esteban-Romero, S. & Cinque, L. (2025). *Hand Gesture Recognition Using MediaPipe Landmarks and Deep Learning Networks*. ICAART 2025, SciTePress. doi:10.5220/0013053500003890
- Cucurull, X. & Garrell, A. (2023). *Continual Learning of Hand Gestures for Human-Robot Interaction*. arXiv:2304.06319. <https://arxiv.org/abs/2304.06319>
- Warchocki, J., Vlasenko, M. & Eisma, Y. B. (2023). *GRLib: An Open-Source Hand Gesture Detection and Recognition Python Library*. arXiv:2310.14919. <https://arxiv.org/abs/2310.14919>
- Zhang, F. et al. (2020). *MediaPipe Hands: On-device Real-time Hand Tracking*. arXiv:2006.10214.
- kinivi, *hand-gesture-recognition-mediapipe*, `app.py`, function `pre_process_landmark`. <https://github.com/kinivi/hand-gesture-recognition-mediapipe>
- Background on shape and Procrustes analysis: Kendall, D. G. (1984), *Shape manifolds, Procrustean metrics, and complex projective spaces*, Bull. London Math. Soc. 16; Dryden, I. L. & Mardia, K. V., *Statistical Shape Analysis*, Wiley.
