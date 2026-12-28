# Tasks 11 and 12: Joint-angle features and classifier comparison

Code: `src/joint_angles.py`, `src/classify.py`, `scripts/train_classifiers.py`. Tests: `tests/test_classify.py`.
Input: `data/landmarks_norm.csv` (task 9) and `data/features_dist.csv` (task 10).
Output: `results/` (tables and figures) and `data/predictions_task11-12.csv` (out-of-fold predictions).

```bash
python scripts/train_classifiers.py --limit 1500      # quick test (~2 min)
python scripts/train_classifiers.py                   # full run (~25 min on a laptop CPU)
```

## 1. Joint-angle features (task 11)

19 angles per hand, in radians, computed from the unrotated normalized landmarks (`ux`):

| Group | Columns | Count | Definition |
| --- | --- | --- | --- |
| Bend | `ja_<finger>_<joint>` | 15 | At each joint, π minus the angle between the bone before and the bone after it. 0 = straight, π/2 = bent at a right angle. Thumb: CMC (1), MCP (2), IP (3); other fingers: MCP, PIP, DIP. The MCP angle uses the wrist → MCP line as the "bone before". |
| Spread | `js_<a>_<b>` | 4 | Angle between the directions MCP → tip of two neighbouring fingers (thumb–index, index–middle, middle–ring, ring–pinky). The thumb uses its CMC (1) as the base. |

**3-D by default.** A finger bent towards the camera looks straight in the image, so a 2-D angle misses it. Angles depend only on directions, not lengths, so the different scale of MediaPipe's z does not distort them. A first test (k-NN k = 5 and random forest, same CV as below) favoured 3-D:

| Features | k-NN | RF |
| --- | --- | --- |
| 19 angles, 2-D | 0.924 | 0.937 |
| 19 angles, 3-D | 0.931 | 0.941 |
| 20 distances + 19 angles (3-D) + hand angle | 0.949 | 0.952 |

Like the distances of task 10, joint angles do not change when the hand is rotated or mirrored (unit test `test_invariant_to_scale_rotation_and_mirror`). They therefore cannot tell like from dislike on their own, so the geometric set always includes the hand angle (`angle_sin`, `angle_cos`).

## 2. Setup

**Data.** The HaGRID part of the landmark table: 10,111 hands from 7,541 people, 6 classes (palm 1,484; like 1,446; dislike 1,442; peace 1,466; call 1,466; no_gesture 2,807, of which 1,327 are idle second hands). The IPN throw classes are motions and belong to the swipe detector (task 18). The IPN no_gesture frames can be added with `--sources class idle_hand ipn`.

**Feature sets.**

| Name | Columns | Count |
| --- | --- | --- |
| `ux` | normalized x, y, not rotated (direction kept) | 42 |
| `nx` | normalized x, y, rotated upright (direction removed) | 42 |
| `nx_angle` | `nx` + `angle_sin`, `angle_cos` | 44 |
| `geom` | 20 distances (task 10) + 19 joint angles + `angle_sin`, `angle_cos` | 41 |

z is left out of the coordinate sets, as in tasks 9 and 10. All features are standardized (zero mean, unit variance), fitted on the training folds only.

**Evaluation.** Nested cross-validation split by person:

- outer loop: `StratifiedGroupKFold`, 5 folds, groups = `user_id`, so no person is in both the training and the test fold;
- inner loop: `GridSearchCV` with `StratifiedGroupKFold`, 3 folds by person, on the training part only, to choose the hyperparameters;
- metrics with scikit-learn: `accuracy_score` and macro F1 per outer fold (mean ± standard deviation), and `precision_recall_fscore_support` and `confusion_matrix` on the pooled out-of-fold predictions.

**Models and grids.**

| Task | Model | Grid |
| --- | --- | --- |
| 11 | k-NN | k ∈ {1, 3, 5, 9, 15, 25}, uniform or distance weights |
| 11 | Gaussian Naive Bayes | var_smoothing ∈ {1e-9, 1e-6, 1e-3} |
| 11 | Decision tree | max depth ∈ {none, 8, 16, 24}, min samples per leaf ∈ {1, 5, 20} |
| 12 | Random forest (300 trees) | max features ∈ {√d, 0.3 d}, min samples per leaf ∈ {1, 3} |
| 12 | Linear SVM (`LinearSVC`) | C ∈ {0.01, 0.1, 1, 10} |
| 12 | RBF SVM (`SVC`) | C ∈ {1, 10, 100}, γ ∈ {scale, 0.01, 0.1} |

## 3. Results

### 3.1 Accuracy (mean ± std over 5 folds)

| Model | `ux` | `nx` | `nx_angle` | `geom` |
| --- | --- | --- | --- | --- |
| k-NN | 0.957 ± 0.002 | 0.949 ± 0.004 | 0.953 ± 0.003 | 0.950 ± 0.003 |
| Naive Bayes | 0.910 ± 0.002 | 0.916 ± 0.005 | 0.919 ± 0.005 | 0.894 ± 0.006 |
| Decision tree | 0.944 ± 0.005 | 0.936 ± 0.004 | 0.941 ± 0.006 | 0.924 ± 0.003 |
| Random forest | 0.957 ± 0.002 | 0.952 ± 0.003 | 0.955 ± 0.003 | 0.952 ± 0.002 |
| Linear SVM | 0.957 ± 0.003 | 0.944 ± 0.002 | 0.951 ± 0.004 | 0.949 ± 0.002 |
| **RBF SVM** | **0.961 ± 0.002** | 0.955 ± 0.002 | **0.961 ± 0.001** | 0.959 ± 0.001 |

Task 17 adds gradient boosting and a small neural network to the same tables (`docs/task17-extra-classifiers.md`); neither beats the RBF SVM.

Macro F1, macro precision and recall, chosen hyperparameters and timings: `results/summary.csv`. Figure: `results/accuracy_grid.png`.

### 3.2 Per class (RBF SVM, `ux`)

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| palm | 0.962 | 0.995 | 0.978 |
| like | 0.944 | 0.974 | 0.959 |
| dislike | 0.961 | 0.983 | 0.972 |
| peace | 0.969 | 0.992 | 0.980 |
| call | 0.968 | 0.976 | 0.972 |
| no_gesture | 0.963 | 0.903 | 0.932 |

All models and feature sets: `results/per_class.csv`. Confusion matrices: `results/confusion_<set>.png` (row-normalized) and `.csv` (counts).

### 3.3 Timing (training on ~8,000 hands, laptop CPU)

| Model | Fit, with grid search | Predict, per hand (batch) |
| --- | --- | --- |
| Naive Bayes, decision tree, linear SVM | 1–5 s | < 5 µs |
| k-NN | 2–3 s | 40–60 µs |
| Random forest | 40–60 s | 40–60 µs |
| RBF SVM | 5–7 s | 180–340 µs |

Every model predicts far faster than a 30 fps frame (33 ms). Single-frame latency in the live demo is measured in task 16.

## 4. Findings

1. **RBF SVM is the best model** on every feature set (0.955–0.961). k-NN, random forest and linear SVM are close behind on `ux` (0.957). Naive Bayes is clearly last (0.89–0.92): its independence assumption does not hold for landmarks, which are strongly correlated (neighbouring points on a finger move together).
2. **Unrotated coordinates (`ux`) are the best or equal-best set for every model.** Rotating the hands upright (`nx`) costs 0.5–1.3 points; adding the hand angle back (`nx_angle`) recovers most of it. This confirms task 9, Sec. 3.1: the direction of the hand is part of the gesture.
3. **Geometric features do not beat the coordinates.** With the hand angle, `geom` reaches 0.959 with the RBF SVM, 0.2 points below `ux`, and is weaker for the simple models (decision tree 0.924, Naive Bayes 0.894). It has fewer and more interpretable features, but no accuracy gain.
4. **Like vs dislike is solved by the coordinates.** RBF SVM on `ux` swaps like and dislike 0 times in 2,888 hands, on `geom` 15 times, and Naive Bayes on `geom` 378 times. Distances and joint angles are blind to direction (task 10, Sec. 3), and Naive Bayes cannot combine them with the hand angle.
5. **no_gesture is the hardest class (recall 0.88–0.90 for the good models).** The errors come almost entirely from the **idle second hands**: RBF SVM (`ux`) recalls 0.983 of the no_gesture images but only 0.813 of the 1,327 idle hands. The idle hands that are misclassified are spread over all five gestures (like 72, palm 57, dislike 56, peace 47, call 41). Two likely reasons: some idle hands are relaxed poses that look like a gesture (an open hand looks like palm, a loose fist with the thumb out like like), and some may mirror the gesture of the other hand. This is the false-activation risk named in task 4; the decision rule (task 15) and the live evaluation (task 22) will have to deal with it.
   > **Correction (task 26).** Most of these errors are a data error, not a classifier error. For 300 of the 10,111 hands (238 of the 245 misread idle hands), `extract_landmarks.py` stored the landmarks of the *other*, gesturing hand: when MediaPipe found no hand in the crop, the whole-image retry kept the best hand anywhere in the image. On the 9,811 hands with their own landmarks, the RBF SVM (`ux`) is 98.9 % right (96.1 % on all hands) and recalls 99.4 % of the idle hands. The idle hands are therefore not the hardest kind of no_gesture hand. The ranking of the models and feature sets in Sec. 3 is measured on the same hands and stands. Details: `docs/task26-figures-errors.md`, Sec. 3.1.
6. **Results are stable.** Standard deviations over folds are 0.1–0.6 points, smaller than most of the differences above 0.5 points.

**Recommendation for task 16:** RBF SVM on `ux` (C = 10, γ = scale), with random forest or k-NN on `ux` as faster fallbacks if the live demo needs it.

## 5. Limitations

- Only HaGRID images are used. The webcam clips (task 16) will show how well these models carry over to another camera and to video.
- Each person usually has one image per class in HaGRID (7,541 people for 10,111 hands), so the person split mostly tests generalization to new people, not to new poses of known people.
- The idle second hands are labelled no_gesture by HaGRID without a check of what the hand is doing; some labels may be wrong (Sec. 4, point 5).
- The grids are small, to keep the full run under half an hour. Some chosen values are at the edge of their grid (linear SVM C = 10, Naive Bayes var_smoothing = 0.001), so a wider grid might gain a little for those models. For the RBF SVM, C = 10 is inside the grid.

## 6. References

- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.
- Cawley, G. C. & Talbot, N. L. C. (2010). *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*. JMLR 11, 2079–2107 (why the hyperparameters are chosen in an inner loop).
- Task 9 and 10 documentation: `docs/task9-normalization.md`, `docs/task10-distance-features.md`.
