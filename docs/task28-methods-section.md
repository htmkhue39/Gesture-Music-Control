# Task 28: Report, methods section

> Write the methods section: data, landmarks, normalization, features, classifiers, filters, decision rule. End: the methods section.

The text between the two lines below is the section for the report, ready to paste. Formulas are plain text, so they survive a paste into Google Docs. Parts in **[square brackets]** need the section and figure numbers of the final report. Where each number comes from: the notes at the end.

---

## Methods

### Overview

The system runs on a laptop CPU and treats every webcam frame in five steps (Figure **[pipeline]**):

1. MediaPipe Hands finds up to two hands and gives 21 landmarks for each.
2. The highest hand is chosen, and its landmarks are normalized for position, size and left or right hand.
3. An RBF support vector machine (SVM) classifies the normalized hand into one of five gestures or "no gesture", with a confidence.
4. A decision rule sends a command only when the same gesture has been seen with enough confidence over several frames.
5. The command is pressed as a media key (play/pause, volume up and down, next and previous track) with pynput, so any music player that reacts to the keyboard's media keys can be controlled.

The classifier is trained on still photographs (HaGRIDv2). The temporal parts (the filters, the swipe detector) are studied on videos (IPN Hand), and the complete system is evaluated live (Section **[data]** describes the data).

### Hand landmarks

We use the MediaPipe Hand Landmarker (Zhang et al., 2020; MediaPipe 1.2.3, Tasks API) as a fixed front end; nothing is trained at this stage. For each hand it returns 21 landmarks: x and y as fractions of the image width and height, a relative depth z, and the handedness (left or right hand). We convert x, y and z to pixels (z with the image width), so that x and y have the same unit.

- **Photographs** (HaGRIDv2) are processed in image mode. MediaPipe is run on a square crop around each annotated hand, with a side 1.5 times the larger side of the hand box. If it finds no hand there, it is run again on the whole image.
- **Videos** (IPN Hand) and the **live webcam** are processed in video mode, which tracks the hand from frame to frame. Every landmark coordinate then becomes a time signal at the frame rate of the camera. Frames without a hand are kept as gaps.

### Normalization

Raw landmarks mix the gesture with the position of the hand in the image, its size (distance to the camera, image resolution), its tilt and which hand it is. We remove these with a coordinate frame attached to the palm, built from landmarks that barely move when the fingers bend (wrist 0 and knuckles 5, 9, 17). With pᵢ = (xᵢ, yᵢ, zᵢ), i = 0…20:

1. **Translate** to the wrist: pᵢ ← pᵢ − p₀.
2. **Mirror left hands**: x ← −x when MediaPipe reports a left hand, so that every gesture has one form. The handedness is taken from the unmirrored camera image, so it is the person's real hand.
3. **Scale** by the palm size s = max(‖p₉ − p₀‖, ‖p₁₇ − p₅‖), the larger of the wrist-to-middle-knuckle distance and the knuckle line, in x and y: pᵢ ← pᵢ / s. Using only the wrist-to-knuckle distance, as MediaPipe's own gesture recognizer does (Sung et al., 2021), failed for 1.1 % of the hands: when the fingers point at the camera this distance shrinks almost to zero, and coordinates reached 184 instead of below about 6. The two distances are roughly perpendicular and are rarely both foreshortened, so with their maximum the largest coordinate is 8.
4. **Rotate** (one of two variants): the hand angle θ = atan2(x₉, −y₉) is the direction from the wrist to the middle knuckle, and rotating by −θ makes every hand point up.

We keep two coordinate sets. **ux** stops after step 3, so it keeps the direction of the hand. **nx** also rotates, so it describes the hand shape alone, and the direction is kept separately as sin θ and cos θ. The direction is part of the meaning of our gestures: like and dislike differ by where the thumb points, and a sideways thumb must not raise the volume. z is left out of the coordinate sets, because MediaPipe's depth is a noisier estimate than x and y.

### Features

We compare four feature sets, each standardized to zero mean and unit variance on the training folds only:

| Set | Features | Count |
| --- | --- | ---: |
| ux | x, y of the 21 landmarks, normalized, not rotated | 42 |
| nx | x, y of the 21 landmarks, normalized and rotated upright | 42 |
| nx + angle | nx with sin θ and cos θ | 44 |
| geometric | 20 distances, 19 joint angles, sin θ and cos θ | 41 |

The **distances**, in palm sizes, are those between every pair of fingertips (10), between each fingertip and the wrist (5) and between each fingertip and its own knuckle (5; for the thumb, the index knuckle). The **joint angles**, in 3-D, are the bend at each of the 15 finger joints (π minus the angle between the bones before and after it, so 0 = straight) and the spread between the 4 pairs of neighbouring fingers. Distances and joint angles do not change when the hand is rotated or mirrored. They therefore cannot tell like from dislike on their own, which is why the geometric set includes the hand angle.

### Classifiers

We compare eight classifiers from scikit-learn (Pedregosa et al., 2011): k-nearest neighbours, Gaussian Naive Bayes, a decision tree, a random forest (300 trees), a linear SVM, an SVM with an RBF kernel, gradient boosting (histogram-based, 300 rounds) and a small neural network (multilayer perceptron, ReLU, Adam). Each model is trained on each of the four feature sets.

**Evaluation by person.** No person appears in both the training and the test data of any result. The outer loop is a 5-fold cross-validation grouped by person and stratified by class (`StratifiedGroupKFold`). Inside each training part, the hyperparameters are chosen by a grid search with 3 folds, also grouped by person. Choosing them in an inner loop keeps the test folds out of the model selection (Cawley & Talbot, 2010). The grids are small (3–12 combinations per model), for example k ∈ {1, 3, 5, 9, 15, 25} for k-NN and C ∈ {1, 10, 100} × γ ∈ {scale, 0.01, 0.1} for the RBF SVM. We report the accuracy and the macro F1 score as mean ± standard deviation over the 5 outer folds, and per-class precision, recall and the confusion matrix on the pooled out-of-fold predictions.

**Final model.** The best combination (Section **[results]**) is the RBF SVM on ux with C = 10 and γ = scale. For the demo it is retrained on all 10,111 hands. Its confidence is the class probability from Platt scaling (scikit-learn's `SVC(probability=True)`). On out-of-fold predictions this was the best-calibrated option we tried (expected calibration error 0.005), and it takes 0.26 ms for one hand. The predicted label is the class with the highest probability, so that the label and its confidence always agree. Classifying one hand, normalization included, takes 0.4 ms (median) on a laptop CPU.

### Temporal filters

MediaPipe's landmarks shake from frame to frame even when the hand is still. We treat each landmark coordinate of the IPN videos as a time signal and compare three causal filters, which use only the current and past frames and so can run live:

- **Moving average** of the last N frames.
- **First-order low-pass** (exponential smoothing): yₙ = yₙ₋₁ + α (xₙ − yₙ₋₁).
- **1€ filter** (Casiez et al., 2012): a first-order low-pass whose cutoff frequency grows with the speed of the signal, fc = fc,min + β |ẋ|, with the speed ẋ itself smoothed. When the hand is still it smooths strongly; when the hand moves fast it barely lags.

We measure two things on every landmark. **Jitter** is the frame-to-frame movement of the filtered point while the hand is still, minus the slow drift of the hand, in pixels per frame. **Delay** is the time shift that best aligns the filtered point with the true movement during fast movements, in milliseconds. The videos have no ground truth, so the true movement is estimated with zero-phase Savitzky–Golay fits, which look forward as far as back and are therefore not late. We tried 10 window lengths for the moving average, 9 values of α for the low-pass and 48 combinations of fc,min and β for the 1€ filter, and chose the 1€ filter with fc,min = 1 Hz and β = 0.03 per pixel (Section **[results]**).

The gesture classifier works on single frames and uses the unfiltered landmarks of each frame. Its predictions are smoothed over time by the decision rule instead. The filters serve the swipe detector, which differentiates the landmark positions and is therefore sensitive to noise.

### Decision rule

Each frame gives a prediction: a label and its confidence, or no hand. A frame counts for its label only if the confidence is at least a threshold. The rule then works in four steps:

1. **Run.** Consecutive counted frames of the same label form a run. Another label, a frame below the threshold or a frame without a hand ends it.
2. **Fire.** When a run reaches `min_frames` frames and its label has a command, the command is sent once, and the label is locked. Holding the gesture sends nothing more, so a held palm does not toggle play and pause.
3. **Re-arm.** The lock is released after `rearm_frames` frames in a row without that label. A frame of the locked label below the threshold does not release it. A short detection gap during a hold therefore does not fire the command again. A different gesture can fire at any time.
4. **Repeat.** For like and dislike, a held gesture sends its command again after `repeat_delay` frames, then every `repeat_every` frames, like a held key on a keyboard, so the volume keeps changing while the thumb is held.

If the camera delivers no frame for more than 0.5 seconds, the current run starts again from zero, because the frames before and after the gap are not consecutive. The lock is kept, so a gesture held through the gap does not fire twice.

*Table **[settings]**. Settings of the decision rule (frames; milliseconds at 30 frames per second).*

| Setting | Value | At 30 fps |
| --- | ---: | ---: |
| Confidence threshold | 0.75 | |
| `min_frames` | 6 | 200 ms |
| `rearm_frames` | 3 | 100 ms |
| `repeat_delay` | 18 | 600 ms |
| `repeat_every` | 9 | 300 ms |

The threshold was chosen offline: on the out-of-fold predictions for the HaGRID hands, 0.75 removes most of the wrong gesture predictions and keeps about 97 % of the right ones. The frame counts were chosen to skip single-frame errors and still feel immediate.

**Which hand.** When MediaPipe finds two hands, only the one whose wrist is highest in the image is classified. A gesture is usually raised towards the camera, while the other hand rests on the desk. In the 1,039 HaGRID photos where both a gesturing and a resting hand were found with their own landmarks, this rule picks the gesturing hand in 99.4 % of the cases.

### Swipe detector (extra)

Left and right swipes are detected from the speed of one landmark, computed by finite differences between frames. The landmark is low-pass filtered (α = 1/3) and its speed is measured in palm sizes per second, so that it does not depend on the distance to the camera. A run of frames that move mostly sideways, faster than a speed threshold, forms a stroke. A stroke fires a swipe once it is long enough, unless another swipe fired less than 700 ms before. The landmark (wrist, middle knuckle or middle fingertip), the filter and the thresholds were chosen on the IPN videos of 37 people, by the most throws detected with at most 0.5 false swipes per minute of non-gesture video. The detector was then tested once on the other 13 people. The middle fingertip was chosen, because an IPN throw is a flick of the hand more than a movement of the arm. The demo does not use the swipe detector (Section **[results]**).

### Live evaluation

The three of us used the finished demo on our own laptops, each in our usual place and light, with the commands printed instead of pressed. The demo logged every frame: the predicted label and confidence, the command, and the times at which the frame arrived from the camera and was classified. Each person recorded two kinds of session:

- **Normal use**, 5 minutes of typing and reading and 5 minutes with the hands busy near the face (drinking, using a phone, talking with the hands), without making gestures on purpose. Every command in these sessions is a false activation. We report false activations per minute.
- **Gestures**: each gesture 10 times, lowering the hand in between. We report the share of attempts that fired the right command (recall), and the delay from the first frame of the gesture to the command. This delay contains the decision rule's wait and the processing time, but not the camera's own latency.

The logs were also replayed through the decision rule with other thresholds (0.5–0.9) and frame counts (3–12), to see the trade-off between false activations and delay without new recordings.

---

## Notes for the team

**Sources** (all in this repository):

| Subsection | Source |
| --- | --- |
| Overview, landmarks | `docs/task16-live-control.md` Sec. 1, `docs/task13-landmark-sequences.md` Sec. 1, `scripts/extract_landmarks.py` |
| Normalization (1.1 %, 184, 8) | `docs/task9-normalization.md` Sec. 2, 3 and 5.2 |
| Features | `docs/task10-distance-features.md` Sec. 2, `docs/task11-12-classifiers.md` Sec. 1–2 |
| Classifiers, grids, final model | `docs/task11-12-classifiers.md` Sec. 2, `docs/task17-extra-classifiers.md` Sec. 1, `src/classify.py`, `src/gesture_model.py` |
| Calibration (ECE 0.005, 0.26 ms) | `docs/task15-decision-rule.md` Sec. 1 |
| 0.4 ms per hand | `docs/task16-live-control.md` Sec. 4 |
| Filters, settings tried, choice | `docs/task14-jitter-delay.md` Sec. 1–5 |
| Decision rule, settings, threshold | `docs/task15-decision-rule.md` Sec. 2 and 5, `src/decision.py` |
| Highest hand (99.4 % of 1,039 pairs) | `docs/task15-decision-rule.md` Sec. 3 (correction note); recomputed without the wrong-hand landmarks of task 26 |
| Swipe detector | `docs/task18-swipe-detector.md` Sec. 1–2 and 3.2, `src/swipe.py` |
| Live evaluation | `docs/task22-live-evaluation.md` Sec. 1–3 |

**Things to keep consistent with other sections:**

- The data section (task 23) describes the crop, the whole-image retry and its flaw. Say it in one place only: either keep the retry sentence here and the flaw in the data section, or move both.
- The highest-hand figure: task 15 reports 90.6 % of 1,319 pairs. 280 of those pairs contain a wrong-hand landmark (task 26), which compares the gesturing hand with itself; all 23 "ties" of task 15 are such pairs. Without them the rule picks the gesturing hand in 99.4 % of 1,039 pairs. The other cues of task 15 (larger hand 65 %, higher score 49 %) were measured on all pairs and were not recomputed, so the text above gives no number for them.
- Figure **[pipeline]**: there is no pipeline diagram yet. The live screen (`results/task19_screen.png`) can serve, or a simple block diagram of the five steps of the overview.

**References used in this section** (add to the report's list if missing):

- Casiez, G., Roussel, N. & Vogel, D. (2012), 1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems, CHI 2012, pp. 2527–2530, doi:10.1145/2207676.2208639.
- Cawley, G. C. & Talbot, N. L. C. (2010), On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation, Journal of Machine Learning Research 11, pp. 2079–2107.
- Pedregosa, F. et al. (2011), Scikit-learn: Machine Learning in Python, Journal of Machine Learning Research 12, pp. 2825–2830.
- Sung, G., Sokal, K., Uboweja, E., Bazarevsky, V., Baccash, J., Bazavan, E. G., Chang, C.-L. & Grundmann, M. (2021), On-device Real-time Hand Gesture Recognition, arXiv:2111.00038.
- Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L. & Grundmann, M. (2020), MediaPipe Hands: On-device Real-time Hand Tracking, arXiv:2006.10214.
