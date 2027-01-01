# Task 26: Final figures, tables and error analysis

> Make the final plots and tables. Look at the typical errors: which gestures are confused and when MediaPipe loses the hand. End: the figures and error notes for the report.

Code: `src/error_analysis.py` (measures), `scripts/error_analysis.py` (tables and figures). Tests: `tests/test_error_analysis.py`. Output: `results/task26_*.csv` and `results/task26_*.png`.

```bash
python scripts/error_analysis.py                # everything, ~2 min (needs data/, reads the HaGRID images)
python scripts/error_analysis.py --no-images    # without the brightness of the hand boxes
python scripts/error_analysis.py --only-live    # only the live figures, from results/task22_* (no data/ needed)
```

## 1. Figures for the report

All figures are in `results/`. The suggested order follows the report: methods, then results.

| # | File | Section | What it shows |
| --- | --- | --- | --- |
| 1 | `task19_screen.png` | Methods, demo | The live demo screen (task 19) |
| 2 | `task14_jitter_delay.png` | Methods, filters | Jitter against delay for the filters; the chosen 1€ filter (task 14) |
| 3 | `accuracy_grid.png` | Results, classifiers | Accuracy of 8 models × 4 feature sets, 5-fold CV by person (tasks 11, 12, 17) |
| 4 | **`task26_confusion.png`** | Results, classifiers | Confusions of the final model, with and without the wrong-hand landmarks (Sec. 3.1) |
| 5 | **`task26_live_false.png`** | Results, live | False commands per minute in each normal-use session (task 22) |
| 6 | **`task26_live_delay.png`** | Results, live | Delay of each of the 151 live commands, per person and frame rate (task 22) |
| 7 | **`task26_tradeoff.png`** | Results, live | Replay of the live logs: false commands against delay for other thresholds and frame counts |
| 8 | `task18_swipe_curve.png` | Results, extra | Swipe detector on the IPN test people (task 18) |
| 9 | **`task26_hand_found.png`** | Error analysis | Hands found by MediaPipe against the size and brightness of the hand (HaGRID) |
| 10 | **`task26_ipn_loss.png`** | Error analysis | Speed of the hand just before MediaPipe loses it in a swipe (IPN Hand) |

New in this task: bold. `confusion_ux.png` (tasks 11–12) is replaced by figure 4, which splits the no_gesture class into its two sources. Other figures (`task13_wrist_example.png`, `task14_example.png`, `task18_swipe_example.png`) are examples for the methods section if there is space.

## 2. Tables for the report

| Table | Numbers | Source |
| --- | --- | --- |
| Dataset (HaGRID, IPN, own logs) | Tables 1–3 of `docs/task23-dataset-section.md` | task 23 (see the note in Sec. 3.1 on "hand found") |
| Classifier comparison | accuracy and macro F1, mean ± std over 5 folds | `results/summary.csv`, `docs/task11-12-classifiers.md` Sec. 3.1 |
| Filters | jitter and delay of the chosen filter | `results/task14_jitter_delay.csv`, `docs/task14-jitter-delay.md` |
| Live results per person | Table 4 of `docs/task22-live-evaluation.md` | `results/task22_sessions.csv` |
| Replay | 6 settings | `docs/task22-live-evaluation.md` Sec. 4, `results/task22_replay.csv` |
| Errors | Sec. 3 below | `results/task26_*.csv` |

## 3. Error notes

### 3.1 300 hands carry the landmarks of another hand

**What.** `scripts/extract_landmarks.py` (task 6) runs MediaPipe on a square crop around each annotated HaGRID hand. When MediaPipe found no hand in the crop, it ran again on the whole image and kept the hand with the best score, wherever it was. For a resting second hand, which is often relaxed, half hidden or blurred, that is usually the other hand: the one making the gesture. Its landmarks are then stored under the label no_gesture.

**How we found it.** 240 of the 245 resting hands that the model misreads are read as the same gesture as the other hand in the image. The crops, however, show hands hanging down, holding a phone or resting on a leg, not gestures. For these hands, the landmarks lie outside the crop of the annotated hand. They also differ from HaGRID's own landmarks of that hand by 4.5 hand sizes (median), against 0.03 for the resting hands that are read correctly. `src/error_analysis.py`, `landmarks_in_crop`, checks this for every hand.

**How many** (`results/task26_wrong_hands.csv`): 300 of the 10,111 hands (3.0 %). Of these, 239 are resting second hands (18 % of them), 19 are no_gesture images, and 42 are gesture images, where the landmarks usually come from the resting hand.

**Effect on the results** (`results/task26_confusion.csv`, figure 4):

| | All hands | Without the 300 |
| --- | ---: | ---: |
| Accuracy, final model (5-fold CV by person) | 96.1 % | **98.9 %** |
| Recall of the resting second hands | 81.5 % | **99.4 %** |
| Resting hands that would fire a command (a gesture with p ≥ 0.75) | 17.8 % | **0.4 %** |
| Errors | 391 | 109 |

- **The model itself is not hurt.** Retrained without the 300 hands, with the same folds, its accuracy on the other 9,811 changes from 98.89 % to 98.94 % (`results/task26_retrain.csv`). The demo model does not need to be retrained.
- **The live demo is not affected.** It runs MediaPipe on the whole frame and picks the highest hand (task 15). It never uses a box, so it cannot make this mistake.
- **Earlier numbers that change:**
  - Task 11–12, finding 5: "no_gesture is the hardest class … idle hands 0.813". The idle hands are in fact the easiest kind of no_gesture hand (99.4 %). Their low score came from the landmarks.
  - Task 15, findings 2 and 3: "idle hands that fire" at threshold 0.7–0.8 (about 18 %) becomes 0.4 %. Task 15 also found that a threshold does not stop these hands because they are misread with high confidence. That is explained too: their landmarks are those of a real gesture. This was the main reason to expect false commands from the resting hand. The live logs cannot tell which hand fired, but they agree with a small risk: 11 false commands in 30.5 minutes (Sec. 3.2).
  - Task 15, Sec. 3: the highest wrist picks the gesturing hand in 90.6 % of 1,319 pairs. On the 1,039 pairs where both hands have their own landmarks it is 99.4 %; the 23 "ties" are all wrong-hand pairs.
  - Task 23, Table 2, "hand found" counts any hand. Counting only the right hand gives 94.6 % instead of 97.5 %.
  The accuracies of the model comparison (tasks 11, 12, 17) are all measured on the same hands, so the ranking stands. Only the absolute numbers are about 3 points too low.
- **Fix** (after this analysis): in the whole-image retry, `scripts/extract_landmarks.py` now keeps a hand only if `landmarks_in_crop` is true, else it records "not found". The landmark tables, the results of tasks 6–12, 15 and 17 and the demo model were **not** regenerated: they still contain the 300 hands. The report therefore gives both numbers, as in the table above.

### 3.2 Which gestures are confused

Numbers on the 9,811 hands with their own landmarks (final model, 5-fold CV by person):

- **Missed gestures, not swapped gestures.** Of the 109 errors, 69 are a gesture read as no_gesture: like 23, call 19, dislike 15, palm 7, peace 5. In the crops these hands are blurred, partly outside the image or cut by the box, or seen from the side, so that the thumb or fingers overlap. Missing a gesture is the safe error: no command is sent, and in the live demo the user just holds the hand a little longer.
- **Only one pair of gestures is swapped: call and like** (call → like 11, like → call 6). Both have the thumb out. A call whose little finger is hidden or bent looks like a like. All other pairs are swapped at most once in 9,811 hands. Like and dislike are never swapped, because the coordinates keep the direction (task 11–12, finding 4).
- **no_gesture hands read as a gesture**: 15 of the 1,461 no_gesture images (palm 6, like 6, one each for the others) and 7 of the 1,088 resting second hands.
- **Few errors would fire.** Only 15 of the 109 errors are a gesture with p ≥ 0.75. Most errors have a low confidence, which the threshold of the decision rule filters out.

**Live, frame by frame** (`results/task26_live_labels.csv`, task 22 gesture sessions):

| Shown | Frames with a hand | Right label | no_gesture | Other gesture |
| --- | ---: | ---: | ---: | --- |
| palm | 1,240 | 85.1 % | 11.2 % | peace 3.1 %, dislike 0.6 % |
| like | 687 | 88.9 % | 10.8 % | dislike 0.3 % |
| dislike | 676 | 91.7 % | 6.8 % | palm 0.6 %, like 0.6 %, call 0.3 % |
| peace | 681 | 85.3 % | 14.4 % | palm 0.3 % |
| call | 695 | 90.4 % | 5.6 % | **like 4.0 %** |

The no_gesture frames are mostly the hand being raised or lowered: the sessions count every frame with a hand. Live, the same pair is confused as offline: call → like (4 % of the call frames). Palm → peace (3 %) appears while the hand opens or closes. None of these reached 6 frames in a row above the threshold, so the 150 attempts gave no wrong command. The false commands of normal use (task 22) are a different error, a non-gesture read as a gesture: 10 of 11 were palm, from an open hand at 0.81–0.96 confidence.

### 3.3 When MediaPipe loses the hand

**Still images (HaGRID).** MediaPipe finds 94.6 % of the 10,373 selected hands (`results/task26_hand_found.csv`, figure 9). It misses mainly **small hands and dark hands**:

| Hand box (larger side, px) | < 60 | 60–90 | 90–120 | 120–160 | 160–220 | ≥ 220 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Found | 74 % | 84 % | 89 % | 94 % | 96 % | 97–98 % |

| Mean grey level in the box | < 40 | 40–60 | 60–80 | 80–100 | 100–130 | ≥ 130 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Found | 68 % | 78 % | 86 % | 93 % | 95 % | 97 % |

The images are at most 1,280 pixels on their longer side (task 5). Small and dark often go together (a hand far from the camera in a dim room), so the two tables are not independent effects.

**Video (IPN Hand, inside the annotated segments; `results/task26_ipn_loss.csv`, figure 10):**

| | throw left | throw right | no_gesture |
| --- | ---: | ---: | ---: |
| Frames with a hand | 94.8 % | 93.8 % | 47.1 % |
| Times the hand is lost | 138 | 168 | 2,246 |
| Hand speed, all frames (median, px/frame) | 3.4 | 3.5 | 2.7 |
| Hand speed just before the loss (median, px/frame) | 18.2 | 14.9 | 11.9 |
| Losses right after a frame faster than 90 % of all frames | 53 % | 42 % | 40 % |
| Losses within 40 px of the image border | 7 % | 7 % | 21 % |
| Length of the loss (median frames; share of 1–2 frames) | 2 (59 %) | 2 (64 %) | 6 (39 %) |

- **In a swipe, the hand is lost when it moves fast, not when it leaves the image.** Just before a loss, the hand moves 4–5 times faster than usual. Only 7 % of the losses are near the border, and most last 1–2 frames (33–67 ms). This is motion blur: at 30 fps, a fast flick smears the hand over many pixels. It is one reason why the swipe detector finds only 42 % of the throws of the test people (task 18). No filter can recover these frames: there are no landmarks to smooth.
- **Between gestures, the hand leaves the view.** In the no_gesture segments, losses are longer (median 6 frames), and three times as many are near the border: the hand is lowered out of the image.
- **Live** (task 22): in the typing sessions, a hand was in view in 1–13 % of the frames; in the mixed sessions, in 54–95 %. The camera with 15 fps (Khue) gave the same recall as the others, but twice the delay. A dim room can lower both the frame rate of a laptop webcam (longer exposure) and, as the HaGRID table shows, the share of hands found.

### 3.4 What this means for the report

1. Report the classifier accuracy as **98.9 % on hands with correct landmarks (96.1 % with the 300 wrong-hand landmarks)**, and explain the difference in one sentence (Sec. 3.1). The model ranking does not change.
2. The **typical classifier error is a missed gesture** (gesture → no_gesture), which is safe. The only swapped pair is **call ↔ like**.
3. The **typical live error is a false play/pause** from an open hand during normal activity. Offline, the resting second hand is a small risk (0.4 %, Sec. 3.1). The change to test is therefore the frame count (figure 7) rather than the hand choice.
4. **MediaPipe** loses hands that are **small, dark or moving fast**. Static gestures held in front of a laptop camera are the easy case. Swipes are the hard case.

## 4. Limits

- The wrong-hand check uses the position of the landmarks only. A hand found by the whole-image retry that happens to lie inside the crop counts as its own hand.
- The causes of the missed gestures (blur, cut off, side view) come from looking at a random sample of 16 crops, not from a measurement.
- Brightness is the mean grey level of the box, which includes background. Hand size and brightness are not separated.
- The IPN speed is that of the middle knuckle, in pixels of 640 × 480 video, measured only in frames where the hand was found. The speed in the lost frames themselves is unknown.
- The live label shares count every frame with a hand, including the hand being raised and lowered.
