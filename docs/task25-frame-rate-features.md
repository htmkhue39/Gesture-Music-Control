# Task 25: Frame rate and feature set

> Lower the frame rate and compare raw coordinates with geometric features in the live pipeline. End: a short table showing each effect.

Code: `scripts/rate_feature_study.py`, with `src/replay.py`. Tests: `tests/test_replay.py`. Output: `results/task25_*`.

```bash
python scripts/rate_feature_study.py              # ~2 min (needs data/ of tasks 5, 6, 9, 10 and 13)
python scripts/rate_feature_study.py --only-live  # only the frame rate on our logs, no data/ needed
```

**Short answer.** The frame rate matters because the rule counts frames: at 15 fps the same 6 frames take twice as long. Counting time instead of frames keeps the delay at about 200 ms down to 10 fps. For the features, normalized coordinates (`ux`) and geometric features give about the same number of false commands. `ux` is slightly more accurate and faster to compute, so the demo's choice stands.

## 1. Frame rate

**Method.** Linh's and Nhi's logs were recorded at about 30 fps. We keep every 2nd, 3rd, 4th or 6th frame, which gives 15, 10, 7.5 and 5 fps, and replay the decision rule. The result is the average over all starting frames. The IPN non-gesture video (113.8 minutes, 50 people) is treated the same way. Khue's camera really delivered 15 fps, so those logs check the simulation. Two rules are compared:

- **Always 6 frames**: the demo.
- **Always about 200 ms**: the frame counts are recomputed for each frame rate (6, 3, 2, 2 and 1 frames; re-arm after about 100 ms).

*Table 1. Effect of the frame rate (threshold 0.75).*

| Rule | fps | Frames | Delay median / p90 (ms) | Recall | False per min, our use | False per min, IPN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **6 frames (demo)** | **30** | **6** | **203 / 265** | **100 %** | **0.40** | **1.87** |
| | 15 | 6 | 391 / 468 | 99.0 % | 0.17 | 0.86 |
| | 10 | 6 | 593 / 671 | 77.3 % | 0.13 | 0.48 |
| | 7.5 | 6 | 781 / 866 | 61.8 % | 0.07 | 0.35 |
| | 5 | 6 | 1,141 / 1,277 | 20.7 % | 0.00 | 0.20 |
| About 200 ms | 15 | 3 | 193 / 237 | 100 % | 0.52 | 2.17 |
| | 10 | 2 | 172 / 234 | 100 % | 0.65 | 2.53 |
| | 7.5 | 2 | 230 / 297 | 100 % | 0.47 | 1.92 |
| | 5 | 1 | 125 / 205 | 100 % | 1.11 | 3.89 |
| *Khue's camera, 6 frames* | *15* | *6* | *360 / 427* | *100 %* | *0.29* | |
| *Khue's camera, 200 ms* | *15* | *3* | *161 / 227* | *100 %* | *0.29* | |

![Frame rate](../results/task25_frame_rate.png)

**Findings.**

1. **With a fixed number of frames, the delay doubles when the frame rate halves**: 203 ms at 30 fps, 391 ms at 15 fps. Khue's real 15 fps camera gave 360 ms, so the simulation is close.
2. **Fewer false commands at low frame rates are only the effect of the longer wait.** Six frames at 10 fps are 0.6 seconds, and few wrong hands stay that long.
3. **With a fixed time, the delay stays between 170 and 230 ms down to 7.5 fps and no gesture is missed.** False commands rise a little (IPN: 1.87 at 30 fps, 2.17 at 15 fps), because fewer frames have to agree. At 5 fps one frame decides alone: the false commands double, and 2.8 % of the attempts also fire a wrong command.
4. **What to do on a slow camera**: `--min-frames 3` at 15 fps. On Khue's logs this cuts the delay from 360 to 161 ms, with the same 3 false commands in 10 minutes and no missed gesture. A later version could give the rule a time instead of a number of frames.

The recall of the 6-frame rule at 10 fps and below is too pessimistic: the hand was lowered soon after the command came at 30 fps, and a user of a slow camera would hold it longer.

## 2. Feature set

**Method.** Our live logs hold no landmarks, so other features cannot be replayed on them. We therefore put each feature set through the same pipeline on data that has landmarks. For each set we train the demo's classifier (RBF SVM, C = 10, γ = scale, all 10,111 HaGRID hands) and measure:

- **False commands**: the full pipeline (landmarks, features, classifier, decision rule with 0.75 and 6 frames) on the IPN non-gesture video.
- **Gestures counted**: the share of HaGRID gesture hands that get the right label with a confidence of at least 0.75, 5-fold cross-validation by person. This replaces the live recall. It uses the 9,811 hands with their own landmarks (task 26).
- **Time**: features and classifier for one hand, median of 400 hands on one laptop.

*Table 2. Effect of the feature set.*

| Features | Accuracy, all hands | Accuracy, own landmarks | Gestures counted | False per min, IPN (95 % interval) | Difference to ux (95 % interval) | Time per hand (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ux: coordinates, not rotated (demo)** | **96.1 %** | **98.9 %** | **97.9 %** | **1.92 (1.39–2.57)** | | **0.72** |
| nx: coordinates, rotated upright | 95.5 % | 98.3 % | 97.1 % | 3.19 (2.22–4.33) | +1.27 (0.30 to 2.34) | 0.72 |
| nx + angle | 96.0 % | 98.8 % | 97.7 % | 2.59 (1.75–3.53) | +0.67 (−0.21 to 1.54) | 0.73 |
| geom: distances and joint angles | 95.9 % | 98.6 % | 96.9 % | 1.98 (1.22–2.85) | +0.05 (−0.86 to 0.99) | 1.02 |

**Findings.**

1. **Coordinates and geometric features are equally good at staying quiet**: 1.92 against 1.98 false commands per minute, far within the noise.
2. **They make different mistakes.** With `ux`, 134 of the 219 false commands are play/pause (palm). With `geom`, 158 of 225 are volume down (dislike), probably hands that point down.
3. **`ux` keeps slightly more real gestures** (97.9 against 96.9 %) and needs about 0.3 ms less per hand. Neither time matters next to the 16–21 ms that the whole frame takes (task 22), most of it MediaPipe.
4. **Removing the direction is the only clear loss.** `nx` cannot see where the hand points and gives 1.7 times the false commands of `ux`. This agrees with tasks 11 and 12.

The demo keeps `ux`.

## 3. Limits

- The lower frame rates are simulated by dropping frames. MediaPipe still tracked the hand at 30 fps. A camera that is really slow also blurs fast hands and gives the tracker less help; Khue's logs show this is not a problem at 15 fps for static gestures. Below 15 fps we have no real recording.
- The live columns rest on 8 false commands (Linh and Nhi) and 3 (Khue).
- The feature comparison has no live recall or delay for `geom` and `nx`: that needs new recordings.
- "Raw coordinates" are the normalized coordinates of task 9. Coordinates without any normalization were not trained, because they depend on where the hand is in the image.
- The model is trained again here, with the same settings as the demo's. For `ux` it gives 219 false commands on IPN; the saved model of the demo gives 213 (task 24). The landmark table was extracted again on this laptop, and its values differ very slightly from the table the demo's model was trained on, which moves a few confidences across 0.75.
