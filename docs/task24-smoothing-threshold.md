# Task 24: Smoothing window and decision threshold

> Change the smoothing window and the decision threshold and see how false activations and delay change. End: a plot or table for each setting.

Code: `src/replay.py` (replay, smoothing, scores), `scripts/settings_study.py` (tables and figures). Tests: `tests/test_replay.py`. Output: `results/task24_*`.

```bash
python scripts/settings_study.py             # ~2 min (needs data/sequences from task 13)
python scripts/settings_study.py --no-ipn    # only our live logs, no data/ needed
python scripts/settings_study.py --limit 100 # quick test on 100 IPN clips
```

**Short answer.** The threshold is the cheapest setting to change. Going from 0.75 to 0.85 cuts the false commands by about a third on IPN video (1.87 to 1.19 per minute) and from 11 to 4 in our own recordings. The median delay stays the same (234 and 235 ms). The price is 2 missed gestures in 150. Extra smoothing of the predictions brings nothing that the 6-frame rule does not already give.

## 1. Method

**Settings.** Each is changed alone; the others stay at the demo's values (threshold 0.75, 6 frames, no extra smoothing).

| Setting | Meaning | Values |
| --- | --- | --- |
| Threshold | Lowest confidence for a frame to count | 0.5–0.95 |
| Frames in a row | How many counted frames of the same label are needed (`min_frames`). This is the demo's own smoothing window | 1–12 |
| Smoothing window | Extra step before the rule: for each label, the mean confidence over the last W frames. A frame without that label counts as 0. The label with the highest mean wins | 1–15 frames |
| Landmark filter | Extra step before the classifier: the filters of tasks 13 and 14 on the landmarks | moving average 3–15, 1€ |

280 combinations of the first three were also run, to compare settings that have the same delay.

**Data.**

- **Our live logs** (task 22): 30.5 minutes of normal use and 150 gesture attempts by three people. They give false commands, missed gestures, wrong commands and delay. The logged predictions are replayed through the decision rule, as in task 22.
- **IPN non-gesture video**: 1,305 clips, 113.8 minutes, 50 people, landmarks from task 13, classified by the demo's model. None of our five gestures is performed on purpose there, so every command is false. We added it because our logs have only 11 false commands, too few to compare settings.

**Measures.**

- Delay is counted from the first frame that shows the gesture with the default settings. This start is the same for every setting, so a slower rule cannot hide its delay.
- 95 % intervals: Poisson for our logs; for IPN, a bootstrap over people, because the clips of one person are alike.
- In IPN, a hold that began before the annotated segment is ignored, because it belongs to the gesture before it.

Volume repeats are not counted, as in task 22. At the default setting the replay gives exactly the numbers of task 22.

## 2. One setting at a time

![One setting at a time](../results/task24_settings.png)

*Table 1. Confidence threshold (6 frames, no smoothing).*

| Threshold | False per min, our use | False per min, IPN | Missed, of 150 | Delay median / p90 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 1.08 | 3.66 | 0 | 204 / 361 |
| 0.6 | 0.82 | 2.82 | 0 | 219 / 361 |
| 0.7 | 0.62 | 2.16 | 0 | 230 / 361 |
| **0.75 (demo)** | **0.36** | **1.87** | **0** | **234 / 362** |
| 0.8 | 0.26 | 1.54 | 1 | 234 / 365 |
| 0.85 | 0.13 | 1.19 | 2 | 235 / 375 |
| 0.9 | 0.13 | 0.87 | 2 | 266 / 424 |
| 0.95 | 0.00 | 0.33 | 28 | 357 / 551 |

*Table 2. Frames in a row (threshold 0.75, no smoothing).*

| Frames | False per min, our use | False per min, IPN | Missed, of 150 | Wrong commands | Delay median / p90 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.07 | 7.35 | 0 | 14 | 30 / 63 |
| 2 | 1.08 | 4.74 | 0 | 5 | 91 / 109 |
| 3 | 0.66 | 3.50 | 0 | 2 | 125 / 169 |
| 4 | 0.53 | 2.78 | 0 | 1 | 171 / 228 |
| **6 (demo)** | **0.36** | **1.87** | **0** | **0** | **234 / 362** |
| 8 | 0.13 | 1.33 | 1 | 0 | 312 / 495 |
| 10 | 0.10 | 1.05 | 2 | 0 | 375 / 628 |
| 12 | 0.07 | 0.76 | 7 | 0 | 438 / 762 |

*Table 3. Smoothing window of the predictions (threshold 0.75, 6 frames).*

| Window | False per min, our use | False per min, IPN | Missed, of 150 | Delay median / p90 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| **1 (demo)** | **0.36** | **1.87** | **0** | **234 / 362** |
| 3 | 0.33 | 1.59 | 1 | 281 / 494 |
| 5 | 0.23 | 1.39 | 2 | 344 / 625 |
| 7 | 0.16 | 1.21 | 3 | 391 / 694 |
| 9 | 0.13 | 1.03 | 6 | 453 / 827 |
| 15 | 0.07 | 0.72 | 37 | 594 / 1,094 |

*Table 4. Filter on the landmarks, before the classifier (IPN only; our logs hold no landmarks).*

| Filter | False per min | Change against no filter (95 % interval) |
| --- | ---: | ---: |
| None (demo) | 1.87 | |
| Moving average 3 | 1.86 | −0.01 (−0.14 to 0.13) |
| Moving average 5 | 1.85 | −0.02 (−0.19 to 0.18) |
| Moving average 9 | 1.64 | −0.23 (−0.49 to −0.03) |
| Moving average 15 | 1.42 | −0.46 (−0.76 to −0.22) |
| 1€ (task 14) | 1.90 | +0.03 (−0.09 to 0.15) |

The full tables with intervals: `results/task24_settings.csv`, `results/task24_landmark_smoothing.csv`.

## 3. Findings

1. **Threshold: up to 0.85 it costs almost no delay.** During a held gesture the confidence is usually well above 0.85, so the same frames count and the command comes at the same time. False commands are less sure, so they drop out. On IPN, 0.85 gives 0.69 fewer false commands per minute than 0.75 (95 % interval 0.39 to 1.07). Above 0.9, real gestures are lost: 28 of 150 at 0.95.
2. **Frames in a row: every frame costs one frame of delay.** With 1 frame, 14 wrong commands appear, for example while the hand opens. From 6 frames there are none. The 8 frames suggested in task 26 cut the false commands (IPN: 0.54 per minute fewer, interval 0.32 to 0.83), but add about 80 ms at 30 fps and 130 ms at 15 fps.
3. **Extra smoothing of the predictions is not worth it.** On top of the 6 frames it adds more delay than it saves false commands. A 9-frame window reaches the false rate of the 10-frame rule on IPN, but at 453 instead of 375 ms.
4. **Smoothing instead of the 6-frame rule is as good, not better.** The figure below shows the best settings of each kind. A 6-frame average with threshold 0.9 and no other wait gives 1.13 false commands per minute on IPN at 230 ms; frames in a row with threshold 0.85 give 1.19 at 235 ms. The difference is within the noise (interval −0.13 to 0.02).
5. **Smoothing the landmarks hardly helps.** The 1€ filter and short averages change nothing. The false commands come from hands that really look like a gesture for a while, not from shaking landmarks. Only 9 frames or more help, and such a filter is late by several frames (task 14).

![Best settings of each kind](../results/task24_frontier.png)

## 4. Which setting to use

| Setting | False per min, our use (95 % interval) | False per min, IPN (95 % interval) | Missed | Delay median / p90 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 0.75, 6 frames (demo) | 0.36 (0.18–0.65) | 1.87 (1.35–2.50) | 0 | 234 / 362 |
| **0.85, 6 frames** | 0.13 (0.04–0.34) | 1.19 (0.87–1.51) | 2 | 235 / 375 |
| 0.75, 8 frames | 0.13 (0.04–0.34) | 1.33 (0.97–1.74) | 1 | 312 / 495 |
| 0.9, 4 frames | 0.23 (0.09–0.47) | 1.23 (0.90–1.58) | 2 | 196 / 292 |

**We suggest 0.85 with 6 frames** if the false commands disturb. It needs no code change:

```bash
python scripts/gesture_control.py --threshold 0.85
```

The default stays 0.75, because the code is frozen (task 27) and the live evaluation (task 22) was recorded with it. Both misses at 0.85 are *like* gestures by Khue, on the 15 fps camera, where 6 frames already take twice as long.

## 5. Limits

- **This is a replay, not a new live test.** People adapt: with a stricter rule they would hold the gesture longer. In our recordings the hand went down soon after the command came at 6 frames, so the misses of the stricter settings are overestimated.
- Our logs have 11 false commands from three people. Their intervals overlap for all settings near the demo's. The order of the settings rests on the IPN video.
- We looked at many settings on the same recordings, so the best one looks a little better than it is. The IPN video, which was not used to choose the demo's settings, shows the same trend.
- The IPN rate (1.87) is higher than ours (0.36) because a hand is in view about half of the time, often moving between two gestures. Use it to compare settings, not as the rate a user will see.
- The logs keep only the best label of each frame, so the smoothing window averages that label's confidence, not all six probabilities.
