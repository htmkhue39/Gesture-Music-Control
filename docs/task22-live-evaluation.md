# Task 22: Live evaluation

> Use the demo during normal computer use and count the false commands per minute. Measure the
> delay from gesture to command. End: false activations per minute and delay, ready for the report.

Code: `src/live_eval.py` (measures), `scripts/live_eval.py` (analysis of a folder of logs), the
`--log` option of `scripts/gesture_control.py` (task 16). Tests: `tests/test_live_eval.py`.
Logs: `results/task22_logs/`. Output: `results/task22_sessions.csv`, `task22_delays.csv`,
`task22_replay.csv`.

```bash
# 1. record (each person, on their own laptop; protocol below)
python scripts/gesture_control.py --dry-run --log results/task22_logs/linh_normal_typing.csv
python scripts/gesture_control.py --dry-run --log results/task22_logs/linh_palm.csv
# 2. analyse all logs in the folder
python scripts/live_eval.py
```

## 1. What is measured

The demo runs unchanged (default model, threshold 0.75, 6 frames) in `--dry-run`: it decides
exactly as in normal use but prints the command instead of pressing the key, so the music and
the volume are not disturbed during the tests. `--log` writes one row per frame:
`frame, time_ms, label, confidence, command, capture_ms` (`capture_ms`: when the program
received the frame from the camera, `time_ms`: when it was classified).

| Measure | Definition |
| --- | --- |
| **False activations per minute** | Commands in the normal-use sessions (nobody gestures on purpose), divided by the minutes of those sessions. A held like or dislike repeats its key press; the repeats are counted separately as key presses, not as extra activations. |
| **Recall** | In the gesture sessions: attempts that fired the right command / attempts. |
| **Wrong commands** | In the gesture sessions: commands other than the one shown. |
| **Delay** | From the moment the program receives the first frame of the gesture (the first frame of the unbroken run of frames classified as that gesture, at any confidence) to the moment the command is issued. It contains the decision rule's wait (6 frames) and the processing time. |

The delay does not contain the camera's own latency (from light to the frame reaching the
program, including any frames buffered by the driver) or the player's
reaction to the key; neither can be measured with the laptop alone. The decision rule counts
frames, so the delay depends on the frame rate, which is reported per session.

## 2. Protocol

Each of the three of us records on their own laptop: the usual place, the usual light, nothing
special. Check first that the demo works (`--dry-run`, README "Usage"). The demo window must
stay open (it can be behind other windows); press `q` or `Esc` in it, or close it, to stop.
File names matter: `<person>_<kind>[_<detail>].csv`, lowercase, no spaces.

**A. Normal use, about 10 minutes per person (false activations)**

| File | What you do | Length |
| --- | --- | --- |
| `<person>_normal_typing.csv` | Ordinary work: type, use the mouse or touchpad, read, scroll. Working on the report is perfect. | 5 min |
| `<person>_normal_mixed.csv` | Hands busy near the face and the keyboard: drink, touch your face and hair, hold or use your phone, talk with your hands, stretch, rest your chin on your hand. | 5 min |

Do not make the control gestures on purpose, and do not avoid them either: if a thumbs-up or a
phone gesture happens naturally, it is part of the result.

**B. Gestures, 10 attempts per gesture (recall and delay)**

One file per gesture: `<person>_palm.csv`, `<person>_like.csv`, `<person>_dislike.csv`,
`<person>_peace.csv`, `<person>_call.csv`. In each file, 10 times:

1. Rest your hand (on the desk or keyboard) for about 2 seconds.
2. Raise it and show the gesture, palm side to the camera, as you would in the demo.
3. Hold it until the command appears in the terminal or on the panel, or for about 3 seconds
   if nothing comes (that attempt is a miss). For like and dislike, lower the hand after the
   first command.

Count the attempts. If you lose count, record that file again: the analysis assumes 10 per file
(`--attempts N` changes it for all files).

**Sharing.** The logs contain only labels, confidences and times, no images, so they can be
committed (`results/task22_logs/`, about 70 KB per minute). Each person commits their own logs;
anyone can then run the analysis on all of them.

## 3. Analysis

```bash
python scripts/live_eval.py                 # all logs in results/task22_logs/
python scripts/live_eval.py --attempts 8    # if every gesture file has 8 attempts
```

It prints the table for the report and writes:

- `results/task22_sessions.csv`: one row per log. All: `minutes`, `fps`, `hand_share` (frames with
  a hand), `logged_mismatches`. Normal use: `events` (false activations), `events_per_min`,
  `key_presses`, `presses_per_min`, `events_<command>`. Gestures: `hits`, `recall`, `extra`
  (an attempt that fired twice), `wrong`, `wrong_commands`, `delay_median_ms`, `delay_p90_ms`.
- `results/task22_delays.csv`: one row per right command in the gesture logs (`delay_frames`,
  `delay_ms`), for a histogram.
- `results/task22_replay.csv`: the same logs replayed through the decision rule with
  thresholds 0.5–0.9 and 3–12 frames (`chosen` marks the demo's setting): false activations per
  minute, recall and delay for each. This is the trade-off task 24 studies; here it is a check
  that the default is reasonable.

**Checks built in.** Activations are found by replaying the logged predictions through the
decision rule (`src/decision.py`) with repeats switched off; `logged_mismatches` compares a
replay with the default settings with the commands the demo actually logged (0 = the session
ran with the default settings). Logs from before `capture_ms` was added still work; their
delays then start when the first frame was classified, so they leave out its processing time.

## 4. Results

Recorded by the three of us, December 2026: 21 logs, 30.5 minutes of normal use and 150
gesture attempts. All logs ran with the default settings (`logged_mismatches` = 0 everywhere)
and all have `capture_ms`.

*Table 4. Live results per person (default settings: threshold 0.75, 6 frames).*

| | Linh | Khue | Nhi | All |
| --- | ---: | ---: | ---: | ---: |
| Normal use, minutes | 9.9 | 10.3 | 10.3 | 30.5 |
| False activations (typing + mixed) | 0 + 0 | 0 + 3 | 2 + 6 | 11 |
| False activations per minute | 0.00 | 0.29 | 0.78 | **0.36** |
| Recall (right command per attempt) | 50/50 | 50/50 | 50/50 | **150/150** |
| Wrong commands per attempt | 0 | 0 | 0 | **0** |
| Delay, median (ms) | 234 | 360 | 185 | **234** |
| Delay, 90th percentile (ms) | 266 | 427 | 230 | **362** |
| Frames per second | 29–30 | 15 | 27–30 | 15–30 |

Summary printed by `python scripts/live_eval.py`:

```
Normal use (every command is false)
  file                                 min   fps  hand  events   /min
  khue_normal_mixed.csv                5.2  15.0   65%       3   0.58
  khue_normal_typing.csv               5.1  14.9    1%       0   0.00
  linh_normal_mixed.csv                5.0  29.0   95%       0   0.00
  linh_normal_typing.csv               4.9  29.6    1%       0   0.00
  nhi_normal_mixed.csv                 5.1  29.1   54%       6   1.17
  nhi_normal_typing.csv                5.2  26.8   13%       2   0.39
  total 30.5 min: 0.36 false commands per minute (0.36 key presses per minute, volume repeats included)

Gestures
  file                                  hits  wrong  extra  median ms  p90 ms
  khue_call.csv                       10/10       0      0        359     368
  khue_dislike.csv                    10/10       0      0        361     398
  khue_like.csv                       10/10       0      0        362     694
  khue_palm.csv                       10/10       0      0        359     436
  khue_peace.csv                      10/10       0      0        361     368
  linh_call.csv                       10/10       0      0        226     277
  linh_dislike.csv                    10/10       0      0        250     272
  linh_like.csv                       10/10       0      0        234     299
  linh_palm.csv                       10/10       0      1        219     235
  linh_peace.csv                      10/10       0      0        204     267
  nhi_call.csv                        10/10       0      0        192     202
  nhi_dislike.csv                     10/10       0      0        200     238
  nhi_like.csv                        10/10       0      0        182     201
  nhi_palm.csv                        10/10       0      0        189     202
  nhi_peace.csv                       10/10       0      0        182     222
  total: 100% of 150 attempts fired the right command, 0.00 wrong commands per attempt
  delay over 151 commands: median 234 ms, 90th percentile 362 ms
```

**Which commands fire by mistake.** 10 of the 11 false activations are play/pause (palm), one
is previous (call). 9 happened in the mixed sessions, where a hand was in view 54–95 % of the
time; 2 in Nhi's typing session, the only typing session with a hand in view for more than 1 %
of the time (13 %). The false palms were confident (0.81–0.96 on the frame that fired), so an
open hand during normal activity really looks like the palm gesture to the classifier. This
matches the likely cause named in task 11–12: a relaxed open hand looks like palm. The logs do
not say which hand it was or what the person was doing, so we cannot tell whether it was a
second hand.
The rate differs a lot between people: Linh had a hand in view 95 % of her mixed session and
no false activation, Nhi 8 in 10 minutes. With 11 events in total, the overall rate is only
known roughly: 0.18–0.65 per minute (95 % Poisson interval), that is one false command every
1.5 to 5.6 minutes of normal use, or every 3 minutes on average.

**Recall.** Every one of the 150 attempts fired the right command and no attempt fired a wrong
one; with 150 attempts the true recall is at least 98 % (95 % confidence). One of Linh's palm
attempts fired play/pause twice (`extra`), which toggles the music back. These are deliberate
gestures facing the camera, the best case (Sec. 5).

**Delay.** The median delay is what the decision rule predicts: the command fires on the 6th
frame of the gesture, 5 frame intervals after its first frame, plus the processing of that
frame (median 16–21 ms per frame, `time_ms − capture_ms`). At 30 fps this gives
5 × 33 + 20 ≈ 185 ms (Nhi: 185 ms); at 15 fps, 5 × 67 + 20 ≈ 355 ms (Khue: 360 ms). In 28 of
Linh's 51 gestures the first one or two frames were classified correctly but below the
threshold, which adds a frame or two: a median of 6 intervals, hence 234 ms.
So the delay is set by the frame rate of the camera and the 6-frame wait, not by the model:
Khue's camera delivered 15 fps, which doubled her delay.

**Replay** (`results/task22_replay.csv`, same logs, other settings):

| Threshold | Frames | False per min | Recall | Wrong per attempt | Delay median / p90 (ms) |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0.5 | 3 | 1.67 | 100 % | 0.040 | 102 / 161 |
| 0.75 | 4 | 0.53 | 100 % | 0.007 | 171 / 228 |
| **0.75** | **6** | **0.36** | **100 %** | **0** | **234 / 362** |
| 0.8 | 6 | 0.26 | 99.3 % | 0 | 234 / 365 |
| 0.75 | 8 | 0.13 | 99.3 % | 0 | 312 / 495 |
| 0.9 | 12 | 0.03 | 87.3 % | 0 | 469 / 763 |

The decision rule does real work: with a low threshold and 3 frames, the same predictions give
4.6 times more false activations and 4 % wrong commands. Waiting 8 frames instead of 6 would
cut the false activations to about a third (0.13 per minute, 4 in 30.5 minutes) for one missed
attempt in 150 and about 80 ms more delay. Task 24 studies this trade-off
(`docs/task24-smoothing-threshold.md`); the demo keeps the default. The replay underestimates the
recall of the stricter settings: we lowered the hand soon after the command came at 6 frames, and with a slower rule we would have
held it longer.

## 5. Limits

- Three people, one laptop each, one session each: the numbers show the order of magnitude,
  not a precise rate. Report the per-person values, not only the total.
- The gesture sessions are deliberate gestures facing the camera; casual use will be less clean.
- The gesture onset is taken from the classifier, so a hand that is still turning into the
  gesture before the classifier recognizes it is not counted in the delay.
- Camera latency and the player's reaction are not included (Sec. 1).
