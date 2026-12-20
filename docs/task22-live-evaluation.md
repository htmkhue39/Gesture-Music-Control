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

*To fill in after the recordings: paste the summary printed by `python scripts/live_eval.py`.*

| | Linh | Khue | Nhi | All |
| --- | --- | --- | --- | --- |
| Normal use, minutes | | | | |
| False activations per minute | | | | |
| Recall (right command per attempt) | | | | |
| Wrong commands per attempt | | | | |
| Delay, median (ms) | | | | |
| Delay, 90th percentile (ms) | | | | |
| Frames per second | | | | |

Questions the results should answer for the report:

- Which commands fire by mistake, and during which activity (`events_<command>` per file)?
  Task 15 expected the idle second hand to be the main risk; the highest-hand rule
  (`pick_hand`) was chosen on HaGRID photos only.
- Is the median delay close to the expected value? At 25–30 fps, 6 frames take 200–240 ms,
  plus the processing time printed by the demo at exit.
- Does the replay show a setting with clearly fewer false activations for a small loss of
  recall or delay?

## 5. Limits

- Three people, one laptop each, one session each: the numbers show the order of magnitude,
  not a precise rate. Report the per-person values, not only the total.
- The gesture sessions are deliberate gestures facing the camera; casual use will be less clean.
- The gesture onset is taken from the classifier, so a hand that is still turning into the
  gesture before the classifier recognizes it is not counted in the delay.
- Camera latency and the player's reaction are not included (Sec. 1).
