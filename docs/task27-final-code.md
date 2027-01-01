# Task 27: Final code version and backup video

> Freeze the code on Dec 17 and record a short backup video of the demo (no faces published). End: the final code version and the video.

## 1. Final code version

The code is final once the `task26-27` branch is merged into `main`. After that, only bug fixes go into `main`, each with its test. Report text and figures can still change.

**State at the freeze** (checked on 2026-12-28):

- `pytest`: 253 tests pass with `data/`. A fresh clone without `data/` passes all but one, which is skipped because it needs `data/landmarks_norm.csv`.
- The trained model `models/gesture_svm.joblib` and the MediaPipe model `models/hand_landmarker.task` are in git, so the demo runs from a fresh clone without the datasets (README "Setup").
- The demo's settings are those measured in task 22: threshold 0.75, 6 frames, highest hand. Task 26 shows that waiting 8 frames would cut the false commands by two thirds. We keep 6 for the final version because the replay alone cannot show how users react to the slower command. Task 24, done after the freeze, compares the settings on more data (`docs/task24-smoothing-threshold.md`): a threshold of 0.85 (`--threshold 0.85`) cuts the false commands without adding delay. The default is unchanged, so the live results of task 22 still describe the final version.
- Changes since the end of task 22: `--hide-camera` for the backup video (below), and the analysis scripts of task 26. The demo's behaviour is unchanged.
- Known data issue, fixed in `scripts/extract_landmarks.py` but still present in the landmark tables and the demo model, which were not regenerated: 300 HaGRID hands carry the landmarks of another hand (`docs/task26-figures-errors.md`, Sec. 3.1). Retraining without them changes the accuracy by less than 0.1 point, so the model is kept.

**Tag the version** after the merge, so that the report can name the exact code:

```bash
git checkout main
git pull
git tag -a v1.0 -m "Final code version (task 27)"
git push origin v1.0
```

## 2. Backup video

A video of the demo in case the live demo fails during the presentation (no camera, bad light, no permission on the laptop). About 1–2 minutes, showing every gesture and its effect on a real music player.

**No faces.** Run the demo with `--hide-camera`. The window then shows the hand skeletons on black, not the camera image. Record the screen, not the person: the camera image never reaches the video. Do not film yourself with a phone.

```bash
python scripts/gesture_control.py --hide-camera
```

### Before recording

- Use a laptop whose camera gives about 30 fps (task 22: Linh's and Nhi's). At 15 fps the delay doubles.
- Sit in good light: MediaPipe misses dark hands (task 26, Sec. 3.3).
- Open one music player, for example YouTube Music in the browser, with a playlist of several songs so that next and previous work. Put the player window next to the demo window.
- Turn off notifications (Windows: Focus assist; macOS: Do Not Disturb) and close windows with personal content: email, chats, other tabs. The screen recording shows everything on the screen.
- Do one test run with `--dry-run --hide-camera` to check that every gesture fires.

### Recording software

| System | Tool | Notes |
| --- | --- | --- |
| Windows, macOS | [OBS Studio](https://obsproject.com) (free) | Recommended. Source "Display Capture" (macOS: "macOS Screen Capture"), output MP4. "Desktop Audio" records the music too. |
| Windows 10/11 | Xbox Game Bar, `Win + Alt + R` | Records only one window, the demo *or* the player, not both. Not recommended. |
| macOS | `Cmd + Shift + 5`, "Record Entire Screen" | No sound of the music, but the player's screen still shows each effect. |

### What to show (about 90 seconds)

| Time | Gesture | What the viewer sees |
| --- | --- | --- |
| 0:00 | none | The terminal starts the demo; the music is playing. Hands down, typing for a few seconds: no command. |
| 0:10 | palm | Music pauses. Lower the hand, palm again: it plays. |
| 0:25 | like, held | Volume goes up, step by step while the hand is held. |
| 0:35 | dislike, held | Volume goes down. |
| 0:45 | peace | Next song. |
| 0:55 | call | Previous song. |
| 1:05 | both hands, one higher | Only the higher hand is used (green); the other is grey. |
| 1:15 | `q` | The demo closes and prints the latency summary. |

Hold each gesture still, palm side to the camera, until the command appears in the panel, and lower the hand in between (README "Usage", tips).

### After recording

1. Watch the whole video: no face, no camera image, no notification, no personal window.
2. Name it `gesture-music-control-demo.mp4` and upload it to the team's shared folder. Videos are not committed: `.gitignore` blocks `*.mp4`, `*.mov` and `*.avi`.
3. Put the link in the project plan (task 27) and in the presentation slides.
