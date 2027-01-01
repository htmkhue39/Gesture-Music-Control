# Task 27: Final code version and backup video

## Final version

The final code is tagged `v1.0` on `main`. After the tag only bug fixes are merged, each with a test.

- Settings: confidence threshold 0.75, 6 frames in a row, highest hand. These are the settings of the live evaluation (task 22). Task 24 found fewer false commands with `--threshold 0.85`, but only in a replay, so the default stays.
- Both models are in git, so the demo runs without downloading the datasets.
- Tests: 282 pass and 1 is skipped without `data/`.

Bugs fixed after the live evaluation:

- The window no longer shows a command when the key press was refused.
- Frames before and after a camera gap of more than 0.5 s no longer count as one gesture.
- Invalid landmarks (NaN or infinite) count as no hand instead of stopping the program.
- `extract_landmarks.py` no longer stores the landmarks of another hand (task 26, Sec. 3.1).

The landmark tables and the model were not rebuilt after the last fix and still contain 300 such hands. Training without them changes the accuracy by less than 0.1 point.

## Backup video

A 90-second screen recording, in case the live demo fails during the presentation. `--hide-camera` shows only the hand skeletons, so no face is recorded:

```bash
python scripts/gesture_control.py --hide-camera
```

Record the whole screen with the music player next to the demo window. Show each gesture once (palm twice, to pause and play), hold like and dislike to change the volume step by step, then raise both hands to show that only the higher one is used.

Before sharing, check that no face, notification or private window is visible. The video goes in the team's shared folder, not in git.
