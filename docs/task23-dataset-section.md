# Task 23: Report, dataset section

> Write the dataset section: the gesture list, the HaGRIDv2 subset, and our own clips and how we recorded them. End: the dataset section of the report.

The text between the two lines below is the section for the report, ready to paste. The parts in **[square brackets]** still need input: the numbers of the live evaluation and error analysis sections in the report. Where each number comes from: the notes at the end.

---

## Data

We use two public datasets and one small set of our own recordings. HaGRIDv2 gives photographs of static hand poses, which train and test the gesture classifier. IPN Hand gives videos of hand movement, which we use to study the temporal filters and the swipe detector.
Our own recordings come from using the finished demo and measure how it behaves live.

### Gestures

The system knows five control gestures and a "no gesture" class (Table 1). The gestures are HaGRIDv2 classes. Before choosing them we ran MediaPipe Hands on a small sample of images of the candidate classes, and it handled the five chosen gestures well; the full subset later confirmed this (MediaPipe found the hand in 96–99 % of the images, Table 2). Three more HaGRIDv2 classes (ok, rock and stop) were downloaded as backups in case a chosen gesture
failed, and were not needed. The "no gesture" class contains every hand that should not send a command. Two IPN Hand classes, throw left and throw right, are used for the swipe detector, an extra that the demo does not use.

*Table 1. Gestures and commands.*

| Gesture | Description | Command |
| --- | --- | --- |
| palm | open hand, fingers apart, palm to the camera | play / pause |
| like | thumb up | volume up (repeats while held) |
| dislike | thumb down | volume down (repeats while held) |
| peace | index and middle finger up (V sign) | next track |
| call | thumb and little finger out | previous track |
| no_gesture | any other hand pose, including a resting second hand | none |

### HaGRIDv2 subset

HaGRIDv2 (Nuzhdin et al., 2024) contains 1,086,158 Full HD photographs of 65,977 people, labelled with 33 gesture classes and a no_gesture class. Each annotated hand has a bounding box and a label; a resting second hand in a gesture image is labelled no_gesture. The images are under a variant of the CC BY-SA 4.0 licence. The full dataset is about 1.5 TB, so we took a sample of under 1 % of it:

- **1,500 images per class** for the five gestures and the no_gesture class (9,000 images). The sample is drawn one person at a time, so each gesture image comes from a different person. Only the selected images were read from the class archives on the HaGRID server, instead of downloading whole archives, and the images were resized to at most 1,280 pixels on their longer side.
- **Resting second hands.** In many gesture images the other hand of the person rests in view, and HaGRID labels it no_gesture. Up to 300 such hands per gesture class were added to the no_gesture class (1,373 hands), with no extra download. They matter because a resting hand next to a gesturing one is exactly what the live camera sees.

**Landmarks.** MediaPipe Hands (Zhang et al., 2020; Hand Landmarker of MediaPipe 1.2.3) is run on a square crop of 1.5 times the larger side of each annotated hand box. When it finds no hand in the crop, it is run again on the whole image. Nothing is trained at this stage. The landmarks are stored in pixels, together with the label and the person. As a check, our
landmarks differ from the landmarks shipped with HaGRID (also made with MediaPipe) by 1–3 % of the hand size on average (median per class).

*Table 2. HaGRIDv2 subset. "Hand found": share of the selected hands for which MediaPipe returned landmarks; only these hands are used.*

| Class | Hands selected | People | Hand found | Hands used |
| --- | ---: | ---: | ---: | ---: |
| palm | 1,500 | 1,500 | 98.9 % | 1,484 |
| like | 1,500 | 1,500 | 96.4 % | 1,446 |
| dislike | 1,500 | 1,500 | 96.1 % | 1,442 |
| peace | 1,500 | 1,500 | 97.7 % | 1,466 |
| call | 1,500 | 1,500 | 97.7 % | 1,466 |
| no_gesture (class images) | 1,500 | 1,387 | 98.7 % | 1,480 |
| no_gesture (resting second hands) | 1,373 | 1,238 | 96.6 % | 1,327 |
| **Total** | **10,373** | **7,709** | **97.5 %** | **10,111** |

The 10,111 hands come from 7,541 different people. The no_gesture class is the largest (2,807 hands), which suits its role: it must cover every hand that is not a command.

The whole-image retry had a flaw that we found only in the error analysis (Section **[error analysis]**): it kept the best hand anywhere in the image, which may be the other hand of the person. For 300 of the 10,111 hands (3.0 %), 239 of them resting second hands, the stored landmarks belong to the other hand. Counting only hands found with their own landmarks, MediaPipe found 94.6 % of the selected hands instead of 97.5 %. The extraction code is now fixed, but we did not rebuild the data and kept these hands, because retraining without them changes the model's accuracy by less than 0.1 point, and report the classifier results both with and without them.

### IPN Hand subset

IPN Hand (Benitez-Garcia et al., 2021) is a video dataset for continuous gesture recognition: 200 videos of 50 people, 640 × 480 pixels at 30 frames per second, with every gesture segment annotated. It is under the CC BY 4.0 licence. We use three of its classes (Table 3): G05 "throw left" and G06 "throw right" (a flick of the hand to one side, our swipes) and D0X, the non-gesture segments in which the person moves naturally between gestures.

Each annotated segment becomes one clip, with 15 extra frames (0.5 s) before and after it. Every frame of a clip is passed through MediaPipe in video mode, so each of the 63 landmark coordinates becomes a time signal at 30 Hz. Frames without a hand are kept as gaps. These clips are used to measure the jitter and delay of the filters and to tune and test the swipe
detector.

*Table 3. IPN Hand subset (all 200 videos, 50 people).*

| Label | IPN class | Clips | Frames in segments | Median segment length | Frames with a hand |
| --- | --- | ---: | ---: | ---: | ---: |
| throw_left | G05 Throw left | 200 | 13,465 | 2.0 s | 94.8 % |
| throw_right | G06 Throw right | 200 | 13,106 | 1.9 s | 93.8 % |
| no_gesture | D0X Non-gesture | 1,305 | 204,786 | 3.4 s | 47.1 % |

In about half of the non-gesture frames no hand is found. This is the data, not a detection failure: between gestures the hand is often lowered below the camera or out of view.

### Our own recordings

We planned to record our own video clips of the gestures and of normal activities, because the video datasets we considered, IPN Hand and Jester (Materzynska et al., 2019), contain neither peace nor call. In the end this was not needed: the five gestures are recognized from single frames, so the classifier learns them from HaGRIDv2 photos, and IPN Hand already provides swipes and natural non-gesture movement from 50 people. We therefore did not record video. Our own data come from using the finished demo instead (Section **[live evaluation]**). Each of us ran the demo with their own laptop webcam, in their usual place and light, and logged every frame: the predicted class, its confidence, the command sent and the time. No images are stored, so no faces are recorded or published.

- **Normal use** (false activations): about 5 minutes of typing, using the mouse and reading, and about 5 minutes with the hands busy near the face and the keyboard (drinking, touching the face, using a phone, talking with the hands), without making the control gestures on purpose.
- **Gestures** (recall and delay): each of the five gestures shown 10 times, with the hand lowered in between.

In total: 30.5 minutes of normal use and 150 gesture attempts from three people (21 logs, about 55,000 frames). Two of the webcams delivered 27–30 frames per second, the third 15.

### How the data are split

No person appears on both the training and the test side of any result.

- **HaGRIDv2:** the classifiers are compared with 5-fold cross-validation grouped by person (a person's hands, including their resting second hand, are always in the same fold). The final model is then trained on all 10,111 hands.
- **IPN Hand:** we keep the dataset's own split by person. The swipe detector is tuned on the 148 videos of 37 people and tested once on the 52 videos of the other 13.
- **Our recordings** are a fully independent test: other people, other cameras and other rooms than both datasets.

**Limits of the data.** HaGRIDv2 photos are posed, and our sample has mostly one photo per person and class. IPN Hand has 50 people. Our recordings come from only three people.

---

## Notes for the team

**Sources of the numbers** (all reproducible from `data/`, which is not in git):

| Numbers | File or command |
| --- | --- |
| Table 2, hands selected and people | `data/hagrid/download_summary.csv`; resting hands of the five gesture classes counted from `data/landmarks_raw.csv` (`source = idle_hand`, image folder = a gesture class) |
| Table 2, hand found and hands used | `data/landmarks_raw.csv` (`detected`); 10,111 hands and 7,541 people match `docs/task11-12-classifiers.md` and `docs/task15-decision-rule.md` |
| 1–3 % difference to the HaGRID landmarks | `data/landmarks_raw_summary.csv`, column `median_hagrid_diff` (mean landmark distance / hand size) |
| Table 3 | `results/task13_sequences_summary.csv` (median clip lengths: 60.5, 58 and 103 frames at 30 fps) |
| IPN split, 37 + 13 people | `data/sequences/clips.csv` (`split`), `docs/task18-swipe-detector.md` |
| HaGRIDv2 and IPN facts, licences | https://github.com/hukenovs/hagrid and https://gibranbenitez.github.io/IPN_Hand/ (read 2026-12-20) |
| Our recordings | `results/task22_sessions.csv` (`minutes`, `frames`, `fps`), made by `python scripts/live_eval.py` from `results/task22_logs/` |
| 300 wrong-hand landmarks, 94.6 % found with their own landmarks | `results/task26_wrong_hands.csv`, `python scripts/error_analysis.py` (task 26) |

**Licence:** the HaGRID GitHub page says "a variant of CC BY-SA 4.0" (with its own licence PDF), not CC BY 4.0 as in the project plan's source list. The text above uses the GitHub wording.

**Gesture choice** (Sec. "Gestures" and "Our own recordings"): from the task 4 notes. Five HaGRIDv2 gestures plus no_gesture, tested on a small sample, looked good. For video, IPN Hand and maybe Jester; neither has peace or call, hence the plan to record video ourselves.

**References used in this section** (already in the project description, except IPN Hand and Jester):

- Nuzhdin, A., Nagaev, A., Sautin, A., Kapitanov, A. & Kvanchiani, K. (2024), HaGRIDv2: 1M Images for Static and Dynamic Hand Gesture Recognition, arXiv:2412.01508.
- Benitez-Garcia, G., Olivares-Mercado, J., Sanchez-Perez, G. & Yanai, K. (2021), IPN Hand: A Video Dataset and Benchmark for Real-Time Continuous Hand Gesture Recognition, 25th International Conference on Pattern Recognition (ICPR 2020), pp. 4340–4347.
- Materzynska, J., Berger, G., Bax, I. & Memisevic, R. (2019), The Jester Dataset: A Large-Scale Video Dataset of Human Gestures, IEEE/CVF International Conference on Computer Vision Workshops (ICCVW).
- Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L. & Grundmann, M. (2020), MediaPipe Hands: On-device Real-time Hand Tracking, arXiv:2006.10214.
