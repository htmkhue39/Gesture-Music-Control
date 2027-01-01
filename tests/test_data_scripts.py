import csv
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from scripts import download_hagrid_subset as dl
from scripts import extract_landmarks as ex
from src.landmarks import Hand, HandDetector

FIXTURE = Path(__file__).parent / "data" / "hand.jpg"


def _rec(user, labels=("palm", "no_gesture")):
    box = [0.1, 0.2, 0.3, 0.4]
    return {"bboxes": [box] * len(labels), "labels": list(labels), "user_id": user,
            "hand_landmarks": [[[0.5, 0.5]] * 21] * len(labels)}


def test_default_classes_match_task4():
    assert dl.DEFAULT_CLASSES == ["palm", "like", "dislike", "peace", "call", "no_gesture"]
    assert dl.class_urls("call")[0].endswith("hagrid_dataset/call.zip")


def test_sample_class_spreads_over_people():
    ann = {"train": {f"a{i}": _rec("u1") for i in range(10)} | {"b0": _rec("u2"), "c0": _rec("u3")}}
    picked = dl.sample_class(ann, "palm", 3, seed=0)
    assert len(picked) == 3 and {p["user_id"] for p in picked} == {"u1", "u2", "u3"}
    assert all(p["hand_idx"] == 0 and p["source"] == "class" for p in picked)


def test_idle_hands_become_no_gesture_rows():
    ann = {"train": {"a": _rec("u1"), "b": _rec("u2", labels=("palm",))}}
    picked = dl.sample_class(ann, "palm", 2, seed=0)
    idle = dl.idle_hand_rows(picked, 10, seed=0)
    assert [(r["image_id"], r["label"], r["hand_idx"], r["source"]) for r in idle] == \
           [("a", "no_gesture", 1, "idle_hand")]


def test_zip_source_reads_stored_and_deflated(tmp_path):
    z = tmp_path / "palm.zip"
    payload = FIXTURE.read_bytes()
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("palm/a.jpg", payload, compress_type=zipfile.ZIP_STORED)
        zf.writestr("palm/b.jpg", payload, compress_type=zipfile.ZIP_DEFLATED)
    zs = dl.ZipSource(str(z))
    assert zs.read("palm/a.jpg") == payload and zs.read("palm/b.jpg") == payload


def test_square_crop_pads_at_border():
    img = np.full((100, 200, 3), 255, np.uint8)
    crop, (x0, y0), side = ex.square_crop(img, (0.0, 0.0, 0.2, 0.2), margin=1.5)
    assert crop.shape == (side, side, 3) and x0 < 0 and y0 < 0


def test_process_crop_matches_full_image_and_hagrid():
    img = cv2.imread(str(FIXTURE))
    h, w = img.shape[:2]
    with HandDetector(num_hands=2) as d:
        full = d.detect(img)[0].landmarks
        x0, y0 = full[:, 0].min(), full[:, 1].min()
        item = {"image_id": "x", "hand_idx": 0, "label": "palm", "source": "class",
                "user_id": "u", "split": "train", "path": str(FIXTURE.resolve()),
                "bbox_x": x0, "bbox_y": y0, "bbox_w": full[:, 0].max() - x0,
                "bbox_h": full[:, 1].max() - y0,
                "hagrid_lm": json.dumps(full[:, :2].tolist())}
        row = ex.process(item, d, margin=1.5)
    assert row["detected"] == 1
    ours = np.array([[row[f"x{i}"], row[f"y{i}"]] for i in range(21)])
    assert np.abs(ours - full[:, :2] * [w, h]).mean() < 3
    assert row["hagrid_diff"] < 0.05


def test_process_blank_image_is_kept_as_not_detected(tmp_path):
    p = tmp_path / "blank.jpg"
    cv2.imwrite(str(p), np.zeros((200, 200, 3), np.uint8))
    with HandDetector(num_hands=2) as d:
        row = ex.process({"image_id": "b", "label": "palm", "path": str(p),
                          "bbox_x": 0.2, "bbox_y": 0.2, "bbox_w": 0.3, "bbox_h": 0.3}, d, 1.5)
    assert row["detected"] == 0


class _RetryDetector:
    """Finds nothing in the crop, then returns `hands` on the whole image."""

    def __init__(self, hands):
        self.results = [[], hands]

    def detect(self, img):
        return self.results.pop(0)


def _hand_at(x, y, score):
    landmarks = np.tile(np.array([x, y, 0], np.float32), (21, 1))
    return Hand(landmarks, np.zeros((21, 3), np.float32), "Right", score)


def _process_with_retry(tmp_path, hands):
    """The annotated hand is centred at (0.3, 0.3) of a 200 x 200 image."""
    p = tmp_path / "img.jpg"
    cv2.imwrite(str(p), np.zeros((200, 200, 3), np.uint8))
    item = {"image_id": "r", "label": "no_gesture", "path": str(p),
            "bbox_x": 0.2, "bbox_y": 0.2, "bbox_w": 0.2, "bbox_h": 0.2}
    return ex.process(item, _RetryDetector(hands), 1.5)


def test_whole_image_retry_keeps_the_annotated_hand_not_the_best_score(tmp_path):
    row = _process_with_retry(tmp_path, [_hand_at(0.8, 0.8, 0.99), _hand_at(0.3, 0.3, 0.6)])
    assert row["detected"] == 1 and row["hand_score"] == 0.6
    assert row["x0"] == 60 and row["y0"] == 60


def test_whole_image_retry_rejects_another_hand(tmp_path):
    row = _process_with_retry(tmp_path, [_hand_at(0.8, 0.8, 0.99)])
    assert row["detected"] == 0 and row["n_hands"] == 1
    assert "x0" not in row


from scripts import download_ipn_subset as ipn


def _ipn_ann(tmp_path):
    db = {"./frames/1CM1_1_R_#217": {"subset": "training",
                                      "annotations": {"label": "D0X", "start_frame": "1", "end_frame": "9"}},
          "./frames/1CM1_1_R_#217^1": {"subset": "training",
                                        "annotations": {"label": "G05", "start_frame": "10", "end_frame": "12"}},
          "./frames/1CM1_1_R_#217^2": {"subset": "training",
                                        "annotations": {"label": "B0A", "start_frame": "13", "end_frame": "20"}}}
    p = tmp_path / "ipnall.json"
    p.write_text(json.dumps({"labels": [], "database": db}))
    return p


def test_ipn_keeps_only_chosen_classes(tmp_path):
    segs = ipn.load_segments(_ipn_ann(tmp_path), set(ipn.CLASSES))
    assert [(s["label"], s["start"], s["end"], s["split"]) for s in segs["1CM1_1_R_#217"]] == \
           [("no_gesture", 1, 9, "train"), ("throw_left", 10, 12, "train")]
    frames = ipn.wanted_frames(segs["1CM1_1_R_#217"], no_step=3, gesture_step=1)
    assert sorted(frames) == [1, 4, 7, 10, 11, 12]
    assert ipn.person_of("1CM42_12_R_#157") == "1CM42_12"


def test_ipn_extract_video_saves_wanted_frames(tmp_path):
    video = tmp_path / "1CM1_1_R_#217.avi"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(15):
        wr.write(np.full((48, 64, 3), i * 10, np.uint8))
    wr.release()
    segs = ipn.load_segments(_ipn_ann(tmp_path), set(ipn.CLASSES))
    rows = ipn.extract_video(video, ipn.wanted_frames(segs[video.stem], 3, 1), tmp_path / "out", 640)
    assert [r["image_id"] for r in rows][-3:] == [f"1CM1_1_R_#217_0000{i}" for i in (10, 11, 12)]
    assert all(r["user_id"] == "1CM1_1" and r["source"] == "ipn" for r in rows)
    img = cv2.imread(str(tmp_path / "out" / "images" / "throw_left" / "1CM1_1_R_#217_000010.jpg"))
    assert img.shape == (48, 64, 3) and abs(int(img.mean()) - 90) < 6


def test_ipn_videos_from_archive_keep_their_names(tmp_path):
    import tarfile
    raw = tmp_path / "raw"
    (raw / "src").mkdir(parents=True)
    for name in ("1CM1_1_R_#217", "1CM1_1_R_#218"):
        wr = cv2.VideoWriter(str(raw / "src" / f"{name}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
        for i in range(15):
            wr.write(np.full((48, 64, 3), i * 10, np.uint8))
        wr.release()
    with tarfile.open(raw / "videos01.tgz", "w:gz") as tar:
        for p in sorted((raw / "src").iterdir()):
            tar.add(p, arcname=f"videos/{p.name}")
    for p in (raw / "src").iterdir():
        p.unlink()
    (raw / "src").rmdir()
    ann = _ipn_ann(tmp_path)
    db = json.loads(ann.read_text())
    db["database"]["./frames/1CM1_1_R_#218"] = db["database"]["./frames/1CM1_1_R_#217^1"]
    (tmp_path / "out" / "annotations").mkdir(parents=True)
    (tmp_path / "out" / "annotations" / "ipnall.json").write_text(json.dumps(db))
    ipn.main(["--out", str(tmp_path / "out"), "--raw-dir", str(raw), "--no-download"])
    with open(tmp_path / "out" / "manifest.csv", encoding="utf-8") as f:
        ids = {r["image_id"].rsplit("_", 1)[0] for r in csv.DictReader(f)}
    assert ids == {"1CM1_1_R_#217", "1CM1_1_R_#218"}
