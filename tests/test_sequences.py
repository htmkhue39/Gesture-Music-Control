"""Tests for the task 13 sequence scripts (scripts/extract_sequences.py, scripts/filter_sequences.py)."""
import csv
import io
import tarfile
from pathlib import Path

import cv2
import numpy as np

from scripts import extract_sequences as ex
from scripts import filter_sequences as fs
from src.filters import MovingAverage
from src.landmarks import HandDetector

FIXTURE = Path(__file__).parent / "data" / "hand.jpg"


def _segments():
    return {"vid_A": [{"code": "G05", "label": "throw_left", "start": 40, "end": 60, "split": "train"},
                      {"code": "D0X", "label": "no_gesture", "start": 3, "end": 20, "split": "train"}]}


def test_plan_clips_pads_and_sorts():
    clips = ex.plan_clips(_segments(), pad=15)["vid_A"]
    assert [c.label for c in clips] == ["no_gesture", "throw_left"]
    first, second = clips
    assert (first.first, first.last) == (1, 35)        # padding stops at frame 1
    assert (second.first, second.last) == (25, 75)
    assert second.clip_id == "vid_A_000040" and second.start == 40 and second.end == 60


def _write_video(path: Path, pattern: str) -> tuple[int, int]:
    """A small AVI: 'h' = the hand photo, '.' = a black frame."""
    hand = cv2.imread(str(FIXTURE))
    h, w = (s // 2 * 2 for s in hand.shape[:2])  # the codec needs even sizes
    hand = np.ascontiguousarray(hand[:h, :w])
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
    assert wr.isOpened()
    for ch in pattern:
        wr.write(hand if ch == "h" else np.zeros_like(hand))
    wr.release()
    return w, h


def test_process_video_writes_one_time_signal_per_clip(tmp_path):
    video = tmp_path / "1XX1_1_R_#1.avi"  # '#' as in the IPN file names
    w, h = _write_video(video, "hhhhh...hhhhhhhh")  # 16 frames
    clips = [ex.ClipSpec("c1", "1XX1_1_R_#1", "throw_left", "train", start=3, end=10, first=1, last=12),
             ex.ClipSpec("c2", "1XX1_1_R_#1", "no_gesture", "test", start=12, end=16, first=9, last=30)]
    stats = ex.process_video(video, clips, tmp_path / "raw", num_hands=1)
    assert stats["clips"] == 2 and stats["frames"] == 12 + 8

    z = np.load(tmp_path / "raw" / "c1.npz")
    assert z["label"].item() == "throw_left" and z["user_id"].item() == "1XX1_1"
    assert z["frame"].tolist() == list(range(1, 13))
    assert np.allclose(np.diff(z["t_ms"]), 1000 / 30)
    assert z["in_segment"].tolist() == [f in range(3, 11) for f in range(1, 13)]
    assert z["detected"].tolist() == [c == "h" for c in "hhhhh...hhhh"]
    assert z["lm"].shape == (12, 21, 3) and np.isnan(z["lm"][5]).all()
    assert z["img_w"].item() == w and z["img_h"].item() == h

    with HandDetector() as d:  # pixel coordinates agree with a single-image detection
        ref = d.detect(cv2.imread(str(FIXTURE))[:h, :w])[0].landmarks[:, :2] * [w, h]
    assert np.abs(z["lm"][0, :, :2] - ref).mean() < 5

    z2 = np.load(tmp_path / "raw" / "c2.npz")
    assert z2["frame"].tolist() == list(range(9, 17))  # the video ends before the padded end


def test_unpack_videos_from_archive_once(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "videos"
    raw.mkdir()
    with tarfile.open(raw / "videos01.tgz", "w:gz") as tar:
        for name in ("videos/a_1_R_#1.avi", "videos/b_1_R_#2.avi", "videos/readme.txt"):
            data = name.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    monkeypatch.setattr(ex, "VIDEO_ARCHIVES", {"videos01.tgz": "id"})
    got = ex.unpack_videos(raw, out, {"a_1_R_#1", "b_1_R_#2"}, limit=1)
    assert list(got) == ["a_1_R_#1"] and got["a_1_R_#1"].read_bytes() == b"videos/a_1_R_#1.avi"
    got = ex.unpack_videos(raw, out, {"a_1_R_#1", "b_1_R_#2"})
    assert sorted(got) == ["a_1_R_#1", "b_1_R_#2"]
    assert not list(out.glob("*.part"))


def test_index_and_filtered_clip(tmp_path):
    video = tmp_path / "v_1_R_#1.avi"
    _write_video(video, "hhhhhhhhhh")
    clip = ex.ClipSpec("v_1_R_#1_000001", "v_1_R_#1", "throw_right", "val", 1, 8, 1, 10)
    ex.process_video(video, [clip], tmp_path / "raw", num_hands=1)
    rows = ex.write_index(tmp_path, [clip.clip_id, "missing_clip"])
    assert len(rows) == 1 and rows[0]["segment_frames"] == 8 and rows[0]["found_rate"] == 1.0
    with open(tmp_path / "clips.csv", newline="", encoding="utf-8") as f:
        assert next(csv.DictReader(f))["clip_id"] == clip.clip_id

    d = fs.filter_clip(tmp_path / "raw" / f"{clip.clip_id}.npz", tmp_path / "filtered" / "x.npz",
                       MovingAverage(3), lp_alpha=0.5, lp_cutoff=None)
    z = np.load(tmp_path / "filtered" / "x.npz")
    assert z["lm_ma"].shape == z["lm_lp"].shape == z["lm_oe"].shape == z["lm"].shape == (10, 21, 3)
    assert "OneEuro" in str(z["filters"])
    assert "MovingAverage(window=3)" in z["filters"].item() and "alpha=0.5" in z["filters"].item()
    # a still hand stays (almost) where it is: only MediaPipe's jitter of a few pixels is smoothed
    assert np.abs(z["lm_ma"][..., :2] - z["lm"][..., :2]).mean() < 2
    assert d["label"].item() == "throw_right"
