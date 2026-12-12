"""IPN Hand clips -> landmark time signals (task 13).

Each chosen IPN segment (throw_left, throw_right, no_gesture) becomes one clip. Every frame of
the clip, plus `--pad` frames before and after it, goes through one video-mode HandDetector
(a new one per clip, so tracking never carries over from another clip). The result is one
file per clip, data/sequences/raw/<clip_id>.npz, and an index, data/sequences/clips.csv.

Unlike data/ipn/images (every 3rd no_gesture frame, task 5), this keeps every frame in order,
so each landmark coordinate is a proper time signal for the filters (src/filters.py).

The videos are unpacked once from data/ipn/raw/videos0N.tgz into data/ipn/videos/ (~4.8 GB).
Stop with Ctrl+C and start again: finished clips are skipped.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tarfile
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from scripts.download_ipn_subset import CLASSES, VIDEO_ARCHIVES, VIDEO_EXT, load_segments, person_of

ROOT = Path(__file__).resolve().parents[1]
IPN = ROOT / "data" / "ipn"
INDEX_COLS = ["clip_id", "video", "label", "user_id", "split", "start", "end", "first_frame",
              "last_frame", "frames", "segment_frames", "found_rate", "fps", "img_w", "img_h", "path"]


@dataclass(frozen=True)
class ClipSpec:
    clip_id: str
    video: str
    label: str
    split: str
    start: int  # first frame of the annotated segment (1-based, as in the IPN annotations)
    end: int    # last frame of the segment
    first: int  # first frame read for the clip = start - pad (at least 1)
    last: int   # last frame read for the clip = end + pad (the video may end earlier)


def plan_clips(segments: dict[str, list[dict]], pad: int) -> dict[str, list[ClipSpec]]:
    """One ClipSpec per annotated segment, sorted by start frame within each video."""
    plan = {}
    for video, segs in segments.items():
        plan[video] = sorted(
            (ClipSpec(clip_id=f"{video}_{s['start']:06d}", video=video, label=s["label"],
                      split=s["split"], start=s["start"], end=s["end"],
                      first=max(1, s["start"] - pad), last=s["end"] + pad) for s in segs),
            key=lambda c: c.first)
    return plan


def find_videos(video_dir: Path) -> dict[str, Path]:
    if not video_dir.exists():
        return {}
    return {p.stem: p for p in video_dir.iterdir() if p.suffix.lower() in VIDEO_EXT}


def unpack_videos(raw_dir: Path, video_dir: Path, wanted: set[str], limit: int = 0) -> dict[str, Path]:
    """Unpack the wanted videos from the IPN archives once; return {video name: path}.

    With limit > 0, stop as soon as `limit` wanted videos are on disk.
    """
    have = {k: p for k, p in find_videos(video_dir).items() if k in wanted}
    if (limit and len(have) >= limit) or not wanted - have.keys():
        return dict(sorted(have.items())[:limit or None])
    video_dir.mkdir(parents=True, exist_ok=True)
    for name in VIDEO_ARCHIVES:
        arch = raw_dir / name
        if not arch.exists():
            continue
        print(f"reading {arch.name} ...", flush=True)
        with tarfile.open(arch, "r:*") as tar:
            for m in tar:
                p = PurePosixPath(m.name)
                if not m.isfile() or p.suffix.lower() not in VIDEO_EXT \
                        or p.stem not in wanted or p.stem in have:
                    continue
                dst = video_dir / p.name
                part = dst.with_name(dst.name + ".part")
                with tar.extractfile(m) as src, open(part, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
                part.replace(dst)
                have[p.stem] = dst
                if limit and len(have) >= limit:
                    return dict(sorted(have.items()))
        if not wanted - have.keys():
            break
    return dict(sorted(have.items()))


def choose_hand(hands, num_hands: int):
    """The hand to follow: the only one, or with several the one with the highest wrist (task 15)."""
    if not hands:
        return None
    if num_hands == 1 or len(hands) == 1:
        return hands[0]
    from src.decision import pick_hand
    return hands[pick_hand([h.landmarks for h in hands])]


class _ClipRecorder:
    def __init__(self, spec: ClipSpec, num_hands: int):
        from src.landmarks import HandDetector
        self.spec = spec
        self.num_hands = num_hands
        self.detector = HandDetector(num_hands=num_hands, video=True)
        self.frames, self.t_ms, self.n_hands, self.score, self.handed = [], [], [], [], []
        self.lm, self.world = [], []
        self.size = (0, 0)

    def add(self, frame_no: int, t_ms: float, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        self.size = (w, h)
        hands = self.detector.detect(img, timestamp_ms=int(round(t_ms)))
        hand = choose_hand(hands, self.num_hands)
        self.frames.append(frame_no)
        self.t_ms.append(t_ms)
        self.n_hands.append(len(hands))
        if hand is None:
            self.score.append(np.nan)
            self.handed.append("")
            self.lm.append(np.full((21, 3), np.nan, np.float32))
            self.world.append(np.full((21, 3), np.nan, np.float32))
            return
        px = hand.landmarks.astype(np.float64) * [w, h, w]  # pixels; z on the x scale, as in task 6
        self.score.append(hand.score)
        self.handed.append(hand.handedness)
        self.lm.append(px.astype(np.float32))
        self.world.append(hand.world.astype(np.float32))

    def save(self, out_dir: Path, fps: float) -> dict:
        self.detector.close()
        s = self.spec
        frames = np.asarray(self.frames, np.int32)
        lm = np.asarray(self.lm, np.float32).reshape(-1, 21, 3)
        detected = ~np.isnan(lm[:, 0, 0])
        in_seg = (frames >= s.start) & (frames <= s.end)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{s.clip_id}.npz"
        part = path.with_name(path.stem + ".part.npz")
        np.savez_compressed(
            part, clip_id=s.clip_id, video=s.video, label=s.label, user_id=person_of(s.video),
            split=s.split, start=s.start, end=s.end, fps=fps, img_w=self.size[0], img_h=self.size[1],
            frame=frames, t_ms=np.asarray(self.t_ms, np.float64), in_segment=in_seg,
            detected=detected, n_hands=np.asarray(self.n_hands, np.int8),
            score=np.asarray(self.score, np.float32), handedness=np.asarray(self.handed, "<U5"),
            lm=lm, world=np.asarray(self.world, np.float32).reshape(-1, 21, 3))
        part.replace(path)
        return {"frames": len(frames), "found": int(detected[in_seg].sum()), "seg": int(in_seg.sum())}


def process_video(path: Path, clips: list[ClipSpec], out_dir: Path, num_hands: int) -> dict:
    """Read the video once and feed each frame to the detectors of the clips that contain it."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"video": path.stem, "clips": 0, "frames": 0, "found": 0, "seg": 0,
                "error": "cannot open video"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    starts: dict[int, list[ClipSpec]] = {}
    for c in clips:
        starts.setdefault(c.first, []).append(c)
    last_needed = max(c.last for c in clips)
    active: list[_ClipRecorder] = []
    stats = {"video": path.stem, "clips": 0, "frames": 0, "found": 0, "seg": 0}
    pending = len(clips)
    fr = 0
    try:
        while fr < last_needed and (pending or active):
            fr += 1
            for c in starts.get(fr, ()):
                active.append(_ClipRecorder(c, num_hands))
                pending -= 1
            if not active:
                if not cap.grab():
                    break
                continue
            ok, img = cap.read()
            if not ok:
                break
            t_ms = (fr - 1) * 1000.0 / fps
            for rec in active:
                rec.add(fr, t_ms, img)
            for rec in [r for r in active if r.spec.last == fr]:
                active.remove(rec)
                _add_stats(stats, rec.save(out_dir, fps))
        for rec in active:  # the video ended before the padded end of these clips
            if rec.frames:
                _add_stats(stats, rec.save(out_dir, fps))
            else:
                rec.detector.close()
        active = []
    finally:
        for rec in active:
            rec.detector.close()
        cap.release()
    return stats


def _add_stats(stats: dict, s: dict) -> None:
    stats["clips"] += 1
    for k in ("frames", "found", "seg"):
        stats[k] += s[k]


_ARGS: dict = {}


def _init(out_dir: Path, num_hands: int, show_logs: bool) -> None:
    _ARGS.update(out_dir=out_dir, num_hands=num_hands)
    if not show_logs:  # MediaPipe prints ~15 INFO lines per detector to stderr
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)


def _work(job) -> dict:
    path, clips = job
    t0 = time.time()
    stats = process_video(path, clips, _ARGS["out_dir"], _ARGS["num_hands"])
    stats["seconds"] = time.time() - t0
    return stats


def clip_row(path: Path) -> dict:
    with np.load(path) as z:
        in_seg, det = z["in_segment"], z["detected"]
        row = {k: z[k].item() for k in ("clip_id", "video", "label", "user_id", "split", "start",
                                        "end", "img_w", "img_h")}
        row.update(first_frame=int(z["frame"][0]), last_frame=int(z["frame"][-1]),
                   frames=len(det), segment_frames=int(in_seg.sum()),
                   found_rate=round(float(det[in_seg].mean()) if in_seg.any() else 0.0, 4),
                   fps=round(float(z["fps"]), 3))
    row["path"] = path.resolve().relative_to(ROOT).as_posix() if path.resolve().is_relative_to(ROOT) \
        else str(path.resolve())
    return row


def write_index(out: Path, clip_ids: list[str]) -> list[dict]:
    rows = [clip_row(out / "raw" / f"{c}.npz") for c in clip_ids if (out / "raw" / f"{c}.npz").exists()]
    with open(out / "clips.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=INDEX_COLS)
        wr.writeheader()
        wr.writerows(rows)
    return rows


def print_summary(rows: list[dict]) -> None:
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    print(f"\n{'label':<12}{'clips':>7}{'frames':>9}{'median len':>12}{'hand found':>12}")
    for label, rs in sorted(by.items()):
        seg = sum(r["segment_frames"] for r in rs)
        found = sum(r["found_rate"] * r["segment_frames"] for r in rs)
        med = float(np.median([r["segment_frames"] for r in rs]))
        print(f"{label:<12}{len(rs):>7}{sum(r['frames'] for r in rs):>9}{med:>12.0f}"
              f"{found / max(seg, 1):>12.1%}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Turn IPN Hand clips into landmark sequences (task 13).")
    ap.add_argument("--ipn", type=Path, default=IPN, help="IPN folder from download_ipn_subset.py")
    ap.add_argument("--video-dir", type=Path, help="unpacked videos (default <ipn>/videos)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sequences")
    ap.add_argument("--classes", nargs="+", default=list(CLASSES), choices=list(CLASSES))
    ap.add_argument("--pad", type=int, default=15, help="extra frames before and after each segment")
    ap.add_argument("--hands", type=int, default=1, help="max hands for MediaPipe (more: follow the highest wrist)")
    ap.add_argument("--videos", type=int, default=0, help="only the first N videos (testing)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--show-logs", action="store_true", help="keep MediaPipe's log lines")
    args = ap.parse_args(argv)
    if args.pad < 0 or args.hands < 1:
        ap.error("--pad must be >= 0 and --hands >= 1")

    ann = args.ipn / "annotations" / "ipnall.json"
    if not ann.exists():
        sys.exit(f"{ann} not found. Run python scripts/download_ipn_subset.py first.")
    plan = plan_clips(load_segments(ann, set(args.classes)), args.pad)
    videos = unpack_videos(args.ipn / "raw", args.video_dir or args.ipn / "videos", set(plan), args.videos)
    if not videos:
        sys.exit(f"No IPN videos found in {args.ipn / 'raw'} or {args.video_dir or args.ipn / 'videos'}.")
    if not args.videos and len(videos) < len(plan):
        print(f"warning: {len(plan) - len(videos)} annotated videos not found")

    raw_dir = args.out / "raw"
    all_ids = [c.clip_id for v in videos for c in plan[v]]
    jobs = [(path, todo) for v, path in videos.items()
            if (todo := [c for c in plan[v] if not (raw_dir / f"{c.clip_id}.npz").exists()])]
    n_todo = sum(len(t) for _, t in jobs)
    print(f"{len(videos)} videos, {len(all_ids)} clips, {len(all_ids) - n_todo} already done, "
          f"{n_todo} to process with {args.workers} worker(s).")

    if jobs:
        init = (raw_dir, args.hands, args.show_logs)
        t0, done, frames = time.time(), 0, 0
        if args.workers > 1:
            pool = Pool(min(args.workers, len(jobs)), initializer=_init, initargs=init)
            results = pool.imap_unordered(_work, jobs)
        else:
            _ARGS.update(out_dir=raw_dir, num_hands=args.hands)
            pool, results = None, map(_work, jobs)
        try:
            for s in results:
                done += 1
                frames += s["frames"]
                rate = s["found"] / max(s["seg"], 1)
                err = f"  ERROR: {s['error']}" if s.get("error") else ""
                print(f"  {done:3d}/{len(jobs)} {s['video']}: {s['clips']} clips, {s['frames']} frames, "
                      f"hand found {rate:.1%}, {s['frames'] / max(s['seconds'], 1e-9):.0f} frames/s"
                      f"{err}  [{frames / (time.time() - t0):.0f} frames/s overall]", flush=True)
        finally:
            if pool:
                pool.close()
                pool.join()

    rows = write_index(args.out, all_ids)
    print_summary(rows)
    print(f"\nWrote {len(rows)} clips to {raw_dir} and the index {args.out / 'clips.csv'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
