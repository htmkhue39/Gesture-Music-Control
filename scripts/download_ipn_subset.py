from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
ANN_URL = ("https://raw.githubusercontent.com/GibranBenitez/IPN-hand/master/"
           "annotation_ipnGesture/ipnall.json")
VIDEO_ARCHIVES = {
    "videos01.tgz": "1HylyDnApIRNMloREqvKYWWhB88q7Z1Cg",
    "videos02.tgz": "1tqR2FF8OlXGmYACw3TSxyS6QGDit_s3a",
    "videos03.tgz": "1Dk7l-jAAvNLlb0faypAco88XYLWPa9g_",
    "videos04.tgz": "1x0mDr-QHQtDkfcQAm9bKdWBR7Lj3fLcV",
    "videos05.tgz": "1PCjldH6hmVYV7EObPf-jtNWCtDK60o6n",
}
CLASSES = {"G05": "throw_left", "G06": "throw_right", "D0X": "no_gesture"}
SPLIT = {"training": "train", "validation": "val", "testing": "test"}
VIDEO_EXT = {".avi", ".mp4"}
MANIFEST_COLS = ["image_id", "hand_idx", "label", "source", "user_id", "split", "path",
                 "bbox_x", "bbox_y", "bbox_w", "bbox_h", "hagrid_lm"]


def person_of(video: str) -> str:
    return "_".join(video.split("_")[:2])


def load_segments(ann_path: Path, codes) -> dict[str, list[dict]]:
    db = json.loads(ann_path.read_text(encoding="utf-8"))["database"]
    segs: dict[str, list[dict]] = defaultdict(list)
    for key, v in db.items():
        code = v["annotations"]["label"]
        if code not in codes:
            continue
        video = key.split("^")[0].split("/")[-1]
        segs[video].append({"code": code, "label": CLASSES[code],
                            "start": int(v["annotations"]["start_frame"]),
                            "end": int(v["annotations"]["end_frame"]),
                            "split": SPLIT.get(v["subset"], v["subset"])})
    return segs


def wanted_frames(segs: list[dict], no_step: int, gesture_step: int) -> dict[int, dict]:
    out = {}
    for s in segs:
        step = no_step if s["code"] == "D0X" else gesture_step
        for fr in range(s["start"], s["end"] + 1, step):
            out[fr] = s
    return out


def gdrive_download(file_id: str, dest: Path) -> None:
    try:
        import gdown
    except ImportError:
        sys.exit("gdown is needed to download from Google Drive: pip install gdown\n"
                 "(or download the videos0N.tgz files with a browser into --raw-dir)")
    print(f"downloading {dest.name} ...", flush=True)
    if not gdown.download(id=file_id, output=str(dest), quiet=False, resume=True):
        sys.exit(f"Download of {dest.name} failed (Google Drive quota?). Download it with a "
                 f"browser from https://drive.google.com/file/d/{file_id} into {dest.parent}")


def extract_video(video_path: Path, frames: dict[int, dict], out: Path, max_side: int,
                  video: str | None = None):
    video = video or video_path.stem
    rows, todo = [], {}
    for fr, s in frames.items():
        rel = Path("images") / s["label"] / f"{video}_{fr:06d}.jpg"
        rows.append((fr, s, rel))
        if not (out / rel).exists():
            todo[fr] = out / rel
    if todo:
        cap = cv2.VideoCapture(str(video_path))
        fr, last = 0, max(todo)
        while fr < last:
            ok, img = cap.read()
            if not ok:
                break
            fr += 1
            if fr in todo:
                h, w = img.shape[:2]
                if max(h, w) > max_side:
                    k = max_side / max(h, w)
                    img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
                todo[fr].parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(todo[fr]), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cap.release()
    result = []
    for fr, s, rel in sorted(rows, key=lambda r: r[0]):
        if (out / rel).exists():
            result.append({"image_id": f"{video}_{fr:06d}", "hand_idx": 0, "label": s["label"],
                           "source": "ipn", "user_id": person_of(video), "split": s["split"],
                           "path": (out / rel).resolve().relative_to(ROOT).as_posix()
                           if (out / rel).resolve().is_relative_to(ROOT) else str((out / rel).resolve()),
                           "bbox_x": "", "bbox_y": "", "bbox_w": "", "bbox_h": "", "hagrid_lm": ""})
    return result


def iter_videos(raw_dir: Path, archives: list[str], tmp: Path):
    seen = set()
    for p in sorted(raw_dir.rglob("*")):
        if p.suffix.lower() in VIDEO_EXT:
            seen.add(p.stem)
            yield p.stem, p
    for name in archives:
        arch = raw_dir / name
        if not arch.exists():
            continue
        with tarfile.open(arch, "r:*") as tar:
            for m in tar:
                p = Path(m.name)
                if not m.isfile() or p.suffix.lower() not in VIDEO_EXT or p.stem in seen:
                    continue
                dst = tmp / ("video" + p.suffix.lower())
                with tar.extractfile(m) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
                seen.add(p.stem)
                yield p.stem, dst
                dst.unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Save frames of the chosen IPN Hand classes.")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "ipn")
    ap.add_argument("--raw-dir", type=Path, help="where the videos0N.tgz files are (default <out>/raw)")
    ap.add_argument("--classes", nargs="+", default=list(CLASSES), choices=list(CLASSES))
    ap.add_argument("--no-step", type=int, default=3, help="keep every N-th non-gesture (D0X) frame")
    ap.add_argument("--gesture-step", type=int, default=1, help="keep every N-th throw frame")
    ap.add_argument("--videos", type=int, default=0, help="only the first N videos (testing)")
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--no-download", action="store_true", help="use only archives already on disk")
    args = ap.parse_args(argv)

    out = args.out
    raw = args.raw_dir or out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    ann = out / "annotations" / "ipnall.json"
    if not ann.exists():
        ann.parent.mkdir(parents=True, exist_ok=True)
        print("downloading annotations ...")
        urllib.request.urlretrieve(ANN_URL, ann)
    segs = load_segments(ann, set(args.classes))
    print(f"{len(segs)} videos have chosen segments: "
          + ", ".join(f"{CLASSES[c]} {sum(s['code'] == c for v in segs.values() for s in v)}"
                      for c in args.classes))

    archives = list(VIDEO_ARCHIVES)
    if not args.no_download and not any(raw.rglob("*.avi")) and not any(raw.rglob("*.mp4")):
        for name in archives[:1] if args.videos and args.videos <= 40 else archives:
            if not (raw / name).exists():
                gdrive_download(VIDEO_ARCHIVES[name], raw / name)

    rows, done = [], 0
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        for video, path in iter_videos(raw, archives, Path(tmp)):
            if video not in segs:
                continue
            frames = wanted_frames(segs[video], args.no_step, args.gesture_step)
            new = extract_video(path, frames, out, args.max_side, video=video)
            rows += new
            done += 1
            print(f"  {done:3d} {video}: {len(new)} frames", flush=True)
            if args.videos and done >= args.videos:
                break
    missing = sorted(set(segs) - {r["image_id"].rsplit("_", 1)[0] for r in rows})
    if missing and not args.videos:
        print(f"warning: {len(missing)} annotated videos not found, e.g. {missing[:3]}")

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        wr.writeheader()
        wr.writerows(rows)
    summary: dict[str, dict] = {}
    for r in rows:
        s = summary.setdefault(r["label"], {"frames": 0, "people": set(), "videos": set()})
        s["frames"] += 1
        s["people"].add(r["user_id"])
        s["videos"].add(r["image_id"].rsplit("_", 1)[0])
    with open(out / "download_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["label", "source", "frames", "videos", "people"])
        print(f"\n{'label':<12}{'frames':>8}{'videos':>8}{'people':>8}")
        for label, s in sorted(summary.items()):
            wr.writerow([label, "ipn", s["frames"], len(s["videos"]), len(s["people"])])
            print(f"{label:<12}{s['frames']:>8}{len(s['videos']):>8}{len(s['people']):>8}")
    print(f"\nWrote {out / 'manifest.csv'}: {len(rows)} frames from {done} videos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
