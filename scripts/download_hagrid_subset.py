from __future__ import annotations

import argparse
import csv
import io
import json
import random
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/"
ANNOTATIONS_URL = BASE + "hagrid_v2/annotations_with_landmarks/annotations.zip"
OLD_CLASSES = {"call", "dislike", "fist", "four", "like", "mute", "ok", "one", "palm",
               "peace", "peace_inverted", "rock", "stop", "stop_inverted", "three",
               "three2", "two_up", "two_up_inverted"}
OLD_PATH = "hagrid/hagrid_dataset_new_554800/hagrid_dataset/"
NEW_PATH = "hagrid_v2/hagrid_v2_zip/"
DEFAULT_CLASSES = ["palm", "like", "dislike", "peace", "call", "no_gesture"]
SPLITS = ("train", "val", "test")
MANIFEST_COLS = ["image_id", "hand_idx", "label", "source", "user_id", "split", "path",
                 "bbox_x", "bbox_y", "bbox_w", "bbox_h", "hagrid_lm"]


def class_urls(cls: str) -> list[str]:
    first, second = (OLD_PATH, NEW_PATH) if cls in OLD_CLASSES else (NEW_PATH, OLD_PATH)
    return [BASE + first + f"{cls}.zip", BASE + second + f"{cls}.zip"]


class RangeNotSupported(RuntimeError):
    pass


def http_range(url: str, start: int, end: int, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise RangeNotSupported(f"{url} ignored the Range header (HTTP {r.status})")
                return r.read()
        except RangeNotSupported:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt + 1} after error: {e}", flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def http_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


class RemoteFile(io.RawIOBase):

    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.block = url, block
        self.size = http_size(url)
        self.pos = 0
        self._buf_start, self._buf = 0, b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        buf_end = self._buf_start + len(self._buf)
        if not (self._buf_start <= self.pos and self.pos + n <= buf_end):
            want = max(n, self.block)
            end = min(self.pos + want, self.size) - 1
            self._buf = http_range(self.url, self.pos, end)
            self._buf_start = self.pos
        i = self.pos - self._buf_start
        out = self._buf[i:i + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


class ZipSource:

    def __init__(self, location: str):
        self.location = location
        self.remote = location.startswith("http")
        fh = RemoteFile(location) if self.remote else open(location, "rb")
        self._zf = zipfile.ZipFile(fh)
        self.infos = {i.filename: i for i in self._zf.infolist() if not i.is_dir()}

    def _raw(self, start: int, length: int) -> bytes:
        if self.remote:
            return http_range(self.location, start, start + length - 1)
        with open(self.location, "rb") as f:
            f.seek(start)
            return f.read(length)

    def read(self, name: str) -> bytes:
        info = self.infos[name]
        slack = 30 + len(info.filename.encode()) + 1024
        blob = self._raw(info.header_offset, slack + info.compress_size)
        sig, *_rest = struct.unpack("<4s26s", blob[:30])
        if sig != b"PK\x03\x04":
            raise ValueError(f"bad local header for {name}")
        name_len, extra_len = struct.unpack("<HH", blob[26:30])
        data_start = 30 + name_len + extra_len
        comp = blob[data_start:data_start + info.compress_size]
        if info.compress_type == zipfile.ZIP_STORED:
            data = comp
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(comp, -15)
        else:
            raise ValueError(f"unsupported compression {info.compress_type} for {name}")
        if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
            raise ValueError(f"CRC mismatch for {name}")
        return data


def open_class_zip(cls: str, local_dir: Path | None) -> ZipSource:
    if local_dir:
        path = local_dir / f"{cls}.zip"
        if not path.exists():
            raise SystemExit(f"{path} not found")
        return ZipSource(str(path))
    errors = []
    for url in class_urls(cls):
        try:
            return ZipSource(url)
        except urllib.error.HTTPError as e:
            errors.append(f"{url}: HTTP {e.code}")
    raise SystemExit(f"Could not open the archive for {cls}:\n  " + "\n  ".join(errors))


def load_annotations(classes: list[str], cache_dir: Path, source: str) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {}
    needed = [(c, s) for c in classes for s in SPLITS
              if not (cache_dir / s / f"{c}.json").exists()]
    if needed:
        print(f"Reading annotations from {source} ...")
        zs = ZipSource(source)
        for cls, split in needed:
            matches = [n for n in zs.infos if n.endswith(f"{split}/{cls}.json")]
            if not matches:
                print(f"  warning: no {split}/{cls}.json in annotations")
                continue
            dest = cache_dir / split / f"{cls}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zs.read(matches[0]))
            print(f"  got {split}/{cls}.json")
    for cls in classes:
        out[cls] = {}
        for split in SPLITS:
            p = cache_dir / split / f"{cls}.json"
            out[cls][split] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return out


def hand_landmarks(rec: dict, idx: int):
    lms = rec.get("hand_landmarks") or []
    if idx < len(lms) and lms[idx] and len(lms[idx]) == 21:
        return lms[idx]
    return None


def gesture_hand(rec: dict, cls: str):
    for i, (box, label) in enumerate(zip(rec.get("bboxes", []), rec.get("labels", []))):
        if label == cls:
            return i, box
    return None, None


def idle_hands(rec: dict) -> list[tuple[int, list]]:
    return [(i, box) for i, (box, label) in enumerate(zip(rec.get("bboxes", []), rec.get("labels", [])))
            if label == "no_gesture"]


def sample_class(ann_by_split: dict, cls: str, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_user: dict[str, list] = defaultdict(list)
    for split, recs in ann_by_split.items():
        for image_id, rec in recs.items():
            idx, box = gesture_hand(rec, cls)
            if box is None:
                continue
            by_user[rec.get("user_id", "unknown")].append(
                {"image_id": image_id, "label": cls, "split": split, "hand_idx": idx,
                 "source": "class", "user_id": rec.get("user_id", "unknown"), "bbox": box,
                 "hagrid_lm": hand_landmarks(rec, idx), "rec": rec})
    users = list(by_user)
    rng.shuffle(users)
    for u in users:
        rng.shuffle(by_user[u])
    picked: list[dict] = []
    depth = 0
    while len(picked) < n and any(len(by_user[u]) > depth for u in users):
        for u in users:
            if len(by_user[u]) > depth:
                picked.append(by_user[u][depth])
                if len(picked) == n:
                    break
        depth += 1
    return picked


def idle_hand_rows(picked: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed + 1)
    by_user: dict[str, list] = defaultdict(list)
    for r in picked:
        hands = idle_hands(r["rec"])
        if hands:
            i, box = rng.choice(hands)
            by_user[r["user_id"]].append(
                {**r, "label": "no_gesture", "hand_idx": i, "bbox": box, "source": "idle_hand",
                 "hagrid_lm": hand_landmarks(r["rec"], i)})
    users = list(by_user)
    rng.shuffle(users)
    out: list[dict] = []
    depth = 0
    while len(out) < n and any(len(by_user[u]) > depth for u in users):
        for u in users:
            if len(by_user[u]) > depth:
                out.append(by_user[u][depth])
                if len(out) == n:
                    break
        depth += 1
    return out


def resize_jpeg(data: bytes, max_side: int) -> bytes:
    if max_side <= 0:
        return data
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return data
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return data
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return enc.tobytes() if ok else data


def rel_path(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download a small HaGRIDv2 subset.")
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    ap.add_argument("--per-class", type=int, default=1500)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "hagrid")
    ap.add_argument("--max-side", type=int, default=1280,
                    help="resize so the longer side is at most this (0 = keep Full HD)")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--annotations", default=ANNOTATIONS_URL,
                    help="URL or local path of annotations.zip")
    ap.add_argument("--local-zip-dir", type=Path,
                    help="folder with <class>.zip files you downloaded yourself")
    ap.add_argument("--idle-per-class", type=int, default=300,
                    help="extra no_gesture samples per gesture class, taken from the idle "
                         "second hand in images we download anyway (0 = off)")
    args = ap.parse_args(argv)

    out = args.out
    ann = load_annotations(args.classes, out / "annotations", args.annotations)

    rows: list[dict] = []
    for cls in args.classes:
        picked = sample_class(ann[cls], cls, args.per_class, args.seed)
        n_users = len({r["user_id"] for r in picked})
        print(f"\n{cls}: {len(picked)} images from {n_users} people")
        if not picked:
            continue
        extra = []
        if cls != "no_gesture" and args.idle_per_class > 0:
            extra = idle_hand_rows(picked, args.idle_per_class, args.seed)
            print(f"  + {len(extra)} idle hands as extra no_gesture samples (no extra download)")
        todo = [r for r in picked if not (out / "images" / cls / f"{r['image_id']}.jpg").exists()]
        if todo:
            zs = open_class_zip(cls, args.local_zip_dir)
            by_stem = {Path(n).stem: n for n in zs.infos}
            (out / "images" / cls).mkdir(parents=True, exist_ok=True)

            def fetch(r):
                name = by_stem.get(r["image_id"])
                if name is None:
                    return r, "not in archive"
                data = resize_jpeg(zs.read(name), args.max_side)
                (out / "images" / cls / f"{r['image_id']}.jpg").write_bytes(data)
                return r, None

            t0, done, failed = time.time(), 0, 0
            with ThreadPoolExecutor(args.workers) as pool:
                for fut in as_completed([pool.submit(fetch, r) for r in todo]):
                    try:
                        _, err = fut.result()
                    except Exception as e:
                        err = str(e)
                    done += 1
                    failed += bool(err)
                    if done % 50 == 0 or done == len(todo):
                        rate = done / max(time.time() - t0, 1e-6)
                        print(f"  {done}/{len(todo)}  ({rate:.1f} img/s, {failed} failed)", flush=True)
        for r in picked + extra:
            path = out / "images" / cls / f"{r['image_id']}.jpg"
            if path.exists():
                x, y, w, h = r["bbox"]
                rows.append({"image_id": r["image_id"], "hand_idx": r["hand_idx"], "label": r["label"],
                             "source": r["source"], "user_id": r["user_id"], "split": r["split"],
                             "path": rel_path(path), "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
                             "hagrid_lm": json.dumps(r["hagrid_lm"]) if r["hagrid_lm"] else ""})

    manifest = out / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        wr.writeheader()
        wr.writerows(rows)

    summary: dict[tuple, dict] = {}
    for r in rows:
        s = summary.setdefault((r["label"], r["source"]), {"samples": 0, "people": set()})
        s["samples"] += 1
        s["people"].add(r["user_id"])
    n_images = len({r["image_id"] for r in rows if r["source"] == "class"})
    with open(out / "download_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["label", "source", "samples", "people"])
        print(f"\n{'label':<12}{'source':<11}{'samples':>8}{'people':>8}")
        for (label, source), s in sorted(summary.items()):
            wr.writerow([label, source, s["samples"], len(s["people"])])
            print(f"{label:<12}{source:<11}{s['samples']:>8}{len(s['people']):>8}")
    print(f"\nWrote {manifest}: {len(rows)} hand samples from {n_images} downloaded images, "
          f"{len({r['user_id'] for r in rows})} people.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RangeNotSupported as e:
        print(f"\n{e}\nThe server does not allow partial downloads. Download the class zips "
              "with a browser, then rerun with --local-zip-dir <folder>.")
        sys.exit(1)
