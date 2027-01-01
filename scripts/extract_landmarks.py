from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.error_analysis import landmarks_in_crop

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
META = ["image_id", "hand_idx", "label", "source", "user_id", "split", "path", "img_w", "img_h",
        "detected", "n_hands", "handedness", "hand_score", "hagrid_diff"]
LM_COLS = [f"{a}{i}" for i in range(21) for a in "xyz"]
WORLD_COLS = [f"w{a}{i}" for i in range(21) for a in "xyz"]
COLUMNS = META + LM_COLS + WORLD_COLS
DEFAULT_MANIFESTS = [ROOT / "data" / "hagrid" / "manifest.csv", ROOT / "data" / "ipn" / "manifest.csv"]


def square_crop(img: np.ndarray, bbox, margin: float):
    h, w = img.shape[:2]
    bx, by, bw, bh = bbox
    cx, cy = (bx + bw / 2) * w, (by + bh / 2) * h
    side = int(round(max(bw * w, bh * h) * margin))
    side = max(side, 32)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    pad = max(0, -x0, -y0, x0 + side - w, y0 + side - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    crop = img[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    return crop, (x0, y0), side


def pick_hand(hands, target_xy):
    if not hands:
        return None
    tx, ty = target_xy
    return min(hands, key=lambda hd: (hd.landmarks[:, 0].mean() - tx) ** 2
                                     + (hd.landmarks[:, 1].mean() - ty) ** 2)


def process(item: dict, detector, margin: float) -> dict:
    row = {k: item.get(k, "") for k in ("image_id", "hand_idx", "label", "source",
                                         "user_id", "split", "path")}
    img = cv2.imread(str(ROOT / item["path"])) if not os.path.isabs(item["path"]) \
        else cv2.imread(item["path"])
    if img is None:
        row.update(detected=0, n_hands=0, img_w=0, img_h=0)
        return row
    h, w = img.shape[:2]
    row.update(img_w=w, img_h=h)

    bbox = None
    if item.get("bbox_w") not in (None, ""):
        bbox = tuple(float(item[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))

    hand = None
    if bbox:
        crop, (x0, y0), side = square_crop(img, bbox, margin)
        hands = detector.detect(crop)
        hand = pick_hand(hands, (0.5, 0.5))
        if hand is not None:
            lm = hand.landmarks.astype(np.float64).copy()
            lm[:, 0] = lm[:, 0] * side + x0
            lm[:, 1] = lm[:, 1] * side + y0
            lm[:, 2] = lm[:, 2] * side
    if hand is None:
        hands = detector.detect(img)
        # The retry sees every hand in the image: keep only those at the annotated place.
        candidates = [hd for hd in hands
                      if bbox is None or landmarks_in_crop(hd.landmarks[:, :2] * [w, h], bbox, w, h, margin)]
        hand = max(candidates, key=lambda hd: hd.score, default=None)
        if hand is not None:
            lm = hand.landmarks.astype(np.float64).copy()
            lm[:, 0] *= w
            lm[:, 1] *= h
            lm[:, 2] *= w
    row["n_hands"] = len(hands)
    if hand is None:
        row["detected"] = 0
        return row
    row.update(detected=1, handedness=hand.handedness, hand_score=round(hand.score, 4))
    row.update({c: round(float(v), 3) for c, v in zip(LM_COLS, lm.reshape(-1))})
    row.update({c: round(float(v), 5) for c, v in zip(WORLD_COLS, hand.world.reshape(-1))})
    if item.get("hagrid_lm"):
        ref = np.asarray(json.loads(item["hagrid_lm"]), dtype=np.float64)
        if ref.shape == (21, 2):
            ref = ref * [w, h]
            size = max(np.ptp(lm[:, 0]), np.ptp(lm[:, 1]), 1.0)
            row["hagrid_diff"] = round(float(np.linalg.norm(lm[:, :2] - ref, axis=1).mean() / size), 4)
    return row


_DET = None
_MARGIN = 1.5


def _init(margin: float):
    global _DET, _MARGIN
    from src.landmarks import HandDetector
    _DET = HandDetector(num_hands=2)
    _MARGIN = margin


def _work(item: dict) -> dict:
    return process(item, _DET, _MARGIN)


def load_items(args) -> list[dict]:
    if args.images_dir:
        items = []
        for p in sorted(Path(args.images_dir).rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                rel = p.relative_to(args.images_dir)
                label = rel.parts[0] if len(rel.parts) > 1 else "unknown"
                items.append({"image_id": p.stem, "hand_idx": 0, "label": label, "source": "folder",
                              "user_id": args.person, "split": "", "path": str(p.resolve())})
        return items
    manifests = args.manifest or [m for m in DEFAULT_MANIFESTS if m.exists()]
    if not manifests:
        sys.exit("No manifest found. Run download_hagrid_subset.py / download_ipn_subset.py first.")
    items = []
    for m in manifests:
        with open(m, newline="", encoding="utf-8") as f:
            items += list(csv.DictReader(f))
    return items


def key(r: dict) -> tuple:
    return r["image_id"], str(r.get("hand_idx", "")), r["label"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Extract MediaPipe hand landmarks to CSV.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--manifest", type=Path, nargs="+",
                     help="one or more manifests (default: data/hagrid and data/ipn manifests that exist)")
    src.add_argument("--images-dir", type=Path, help="folder with one subfolder per label")
    ap.add_argument("--person", default="unknown", help="user_id for --images-dir images")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "landmarks_raw.csv")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--margin", type=float, default=1.5,
                    help="crop side = margin x the larger side of the hand box")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (testing)")
    args = ap.parse_args(argv)

    items = load_items(args)
    if args.limit:
        items = items[:args.limit]
    done_ids = set()
    if args.out.exists():
        with open(args.out, newline="", encoding="utf-8") as f:
            done_ids = {key(r) for r in csv.DictReader(f)}
    todo = [it for it in items if key(it) not in done_ids]
    print(f"{len(items)} images, {len(done_ids)} already done, {len(todo)} to process "
          f"with {args.workers} worker(s).")
    if not todo:
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists()
    t0, n, found = time.time(), 0, 0
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            wr.writeheader()
        if args.workers > 1:
            pool = Pool(args.workers, initializer=_init, initargs=(args.margin,))
            results = pool.imap_unordered(_work, todo, chunksize=16)
        else:
            _init(args.margin)
            pool, results = None, map(_work, todo)
        try:
            for row in results:
                wr.writerow(row)
                n += 1
                found += int(row.get("detected", 0))
                if n % 200 == 0 or n == len(todo):
                    f.flush()
                    print(f"  {n}/{len(todo)}  hand found in {found / n:.1%}  "
                          f"({n / (time.time() - t0):.1f} img/s)", flush=True)
        finally:
            if pool:
                pool.close()
                pool.join()

    summarize(args.out)
    return 0


def summarize(path: Path) -> None:
    stats: dict[tuple, dict] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = stats.setdefault((r["label"], r.get("source", "")), {"n": 0, "det": 0, "diff": []})
            s["n"] += 1
            s["det"] += int(r["detected"] or 0)
            if r.get("hagrid_diff"):
                s["diff"].append(float(r["hagrid_diff"]))
    out = path.with_name(path.stem + "_summary.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["label", "source", "samples", "hand_found", "median_hagrid_diff"])
        print(f"\nSaved {path}\n{'label':<12}{'source':<11}{'samples':>8}{'found':>8}{'HaGRID diff':>13}")
        for (label, source), s in sorted(stats.items()):
            med = float(np.median(s["diff"])) if s["diff"] else float("nan")
            wr.writerow([label, source, s["n"], round(s["det"] / s["n"], 4), round(med, 4)])
            print(f"{label:<12}{source:<11}{s['n']:>8}{s['det'] / s['n']:>8.1%}{med:>13.3f}")
    print(f"Summary in {out}")


if __name__ == "__main__":
    sys.exit(main())
