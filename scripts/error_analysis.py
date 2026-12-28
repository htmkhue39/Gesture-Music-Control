"""Task 26: final figures and error analysis.

    python scripts/error_analysis.py                 # everything (~3 min, reads the HaGRID images)
    python scripts/error_analysis.py --no-images     # skip the brightness of the hand boxes
    python scripts/error_analysis.py --only-live     # only the live figures (no data/ needed)

Parts:

1. Confusions of the final model (RBF SVM on `ux`, C = 10, gamma = scale, as in the demo), from
   5-fold cross-validation grouped by person with the folds of tasks 11-12, separately for the
   gestures, the HaGRID no_gesture images and the resting second hands; once on all hands and
   once on the hands whose landmarks belong to them (see `src/error_analysis.py`).
2. When MediaPipe loses the hand: HaGRID hands found against the size and brightness of the
   hand box; IPN Hand clips: speed and position of the hand just before it is lost.
3. Live (task 22): label shares per frame in the gesture sessions, and the figures of the
   false commands, the delay and the replay trade-off, from results/task22_*.csv.

Writes results/task26_*.csv and results/task26_*.png and prints the numbers for the notes.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.error_analysis import (binned_rate, confusion_by_kind, frame_speeds, hand_kind,
                                label_shares, landmarks_in_crop, loss_events, top_confusions)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
GESTURES = ["palm", "like", "dislike", "peace", "call"]
CLASSES = GESTURES + ["no_gesture"]
KINDS = GESTURES + ["no_gesture", "idle"]
KIND_NAMES = {"no_gesture": "no_gesture images", "idle": "resting second hands"}
SIZE_EDGES = [0, 60, 90, 120, 160, 220, 300, 10_000]
BRIGHT_EDGES = [0, 40, 60, 80, 100, 130, 160, 256]
IPN_POINT = 9                      # middle-finger knuckle: the steadiest point of the hand

BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#9ca3af"
INK, MUTED, GRID = "#111827", "#4b5563", "#e5e7eb"


# ---------------------------------------------------------------- reading


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_manifest() -> dict:
    """(image_id, hand_idx) -> HaGRID manifest row (with the hand box)."""
    return {(r["image_id"], r["hand_idx"]): r for r in read_csv(DATA / "hagrid" / "manifest.csv")}


def folder_of(row: dict) -> str:
    """The class folder of the image: data/hagrid/images/<folder>/<id>.jpg."""
    return Path(row["path"]).parent.name


def in_training_set(row: dict) -> bool:
    """The 10,111 hands of tasks 11-12: the six classes, and the resting second hands of the
    five gesture images (not those of the backup classes ok, rock and stop)."""
    if row["source"] == "class":
        return row["label"] in CLASSES
    return row["source"] == "idle_hand" and folder_of(row) in GESTURES


def own_landmarks(raw: list[dict], manifest: dict) -> dict:
    """(image_id, hand_idx) -> True if the hand was found and its landmarks are its own."""
    out = {}
    for r in raw:
        key = (r["image_id"], r["hand_idx"])
        if r["detected"] != "1" or key not in manifest:
            out[key] = False
            continue
        m = manifest[key]
        xy = np.array([[float(r[f"x{i}"]), float(r[f"y{i}"])] for i in range(21)])
        bbox = tuple(float(m[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
        out[key] = landmarks_in_crop(xy, bbox, int(float(r["img_w"])), int(float(r["img_h"])))
    return out


# ---------------------------------------------------------------- 1. confusions


def out_of_fold(norm_rows: list[dict], train_mask: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
    """Predicted class and its probability for each hand, from 5 folds grouped by person.

    `train_mask` (default: all) leaves hands out of the training folds; every hand is still
    predicted, and the folds stay the same.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    from src.classify import UX_COLS
    from src.gesture_model import train_model

    X = np.array([[float(r[c]) for c in UX_COLS] for r in norm_rows])
    y = np.array([r["label"] for r in norm_rows])
    groups = np.array([r["user_id"] for r in norm_rows])
    pred = np.empty(len(y), dtype=object)
    conf = np.zeros(len(y))
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(folds.split(X, y, groups)):
        if train_mask is not None:
            tr = tr[train_mask[tr]]
        model = train_model(X[tr], y[tr])
        proba = model.predict_proba(X[te])
        best = proba.argmax(axis=1)            # the demo takes the most probable class
        pred[te] = model.classes_[best]
        conf[te] = proba[np.arange(len(te)), best]
        print(f"  fold {k + 1}/5 done")
    return pred, conf


def confusion_part(out: Path) -> dict:
    norm = [r for r in read_csv(DATA / "landmarks_norm.csv") if in_training_set(r)]
    raw = [r for r in read_csv(DATA / "landmarks_raw.csv") if in_training_set(r)]
    manifest = read_manifest()
    own = own_landmarks(raw, manifest)
    print(f"Confusions: {len(norm)} hands, final model, 5 folds by person")
    pred, conf = out_of_fold(norm)
    labels = np.array([r["label"] for r in norm])
    kinds = np.array([hand_kind(r["label"], r["source"]) for r in norm])
    is_own = np.array([own[(r["image_id"], r["hand_idx"])] for r in norm])

    rows, tables = [], {}
    for subset, mask in (("all", np.ones(len(norm), bool)), ("own_landmarks", is_own)):
        table = confusion_by_kind(kinds[mask], pred[mask], KINDS, CLASSES)
        tables[subset] = table
        for kind, counts in zip(KINDS, table):
            rows.append({"hands": subset, "kind": kind, "n": int(counts.sum()),
                         **{c: int(v) for c, v in zip(CLASSES, counts)}})
    write_csv(out / "task26_confusion.csv", rows)

    wrong = []
    for kind in KINDS:
        m = kinds == kind
        wrong.append({"kind": kind, "hands": int(m.sum()), "wrong_hand": int((m & ~is_own).sum()),
                      "share": round(float((m & ~is_own).sum() / m.sum()), 4),
                      "errors_all": int((m & (pred != labels)).sum()),
                      "errors_of_wrong_hands": int((m & ~is_own & (pred != labels)).sum())})
    write_csv(out / "task26_wrong_hands.csv", wrong)

    err = pred != labels
    acc_all, acc_own = 1 - err.mean(), 1 - err[is_own].mean()
    idle = kinds == "idle"
    idle_own = idle & is_own
    gest_pred = np.isin(pred, GESTURES)
    accepted = conf >= 0.75
    summary = {
        "hands": len(norm), "wrong_hand": int((~is_own).sum()),
        "acc_all": acc_all, "acc_own": acc_own,
        "idle_recall_all": float((pred[idle] == "no_gesture").mean()),
        "idle_recall_own": float((pred[idle_own] == "no_gesture").mean()),
        "idle_errors": int((idle & err).sum()),
        "idle_errors_wrong_hand": int((idle & err & ~is_own).sum()),
        "idle_fires_all": float((idle & gest_pred & accepted).sum() / idle.sum()),
        "idle_fires_own": float((idle_own & gest_pred & accepted).sum() / idle_own.sum()),
        "top_own": [(str(t), str(p), c)
                    for t, p, c in top_confusions(labels[is_own], pred[is_own], 6)],
        "errors_own": int(err[is_own].sum()),
        "errors_own_confident": int((err & is_own & accepted & gest_pred).sum()),
    }
    print(f"  accuracy {acc_all:.4f} on all hands, {acc_own:.4f} on the "
          f"{is_own.sum()} hands with their own landmarks ({summary['wrong_hand']} wrong-hand)")
    print("  retrained without the wrong-hand landmarks (same folds):")
    pred_clean, _ = out_of_fold(norm, train_mask=is_own)
    summary["acc_own_retrained"] = float((pred_clean[is_own] == labels[is_own]).mean())
    print(f"  accuracy on the hands with their own landmarks: {acc_own:.4f} -> "
          f"{summary['acc_own_retrained']:.4f}")
    write_csv(out / "task26_retrain.csv", [
        {"trained_on": "all hands", "acc_own_landmarks": round(acc_own, 4)},
        {"trained_on": "without wrong-hand landmarks",
         "acc_own_landmarks": round(summary["acc_own_retrained"], 4)}])
    print(f"  resting hands: recall {summary['idle_recall_all']:.3f} -> "
          f"{summary['idle_recall_own']:.3f}; {summary['idle_errors_wrong_hand']} of "
          f"{summary['idle_errors']} errors are wrong-hand landmarks")
    print(f"  resting hands that would fire (gesture, p >= 0.75): {summary['idle_fires_all']:.3f}"
          f" -> {summary['idle_fires_own']:.3f}")
    print(f"  own landmarks: {summary['errors_own']} errors, {summary['errors_own_confident']}"
          f" of them a gesture with p >= 0.75; top: {summary['top_own']}")
    plot_confusion(tables, acc_all, acc_own, out / "task26_confusion.png")
    return summary


def plot_confusion(tables: dict, acc_all: float, acc_own: float, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm

    cmap = LinearSegmentedColormap.from_list("grey_blue", ["#f3f4f6", BLUE])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    titles = {"all": f"All 10,111 hands: {acc_all:.1%} right",
              "own_landmarks": f"Without the 300 wrong-hand landmarks: {acc_own:.1%} right"}
    for ax, (subset, table) in zip(axes, tables.items()):
        share = table / np.maximum(table.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap=cmap, norm=PowerNorm(0.4, vmin=0, vmax=1), aspect="auto")
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                v = table[i, j]
                if v:
                    ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=10,
                            color="white" if share[i, j] > 0.3 else INK,
                            fontweight="bold" if i != j and v >= 20 else "normal")
        ax.set_xticks(range(len(CLASSES)), CLASSES, fontsize=10, color=MUTED)
        ax.set_yticks(range(len(KINDS)), [KIND_NAMES.get(k, k) for k in KINDS], fontsize=10,
                      color=MUTED)
        ax.set_xlabel("predicted", fontsize=10, color=MUTED)
        ax.set_title(titles[subset], fontsize=11, color=INK, loc="left")
        ax.axhline(4.5, color="white", lw=3)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("hand", fontsize=10, color=MUTED)
    fig.suptitle("Most errors of the resting second hands are landmarks taken from the other, "
                 "gesturing hand", fontsize=12, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Final model (RBF SVM, ux), 5-fold cross-validation grouped by person. "
             "Colour: share of the row.", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 2. hand loss


def brightness_of_boxes(rows: list[dict], manifest: dict) -> dict:
    """(image_id, hand_idx) -> mean grey level (0-255) inside the hand box."""
    import cv2

    out = {}
    for n, r in enumerate(rows, 1):
        key = (r["image_id"], r["hand_idx"])
        m = manifest[key]
        img = cv2.imread(str(ROOT / m["path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            out[key] = math.nan
            continue
        h, w = img.shape
        bx, by, bw, bh = (float(m[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
        box = img[max(int(by * h), 0):int((by + bh) * h), max(int(bx * w), 0):int((bx + bw) * w)]
        out[key] = float(box.mean()) if box.size else math.nan
        if n % 2000 == 0:
            print(f"  brightness: {n}/{len(rows)} images")
    return out


def hagrid_loss_part(out: Path, images: bool) -> dict:
    raw = [r for r in read_csv(DATA / "landmarks_raw.csv") if in_training_set(r)]
    manifest = read_manifest()
    raw = [r for r in raw if (r["image_id"], r["hand_idx"]) in manifest]
    own = own_landmarks(raw, manifest)
    found = np.array([own[(r["image_id"], r["hand_idx"])] for r in raw])
    size = []
    for r in raw:
        m = manifest[(r["image_id"], r["hand_idx"])]
        w, h = float(r["img_w"] or 0), float(r["img_h"] or 0)
        size.append(max(float(m["bbox_w"]) * w, float(m["bbox_h"]) * h) if w else math.nan)
    size = np.array(size)
    print(f"HaGRID hand found: {found.mean():.3f} of {len(raw)} selected hands "
          f"(own landmarks; {sum(r['detected'] == '1' for r in raw) / len(raw):.3f} with any hand)")
    rows = [{"measure": "box_px", **b} for b in binned_rate(size, found, SIZE_EDGES)]
    bright = None
    if images:
        b = brightness_of_boxes(raw, manifest)
        bright = np.array([b[(r["image_id"], r["hand_idx"])] for r in raw])
        rows += [{"measure": "brightness", **x} for x in binned_rate(bright, found, BRIGHT_EDGES)]
    for r in rows:
        r["rate"] = round(r["rate"], 4) if not math.isnan(r["rate"]) else ""
    write_csv(out / "task26_hand_found.csv", rows)
    for r in rows:
        print(f"  {r['measure']:10s} {r['lo']:>5}-{r['hi']:<6} n={r['n']:5d} found={r['rate']}")
    plot_hand_found(rows, out / "task26_hand_found.png")
    return {"found": float(found.mean()), "selected": len(raw),
            "found_any": sum(r["detected"] == "1" for r in raw) / len(raw)}


def plot_hand_found(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    measures = [m for m in ("box_px", "brightness") if any(r["measure"] == m for r in rows)]
    labels = {"box_px": ("larger side of the hand box (pixels)", SIZE_EDGES),
              "brightness": ("mean grey level in the hand box (0 = black, 255 = white)",
                             BRIGHT_EDGES)}
    fig, axes = plt.subplots(1, len(measures), figsize=(6 * len(measures), 4.2), squeeze=False)
    for ax, m in zip(axes[0], measures):
        sel = [r for r in rows if r["measure"] == m and r["rate"] != ""]
        names = [f"{r['lo']}–{r['hi']}" if r["hi"] < 10_000 else f"≥ {r['lo']}" for r in sel]
        x = np.arange(len(sel))
        rates = np.array([float(r["rate"]) for r in sel]) * 100
        ax.plot(x, rates, color=BLUE, lw=2, marker="o", ms=6)
        for xi, r, rate in zip(x, sel, rates):
            ax.annotate(f"{rate:.0f} %\nn={r['n']:,}", (xi, rate), textcoords="offset points",
                        xytext=(0, -30 if rate > 80 else 8), ha="center", fontsize=8, color=MUTED)
        ax.set_xticks(x, names, fontsize=9, color=MUTED)
        ax.set_ylim(60, 100)
        ax.set_xlabel(labels[m][0], fontsize=10, color=MUTED)
        ax.set_ylabel("hands found by MediaPipe (%)", fontsize=10, color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=9, colors=MUTED)
    fig.suptitle("MediaPipe misses small and dark hands (HaGRIDv2 subset, 10,373 hands)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ipn_loss_part(out: Path) -> dict:
    clips = read_csv(DATA / "sequences" / "clips.csv")
    speeds, events = defaultdict(list), defaultdict(list)
    frames, found = Counter(), Counter()
    for c in clips:
        d = np.load(ROOT / c["path"])
        detected, seg = d["detected"].astype(bool), d["in_segment"].astype(bool)
        xy = d["lm"][:, IPN_POINT, :2].astype(float)
        label = c["label"]
        frames[label] += int(seg.sum())
        found[label] += int((seg & detected).sum())
        sp = frame_speeds(xy)
        speeds[label] += [s for s in sp[seg & detected] if np.isfinite(s)]
        events[label] += loss_events(detected, xy, int(d["img_w"]), int(d["img_h"]), mask=seg)
    rows = []
    for label in ("throw_left", "throw_right", "no_gesture"):
        ev, sp = events[label], np.array(speeds[label])
        before = np.array([e["speed_before"] for e in ev])
        gaps = np.array([e["gap"] for e in ev])
        edge = np.array([e["edge_px"] for e in ev])
        rows.append({
            "label": label, "segment_frames": frames[label],
            "hand_found": round(found[label] / frames[label], 4), "losses": len(ev),
            "speed_median_px": round(float(np.median(sp)), 1),
            "speed_p90_px": round(float(np.percentile(sp, 90)), 1),
            "speed_before_loss_median_px": round(float(np.nanmedian(before)), 1),
            "losses_after_fast_frame": round(float(np.nanmean(before > np.percentile(sp, 90))), 3),
            "losses_near_border": round(float(np.mean(edge < 40)), 3),
            "gap_median_frames": float(np.median(gaps)),
            "gaps_of_1_2_frames": round(float(np.mean(gaps <= 2)), 3)})
    write_csv(out / "task26_ipn_loss.csv", rows)
    print("IPN hand loss (inside the annotated segments):")
    for r in rows:
        print("  " + ", ".join(f"{k}={v}" for k, v in r.items()))
    plot_ipn_loss(speeds, events, out / "task26_ipn_loss.png")
    return {r["label"]: r for r in rows}


def plot_ipn_loss(speeds: dict, events: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    sp = np.array(speeds["throw_left"] + speeds["throw_right"])
    before = np.array([e["speed_before"] for lab in ("throw_left", "throw_right")
                       for e in events[lab]])
    before = before[np.isfinite(before)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for values, color, name, y in ((sp, GREY, "every frame with a hand", 40),
                                   (before, BLUE, "last frame before the hand is lost", 18)):
        v = np.sort(values)
        ax.plot(v, np.arange(1, len(v) + 1) / len(v) * 100, color=color, lw=2.2)
        ax.text(32, y, f"{name}\nmedian {np.median(v):.0f} px/frame", fontsize=9,
                color=BLUE if color == BLUE else MUTED)
    ax.set_xlim(0, 60)
    ax.set_xlabel("speed of the middle knuckle (pixels per frame, 640 × 480 video at 30 fps)",
                  fontsize=10, color=MUTED)
    ax.set_ylabel("share of frames at or below (%)", fontsize=10, color=MUTED)
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9, colors=MUTED)
    ax.set_title("In a swipe, MediaPipe loses the hand when it moves fast (IPN Hand throws)",
                 fontsize=12, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 3. live


def live_part(out: Path) -> None:
    logs = RESULTS / "task22_logs"
    rows = []
    for g in GESTURES:
        labels = [r["label"] for p in sorted(logs.glob(f"*_{g}.csv")) for r in read_csv(p)]
        shares = label_shares(labels)
        n = sum(1 for lab in labels if lab)
        rows.append({"gesture": g, "frames_with_hand": n,
                     **{c: round(shares.get(c, 0.0), 4) for c in CLASSES}})
    write_csv(out / "task26_live_labels.csv", rows)
    print("Live gesture sessions, share of frames with a hand per label:")
    for r in rows:
        print("  " + ", ".join(f"{k}={v}" for k, v in r.items()))

    sessions = read_csv(RESULTS / "task22_sessions.csv")
    delays = read_csv(RESULTS / "task22_delays.csv")
    replay = read_csv(RESULTS / "task22_replay.csv")
    plot_live_false(sessions, out / "task26_live_false.png")
    plot_live_delay(sessions, delays, out / "task26_live_delay.png")
    plot_tradeoff(replay, out / "task26_tradeoff.png")


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9, colors=MUTED)


def plot_live_false(sessions: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    normal = [s for s in sessions if s["kind"] == "normal"]
    normal.sort(key=lambda s: (s["person"], s["detail"]))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = np.arange(len(normal))[::-1]
    for yi, s in zip(y, normal):
        rate, n = float(s["events_per_min"]), int(s["events"])
        color = BLUE if s["detail"] == "mixed" else GREY
        ax.barh(yi, rate, color=color, height=0.6)
        ax.text(rate + 0.02, yi, f"{n} in {float(s['minutes']):.1f} min, hand in view "
                f"{float(s['hand_share']):.0%}", va="center", fontsize=9, color=MUTED)
    ax.set_yticks(y, [f"{s['person'].capitalize()}, {s['detail']}" for s in normal],
                  fontsize=10, color=MUTED)
    ax.set_xlim(0, 2)
    ax.set_xlabel("false commands per minute", fontsize=10, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    total_min = sum(float(s["minutes"]) for s in normal)
    total = sum(int(s["events"]) for s in normal)
    ax.set_title(f"False commands come when the hands are busy near the camera "
                 f"({total} in {total_min:.1f} min)", fontsize=11, color=INK, loc="left")
    fig.text(0.01, 0.01, "blue: hands busy (drinking, phone, talking with the hands); "
             "grey: typing and reading", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_live_delay(sessions: list[dict], delays: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    people = sorted({d["person"] for d in delays})
    fps = {p: np.median([float(s["fps"]) for s in sessions
                         if s["person"] == p and s["kind"] != "normal"]) for p in people}
    people.sort(key=lambda p: -fps[p])
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, p in enumerate(people):
        v = np.array([float(d["delay_ms"]) for d in delays if d["person"] == p])
        color = ORANGE if fps[p] < 20 else BLUE
        ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=14, color=color, alpha=0.6, lw=0)
        med = float(np.median(v))
        ax.plot([med, med], [i - 0.3, i + 0.3], color=INK, lw=2)
        ax.text(med, i + 0.36, f"median {med:.0f} ms", ha="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(people)), [f"{p.capitalize()}\n{fps[p]:.0f} fps" for p in people],
                  fontsize=10, color=MUTED)
    ax.set_ylim(-0.6, len(people) - 0.3)
    ax.set_xlim(0, 800)
    ax.set_xlabel("delay from the first frame of the gesture to the command (ms)",
                  fontsize=10, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.set_title("The delay follows the camera's frame rate: the rule waits 6 frames",
                 fontsize=11, color=INK, loc="left")
    fig.text(0.01, 0.01, f"One dot per command ({len(delays)}); all 150 attempts fired",
             fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tradeoff(replay: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    thresholds = sorted({float(r["threshold"]) for r in replay})
    for t in thresholds:
        pts = sorted((r for r in replay if float(r["threshold"]) == t),
                     key=lambda r: int(r["min_frames"]))
        x = [float(r["delay_median_ms"]) for r in pts]
        y = [float(r["false_events_per_min"]) for r in pts]
        main = t == 0.75
        ax.plot(x, y, color=BLUE if main else GREY, lw=2.2 if main else 1, marker="o",
                ms=5 if main else 3, zorder=3 if main else 2)
        ax.text(x[0] - 6, y[0], f"{t:g}", ha="right", va="center", fontsize=8,
                color=BLUE if main else MUTED)
        if main:
            for r, xi, yi in zip(pts, x, y):
                recall = float(r["recall"])
                below = int(r["min_frames"]) > 6
                note = f"{r['min_frames']} frames"
                if recall < 1:
                    note += f"\nrecall {recall:.1%}"
                ax.annotate(note, (xi, yi), textcoords="offset points",
                            xytext=(0, -26) if below else (6, 6), ha="center" if below else "left",
                            fontsize=8, color=BLUE)
    chosen = next(r for r in replay if r["chosen"] == "True")
    ax.plot(float(chosen["delay_median_ms"]), float(chosen["false_events_per_min"]), marker="o",
            ms=13, mfc="none", mec=INK, mew=1.8, zorder=4)
    ax.annotate("demo", (float(chosen["delay_median_ms"]), float(chosen["false_events_per_min"])),
                textcoords="offset points", xytext=(-8, -16), ha="right", fontsize=9, color=INK)
    ax.set_xlabel("median delay (ms)", fontsize=10, color=MUTED)
    ax.set_ylabel("false commands per minute", fontsize=10, color=MUTED)
    ax.set_xlim(40, 500)
    ax.set_ylim(-0.12, None)
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    ax.set_title("Waiting 8 frames instead of 6 cuts false commands by two thirds, for 80 ms",
                 fontsize=11, color=INK, loc="left")
    fig.text(0.01, 0.01, "Task 22 logs replayed through the decision rule.\nLines: confidence "
             "threshold (number at the left); points: frames to wait (3, 4, 6, 8, 10, 12).",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--no-images", action="store_true",
                    help="skip the brightness of the hand boxes (reads 10,373 images, ~2 min)")
    ap.add_argument("--only-live", action="store_true",
                    help="only part 3 (needs results/task22_*, not data/)")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.only_live:
        missing = [p for p in (DATA / "landmarks_norm.csv", DATA / "landmarks_raw.csv",
                               DATA / "hagrid" / "manifest.csv", DATA / "sequences" / "clips.csv")
                   if not p.exists()]
        if missing:
            print("missing: " + ", ".join(str(p.relative_to(ROOT)) for p in missing)
                  + "\n(run the data scripts of tasks 5-9 and 13, or use --only-live)")
            return 1
        confusion_part(args.out)
        hagrid_loss_part(args.out, images=not args.no_images)
        ipn_loss_part(args.out)
    live_part(args.out)
    print(f"Written to {args.out}: task26_*.csv, task26_*.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
