from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.filters import ONE_EURO_PX
from src.swipe import POINTS, SwipeSettings, detect, track

ROOT = Path(__file__).resolve().parents[1]
FILTERS = {
    "raw": ("ma", {"window": 1}),
    "ma": ("ma", {"window": 5}),
    "lp": ("lp", {"alpha": 1 / 3}),
    "oe": ("oe", dict(ONE_EURO_PX)),
}
FILTER_LABEL = {"raw": "no filter", "ma": "moving average (5)", "lp": "low-pass (1/3)", "oe": "1€ filter"}
POINT_LABEL = {"wrist": "wrist", "middle_mcp": "middle knuckle", "middle_tip": "middle fingertip"}
FILTER_COLORS = {"raw": "#8c959f", "ma": "#e69f00", "lp": "#009e73", "oe": "#0072b2"}
POINT_COLORS = {"wrist": "#cc79a7", "middle_mcp": "#e69f00", "middle_tip": "#0072b2"}
EXPECTED = {"throw_left": "swipe_left", "throw_right": "swipe_right"}
SETTING = ("point", "filter", "speed", "min_frames", "min_travel")
INK, MUTED = "#1f2328", "#59636e"


def settings_for(point: str, fname: str, speed=4.0, min_frames=3, min_travel=1.0) -> SwipeSettings:
    kind, params = FILTERS[fname]
    return SwipeSettings(speed=speed, min_frames=min_frames, min_travel=min_travel, point=POINTS[point],
                         filter=kind, filter_params=params)


def clip_outcomes(job):
    path, label, after, configs, grid = job
    z = np.load(path)
    lm, t, seg = z["lm"], z["t_ms"], z["in_segment"].astype(bool)
    idx = np.flatnonzero(seg)
    if len(idx) == 0:
        return []
    first, last = idx[0], idx[-1]
    window = np.zeros(len(t), dtype=bool)
    window[first:min(len(t), last + 1 + after)] = True
    found = float(z["detected"][seg].mean())
    out = []
    for point, fname in configs:
        tracked = track(lm, t, settings_for(point, fname))
        for speed, mf, travel in grid:
            events = detect(lm, t, settings_for(point, fname, speed, mf, travel), tracked=tracked)
            row = {"point": point, "filter": fname, "speed": speed, "min_frames": mf, "min_travel": travel,
                   "found": found, "segment_frames": len(idx)}
            if label in EXPECTED:
                inside = [(i, e) for i, e in events if window[i]]
                if inside:
                    i, e = inside[0]
                    row.update(result="correct" if e == EXPECTED[label] else "wrong",
                               latency=float(t[i] - t[first]), detections=len(inside))
                else:
                    row.update(result="missed", latency=np.nan, detections=0)
            else:
                n_false = sum(1 for i, _ in events if seg[i])
                row.update(result="false" if n_false else "none", latency=np.nan, detections=n_false)
            out.append(row)
    return out


def key_of(r) -> tuple:
    return tuple(r[k] for k in SETTING)


def summarize(rows: list[dict], labels: list[str], fps: float) -> list[dict]:
    groups: dict[tuple, list] = {}
    for r, lab in zip(rows, labels):
        groups.setdefault(key_of(r), []).append((r, lab))
    table = []
    for k, items in groups.items():
        throws = [r for r, lab in items if lab in EXPECTED]
        idle = [r for r, lab in items if lab not in EXPECTED]
        n = max(len(throws), 1)
        minutes = sum(r["segment_frames"] for r in idle) / fps / 60
        lat = [r["latency"] for r in throws if r["result"] == "correct"]
        table.append({
            **dict(zip(SETTING, k)), "throws": len(throws),
            "correct": round(sum(r["result"] == "correct" for r in throws) / n, 4),
            "wrong": round(sum(r["result"] == "wrong" for r in throws) / n, 4),
            "missed": round(sum(r["result"] == "missed" for r in throws) / n, 4),
            "no_gesture_clips": len(idle), "no_gesture_minutes": round(minutes, 2),
            "false_per_min": round(sum(r["detections"] for r in idle) / max(minutes, 1e-9), 3),
            "false_clip_rate": round(sum(r["result"] == "false" for r in idle) / max(len(idle), 1), 4),
            "latency_median_ms": round(float(np.median(lat)), 1) if lat else "",
        })
    return table


def choose(table: list[dict], max_false: float) -> dict:
    ok = [r for r in table if r["false_per_min"] <= max_false] or table
    return max(ok, key=lambda r: (r["correct"] - r["wrong"], -r["false_per_min"], r["speed"]))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def _style(ax, title):
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xlabel("false swipes per minute of no_gesture video", fontsize=8, color=MUTED)
    ax.set_ylabel("throws detected, right direction", fontsize=8, color=MUTED)
    ax.grid(color="#d0d7de", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.legend(fontsize=8, frameon=False, loc="lower right")


def _curve(ax, table, chosen, color, label, max_x):
    pts = sorted((r["false_per_min"], r["correct"]) for r in table
                 if (r["point"], r["filter"], r["min_frames"], r["min_travel"]) ==
                 (chosen["point"], chosen["filter"], chosen["min_frames"], chosen["min_travel"])
                 and r["false_per_min"] <= max_x)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2, marker="o", ms=3.5, label=label)
    sel = next(r for r in table if key_of(r) == key_of(chosen))
    ax.plot(sel["false_per_min"], sel["correct"], marker="o", ms=10, mfc="none", mec=color, mew=2)


def plot_curves(test_table, chosen, best, path: Path, max_false: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    max_x = 6 * max(max_false, 0.5)
    for point in POINTS:
        if (point, best["filter"]) in chosen:
            _curve(axes[0], test_table, chosen[(point, best["filter"])], POINT_COLORS[point],
                   POINT_LABEL[point], max_x)
    for fname in FILTERS:
        if (best["point"], fname) in chosen:
            _curve(axes[1], test_table, chosen[(best["point"], fname)], FILTER_COLORS[fname],
                   FILTER_LABEL[fname], max_x)
    for ax in axes:
        ax.axvline(max_false, color=MUTED, lw=1, ls="--")
    _style(axes[0], f"Which landmark ({FILTER_LABEL[best['filter']]})")
    _style(axes[1], f"Which filter ({POINT_LABEL[best['point']]})")
    fig.suptitle("Swipe detector on the IPN test people. Each point is one speed threshold; "
                 "circle = setting chosen on the training people", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_example(clips, results, best, test_split, path: Path) -> None:
    wanted = [("throw_left", "correct"), ("throw_right", "correct"), ("throw_right", "missed")]
    picks = [next((c for c in clips if c["label"] == lab and c["split"] == test_split
                   and results.get(c["clip_id"]) == res), None) for lab, res in wanted]
    picks = [c for c in picks if c is not None]
    if not picks:
        return
    s = settings_for(best["point"], best["filter"], best["speed"], best["min_frames"], best["min_travel"])
    lines = [(settings_for("wrist", best["filter"]), POINT_COLORS["wrist"], f"wrist, {FILTER_LABEL[best['filter']]}"),
             (settings_for(best["point"], "raw"), FILTER_COLORS["raw"], f"{POINT_LABEL[best['point']]}, no filter"),
             (s, POINT_COLORS[best["point"]], f"{POINT_LABEL[best['point']]}, {FILTER_LABEL[best['filter']]}")]
    fig, axes = plt.subplots(1, len(picks), figsize=(5.2 * len(picks), 4.0), squeeze=False)
    for ax, c in zip(axes[0], picks):
        z = np.load(c["file"])
        t = z["t_ms"] / 1000
        seg = z["in_segment"].astype(bool)
        ax.axvspan(t[seg][0], t[seg][-1], color="#d0d7de", alpha=0.6, lw=0, label="annotated throw")
        for st, color, name in lines:
            x, _, palm = track(z["lm"], z["t_ms"], st)
            v = np.concatenate([[np.nan], np.diff(x) / np.diff(t)]) / palm
            ax.plot(t, v, color=color, lw=1.8 if st is s else 1.0, label=name)
        for sign in (1, -1):
            ax.axhline(sign * s.speed, color=MUTED, lw=1, ls="--")
        top = ax.get_ylim()[1]
        for i, e in detect(z["lm"], z["t_ms"], s):
            ax.axvline(t[i], color=INK, lw=1.2)
            ax.text(t[i], top * 0.92, " " + e, fontsize=8, color=INK)
        ax.set_title(f"{c['label']}, {results[c['clip_id']]}  ({c['clip_id']})", fontsize=9, color=INK)
        ax.set_xlabel("time (s)", fontsize=8, color=MUTED)
        ax.set_ylabel("x speed (palm sizes / s), + = image right", fontsize=8, color=MUTED)
        ax.tick_params(labelsize=8, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="lower center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Task 18: tune and test the swipe detector on the IPN clips.")
    ap.add_argument("--sequences", type=Path, default=ROOT / "data" / "sequences")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--clips-out", type=Path, default=ROOT / "data" / "predictions_task18.csv")
    ap.add_argument("--points", nargs="+", default=list(POINTS), choices=list(POINTS))
    ap.add_argument("--filters", nargs="+", default=list(FILTERS), choices=list(FILTERS))
    ap.add_argument("--speeds", nargs="+", type=float, default=[2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30])
    ap.add_argument("--min-frames", nargs="+", type=int, default=[2, 3])
    ap.add_argument("--min-travel", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--after", type=int, default=10, help="frames after the throw where a detection still counts")
    ap.add_argument("--max-false", type=float, default=0.5, help="false swipes per minute allowed when choosing")
    ap.add_argument("--limit", type=int, default=0, help="only N random clips (testing)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)

    index = args.sequences / "clips.csv"
    if not index.exists():
        sys.exit(f"{index} not found. Run extract_sequences.py first.")
    with open(index, newline="", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))
    for c in clips:
        c["file"] = str(args.sequences / "raw" / f"{c['clip_id']}.npz")
    clips = [c for c in clips if Path(c["file"]).exists()]
    if args.limit:
        keep = np.sort(np.random.default_rng(args.seed).permutation(len(clips))[:args.limit])
        clips = [clips[i] for i in keep]
    fps = float(np.median([float(c["fps"]) for c in clips]))
    configs = list(itertools.product(args.points, args.filters))
    grid = list(itertools.product(args.speeds, args.min_frames, args.min_travel))
    print(f"{len(clips)} clips, {len(configs)} landmark/filter pairs x {len(grid)} settings", flush=True)

    jobs = [(c["file"], c["label"], args.after, configs, grid) for c in clips]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            per_clip = pool.map(clip_outcomes, jobs, chunksize=4)
    else:
        per_clip = [clip_outcomes(j) for j in jobs]
    rows, row_clips = [], []
    for c, outs in zip(clips, per_clip):
        rows += outs
        row_clips += [c] * len(outs)

    splits = sorted({c["split"] for c in clips})
    tables = {sp: summarize([r for r, c in zip(rows, row_clips) if c["split"] == sp],
                            [c["label"] for c in row_clips if c["split"] == sp], fps) for sp in splits}
    tune = "train" if "train" in tables else splits[0]
    test = next((sp for sp in ("test", "val") if sp in tables), splits[-1])
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "task18_swipe_grid.csv", [{"split": sp, **r} for sp in splits for r in tables[sp]])

    chosen, results = {}, []
    for cfg in configs:
        c = choose([r for r in tables[tune] if (r["point"], r["filter"]) == cfg], args.max_false)
        chosen[cfg] = c
        for sp in dict.fromkeys((tune, test)):
            r = next(r for r in tables[sp] if key_of(r) == key_of(c))
            results.append({"split": sp, "class": "all", **r})
    best = max((r for r in results if r["split"] == tune and r["class"] == "all"),
               key=lambda r: (r["correct"] - r["wrong"], -r["false_per_min"]))
    for lab in EXPECTED:
        sub = [(r, c["label"]) for r, c in zip(rows, row_clips) if key_of(r) == key_of(best)
               and c["split"] == test and c["label"] in (lab, "no_gesture")]
        results.append({"split": test, "class": lab, **summarize([a for a, _ in sub], [b for _, b in sub], fps)[0]})
    write_csv(args.out / "task18_swipe_results.csv", results)

    per_clip_rows = [{"clip_id": c["clip_id"], "label": c["label"], "user_id": c["user_id"], "split": c["split"],
                      "result": r["result"], "latency_ms": "" if np.isnan(r["latency"]) else round(r["latency"], 1),
                      "detections": r["detections"], "found_rate": round(r["found"], 3)}
                     for r, c in zip(rows, row_clips) if key_of(r) == key_of(best)]
    args.clips_out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.clips_out, per_clip_rows)

    plot_curves(tables[test], chosen, best, args.out / "task18_swipe_curve.png", args.max_false)
    plot_example(clips, {r["clip_id"]: r["result"] for r in per_clip_rows}, best, test,
                 args.out / "task18_swipe_example.png")

    for r in results:
        print(f"  {POINT_LABEL[r['point']]:<17}{FILTER_LABEL[r['filter']]:<19}{r['split']:<6}{r['class']:<12}"
              f"speed {r['speed']:<5} frames {r['min_frames']} travel {r['min_travel']:<4} "
              f"correct {r['correct']:.3f} wrong {r['wrong']:.3f} missed {r['missed']:.3f}  "
              f"false/min {r['false_per_min']:.2f}  latency {r['latency_median_ms']} ms")
    print(f"\nBest on {tune}: {POINT_LABEL[best['point']]}, {FILTER_LABEL[best['filter']]}, speed {best['speed']} "
          f"palm sizes/s, {best['min_frames']} frames, travel {best['min_travel']} (tested on {test})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
