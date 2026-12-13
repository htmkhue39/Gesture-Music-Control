"""Filter the landmark sequences of task 13 with the moving average, the first-order low-pass
and the 1-euro filter.

Reads data/sequences/clips.csv and data/sequences/raw/<clip_id>.npz (scripts/extract_sequences.py)
and writes data/sequences/filtered/<clip_id>.npz with the raw landmarks and the three filtered
versions, plus a summary table and an example plot (raw, moving average, low-pass) in results/.

Default settings: moving average of 5 frames, and a low-pass alpha matched to it
(2 / (5 + 1) = 1/3: same lag on a steady movement, same white-noise reduction). The 1-euro
default is the task 14 choice, src.filters.ONE_EURO_PX (min_cutoff 1 Hz, beta 0.03 per pixel,
d_cutoff 1 Hz): less jitter than the 5-frame moving average when the hand is still and far less
delay on fast moves (docs/task14-jitter-delay.md).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.filters import (ONE_EURO_PX, LowPass, MovingAverage, OneEuro, alpha_from_cutoff,
                         filter_sequence, matched_alpha)

ROOT = Path(__file__).resolve().parents[1]
SEQ = ROOT / "data" / "sequences"
META = ("clip_id", "video", "label", "user_id", "split", "start", "end", "fps", "img_w", "img_h")
FRAME_KEYS = ("frame", "t_ms", "in_segment", "detected", "score", "handedness")


def filter_clip(raw_path: Path, out_path: Path, ma: MovingAverage, lp_alpha: float | None,
                lp_cutoff: float | None, oe: OneEuro | None = None) -> dict:
    with np.load(raw_path) as z:
        data = {k: z[k] for k in META + FRAME_KEYS + ("lm",)}
    alpha = lp_alpha if lp_cutoff is None else alpha_from_cutoff(lp_cutoff, float(data["fps"]))
    lp = LowPass(alpha)
    oe = OneEuro(**ONE_EURO_PX) if oe is None else oe
    lm = data["lm"].astype(np.float64)
    data["lm_ma"] = filter_sequence(lm, ma, data["t_ms"]).astype(np.float32)
    data["lm_lp"] = filter_sequence(lm, lp, data["t_ms"]).astype(np.float32)
    data["lm_oe"] = filter_sequence(lm, oe, data["t_ms"]).astype(np.float32)
    data["filters"] = np.array(f"lm_ma: {ma!r}; lm_lp: {lp!r}; lm_oe: {oe!r}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.stem + ".part.npz")
    np.savez_compressed(part, **data)
    part.replace(out_path)
    return data


def summary_rows(index: list[dict]) -> list[dict]:
    by: dict[str, list[dict]] = {}
    for r in index:
        by.setdefault(r["label"], []).append(r)
    rows = []
    for label, rs in sorted(by.items()):
        seg = np.array([int(r["segment_frames"]) for r in rs])
        found = np.array([float(r["found_rate"]) for r in rs])
        rows.append({"label": label, "clips": len(rs),
                     "videos": len({r["video"] for r in rs}), "people": len({r["user_id"] for r in rs}),
                     "frames": sum(int(r["frames"]) for r in rs), "segment_frames": int(seg.sum()),
                     "median_segment_frames": float(np.median(seg)),
                     "hand_found": round(float((found * seg).sum() / max(seg.sum(), 1)), 4),
                     "clips_found_90pct": round(float((found >= 0.9).mean()), 4)})
    return rows


def plot_examples(examples: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(examples), 1, figsize=(9, 3.2 * len(examples)), squeeze=False)
    for ax, d in zip(axes[:, 0], examples):
        t = (d["t_ms"] - d["t_ms"][0]) / 1000
        seg = d["in_segment"]
        ax.axvspan(t[seg][0], t[seg][-1], color="0.92", label="annotated segment")
        ax.plot(t, d["lm"][:, 0, 0], ".", color="0.35", ms=4, label="raw")
        ax.plot(t, d["lm_ma"][:, 0, 0], color="#1f77b4", lw=1.8, label="moving average")
        ax.plot(t, d["lm_lp"][:, 0, 0], color="#d62728", lw=1.8, ls="--", label="low-pass")
        ax.set_title(f"{d['label'].item()}: {d['clip_id'].item()}", fontsize=10)
        ax.set_ylabel("wrist x (px)")
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("time (s)")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(examples[0]["filters"].item().split("; lm_oe")[0], fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Filter the task 13 landmark sequences.")
    ap.add_argument("--seq", type=Path, default=SEQ, help="folder with clips.csv and raw/")
    ap.add_argument("--ma-window", type=int, default=5, help="moving-average window in frames")
    lp = ap.add_mutually_exclusive_group()
    lp.add_argument("--lp-alpha", type=float, help="low-pass alpha (default: matched to the window)")
    lp.add_argument("--lp-cutoff", type=float, help="low-pass cutoff in Hz instead of alpha")
    ap.add_argument("--oe-min-cutoff", type=float, default=ONE_EURO_PX["min_cutoff"],
                    help="1-euro cutoff in Hz when the hand is still")
    ap.add_argument("--oe-beta", type=float, default=ONE_EURO_PX["beta"],
                    help="1-euro speed coefficient (per pixel)")
    ap.add_argument("--oe-d-cutoff", type=float, default=ONE_EURO_PX["d_cutoff"],
                    help="1-euro cutoff in Hz for the speed estimate")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args(argv)

    index_path = args.seq / "clips.csv"
    if not index_path.exists():
        sys.exit(f"{index_path} not found. Run python scripts/extract_sequences.py first.")
    with open(index_path, newline="", encoding="utf-8") as f:
        index = list(csv.DictReader(f))
    try:
        ma = MovingAverage(args.ma_window)
        lp_alpha = matched_alpha(args.ma_window) if args.lp_alpha is None else args.lp_alpha
        LowPass(lp_alpha)
        if args.lp_cutoff is not None:
            alpha_from_cutoff(args.lp_cutoff, 30.0)
        oe = OneEuro(args.oe_min_cutoff, args.oe_beta, args.oe_d_cutoff)
    except ValueError as e:
        ap.error(str(e))

    examples: dict[str, dict] = {}
    for i, r in enumerate(index, 1):
        out = args.seq / "filtered" / f"{r['clip_id']}.npz"
        d = filter_clip(args.seq / "raw" / f"{r['clip_id']}.npz", out, ma, lp_alpha, args.lp_cutoff, oe)
        if r["label"].startswith("throw") and r["label"] not in examples and float(r["found_rate"]) == 1:
            examples[r["label"]] = d
        if i % 100 == 0 or i == len(index):
            print(f"  {i}/{len(index)} clips filtered", flush=True)

    args.results.mkdir(parents=True, exist_ok=True)
    rows = summary_rows(index)
    with open(args.results / "task13_sequences_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(f"{r['label']:<12} {r['clips']:>5} clips  {r['segment_frames']:>7} frames  "
              f"hand found {r['hand_found']:.1%}")
    if examples:
        plot_examples([examples[k] for k in sorted(examples)], args.results / "task13_wrist_example.png")
    print(f"\nWrote {len(index)} filtered clips to {args.seq / 'filtered'}, "
          f"{args.results / 'task13_sequences_summary.csv'} and {args.results / 'task13_wrist_example.png'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
