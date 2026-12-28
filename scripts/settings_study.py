from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from scripts.live_eval import DEFAULT_LOGS, load_sessions
from src.decision import RuleSettings
from src.filters import ONE_EURO_PX, MovingAverage, OneEuro
from src.gesture_model import DEFAULT_MODEL_PATH, GestureClassifier
from src.live_eval import NORMAL, minutes
from src.replay import (bootstrap_rate, classify_clips, false_commands, filter_landmarks, find_attempts,
                        fires, load_clips, poisson_interval, rate_per_person, rows_to_predictions,
                        score_attempts, segment_stream)

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
MIN_FRAMES = (1, 2, 3, 4, 6, 8, 10, 12)
WINDOWS = (1, 3, 5, 7, 9, 15)
GRID_THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)
GRID_FRAMES = (1, 2, 3, 4, 6, 8, 10, 12)
GRID_WINDOWS = (1, 3, 6, 9, 12)
LANDMARK_FILTERS = {
    "none": None,
    "moving average 3": lambda: MovingAverage(3),
    "moving average 5": lambda: MovingAverage(5),
    "moving average 9": lambda: MovingAverage(9),
    "moving average 15": lambda: MovingAverage(15),
    "1 euro (task 14)": lambda: OneEuro(**ONE_EURO_PX),
}
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#9ca3af"
INK, MUTED, GRID = "#111827", "#4b5563", "#e5e7eb"


def prepare_sessions(folder: Path, attempts: int) -> list[dict]:
    out = []
    for _, info, rows in load_sessions(folder):
        s = {"person": info.person, "kind": info.kind, "rows": rows, "preds": rows_to_predictions(rows),
             "minutes": minutes(rows)}
        if info.kind != NORMAL:
            s["attempts"] = find_attempts(rows, info.kind, attempts)
        out.append(s)
    return out


def live_numbers(sessions: list[dict], settings: RuleSettings, window: int = 1) -> dict:
    false = tried = hits = wrong = double = 0
    length, delays = 0.0, []
    for s in sessions:
        fired = fires(s["preds"], settings, window)
        if s["kind"] == NORMAL:
            false += len(fired)
            length += s["minutes"]
            continue
        r = score_attempts([(s["rows"][i].time_ms, c) for i, c in fired], s["attempts"],
                           settings.commands[s["kind"]])
        tried, hits = tried + r["attempts"], hits + r["hits"]
        wrong, double = wrong + r["wrong"], double + r["double"]
        delays += r["delays"]
    low, high = poisson_interval(false, length)
    return {"live_false": false, "live_per_min": round(false / length, 3), "live_low": round(low, 3),
            "live_high": round(high, 3), "attempts": tried, "hits": hits,
            "recall": round(hits / tried, 4), "wrong": wrong, "double": double,
            "delay_median_ms": round(float(np.median(delays)), 1) if delays else "",
            "delay_p90_ms": round(float(np.percentile(delays, 90)), 1) if delays else ""}


def ipn_numbers(clips, streams, settings: RuleSettings, window: int = 1) -> dict:
    if not clips:
        return {}
    n, length = rate_per_person(clips, false_commands(streams, settings, window))
    low, high = bootstrap_rate(n, length)
    return {"ipn_false": int(n.sum()), "ipn_per_min": round(float(n.sum() / length.sum()), 3),
            "ipn_low": round(low, 3), "ipn_high": round(high, 3)}


STATE: dict = {}


def start_worker(sessions, clips, streams) -> None:
    STATE.update(sessions=sessions, clips=clips, streams=streams)


def numbers(job: tuple[float, int, int]) -> dict:
    threshold, min_frames, window = job
    s = RuleSettings(threshold=threshold, min_frames=min_frames)
    return {**live_numbers(STATE["sessions"], s, window),
            **ipn_numbers(STATE["clips"], STATE["streams"], s, window)}


def one_at_a_time() -> list[tuple[dict, tuple]]:
    base = RuleSettings()
    t, f = base.threshold, base.min_frames
    plan = [("threshold", v, (v, f, 1), v == t) for v in THRESHOLDS]
    plan += [("min_frames", v, (t, v, 1), v == f) for v in MIN_FRAMES]
    plan += [("smoothing_window", v, (t, f, v), v == 1) for v in WINDOWS]
    return [({"setting": name, "value": v, "chosen": now}, job) for name, v, job, now in plan]


def combinations() -> list[tuple[dict, tuple]]:
    return [({"threshold": t, "min_frames": f, "smoothing_window": w}, (t, f, w))
            for t, f, w in itertools.product(GRID_THRESHOLDS, GRID_FRAMES, GRID_WINDOWS)]


def smoothed_counts(job) -> list[int]:
    name, clips, model = job
    make = LANDMARK_FILTERS[name]
    used = clips if make is None else [filter_landmarks(c, make()) for c in clips]
    preds = classify_clips(used, GestureClassifier.load(model).pipeline)
    return false_commands([segment_stream(c, p) for c, p in zip(clips, preds)], RuleSettings())


def landmark_smoothing(clips, counts: dict[str, list[int]]) -> list[dict]:
    rows = []
    reference, _ = rate_per_person(clips, counts["none"])
    for name, found in counts.items():
        n, length = rate_per_person(clips, found)
        low, high = bootstrap_rate(n, length)
        d_low, d_high = bootstrap_rate(n, length, other=reference)
        rows.append({"landmark_filter": name, "ipn_false": int(n.sum()),
                     "ipn_per_min": round(float(n.sum() / length.sum()), 3), "ipn_low": round(low, 3),
                     "ipn_high": round(high, 3),
                     "change_per_min": round(float((n - reference).sum() / length.sum()), 3),
                     "change_low": round(d_low, 3), "change_high": round(d_high, 3)})
    return rows


def frontier(rows: list[dict], rate: str, max_missed: int = 3) -> list[dict]:
    ok = [r for r in rows if r["attempts"] - r["hits"] <= max_missed and r["wrong"] == 0]
    best, kept = float("inf"), []
    for r in sorted(ok, key=lambda r: (r["delay_median_ms"], r[rate])):
        if r[rate] < best:
            best = r[rate]
            kept.append(r)
    return kept


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9, colors=MUTED)


def plot_sweeps(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"threshold": "confidence threshold", "min_frames": "frames in a row",
             "smoothing_window": "smoothing window of the predictions (frames)"}
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), sharey="row")
    for col, (name, label) in enumerate(names.items()):
        part = [r for r in rows if r["setting"] == name]
        x = np.arange(len(part))
        at = next(i for i, r in enumerate(part) if r["chosen"])
        series = [("live", "our normal use (30.5 min, 3 people)", BLUE, -0.06)]
        if "ipn_per_min" in part[0]:
            series.append(("ipn", "IPN non-gesture video (114 min, 50 people)", ORANGE, 0.06))
        for key, text, color, shift in series:
            y = np.array([r[f"{key}_per_min"] for r in part])
            err = np.array([[r[f"{key}_per_min"] - r[f"{key}_low"], r[f"{key}_high"] - r[f"{key}_per_min"]]
                            for r in part]).T
            axes[0, col].errorbar(x + shift, y, yerr=err, color=color, lw=2, marker="o", ms=5, elinewidth=1,
                                  label=text)
        axes[1, col].plot(x, [r["delay_median_ms"] for r in part], color=BLUE, lw=2, marker="o", ms=5,
                          label="median")
        axes[1, col].plot(x, [r["delay_p90_ms"] for r in part], color=GREY, lw=2, marker="o", ms=5,
                          label="90th percentile")
        for i, r in enumerate(part):
            if r["hits"] < r["attempts"]:
                axes[1, col].annotate(f"{r['attempts'] - r['hits']}", (x[i], r["delay_p90_ms"]),
                                      textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8,
                                      color=MUTED)
        for ax in axes[:, col]:
            ax.axvspan(at - 0.35, at + 0.35, color=GRID, alpha=0.7, lw=0, zorder=0)
            ax.set_xticks(x, [r["value"] for r in part])
            _style(ax)
        axes[1, col].set_xlabel(label, fontsize=10, color=MUTED)
    axes[0, 0].set_ylabel("false commands per minute", fontsize=10, color=MUTED)
    axes[1, 0].set_ylabel("delay (ms)", fontsize=10, color=MUTED)
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 0].set_ylim(bottom=0)
    axes[0, 2].legend(fontsize=8.5, frameon=False, loc="upper right")
    axes[1, 0].legend(fontsize=8.5, frameon=False, loc="lower right")
    fig.suptitle("One setting changed at a time (shaded: the demo's setting)", fontsize=12, color=INK, x=0.01,
                 ha="left")
    fig.text(0.01, 0.012, "Bars: 95 % interval. Numbers above the grey line: missed attempts, of 150.", fontsize=9,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_frontier(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    panels = [("ipn_per_min", "IPN non-gesture video"), ("live_per_min", "our normal use")]
    for ax, (rate, title) in zip(axes, panels):
        if rate not in rows[0]:
            ax.axis("off")
            continue
        groups = [("frames in a row only", GREY, [r for r in rows if r["smoothing_window"] == 1]),
                  ("smoothing only (1 frame above the threshold)", ORANGE,
                   [r for r in rows if r["min_frames"] == 1]),
                  ("any combination", BLUE, rows)]
        for name, color, part in groups:
            line = frontier(part, rate)
            ax.plot([r["delay_median_ms"] for r in line], [r[rate] for r in line], color=color, lw=2,
                    marker="o", ms=4, label=name, drawstyle="steps-post")
        now = next(r for r in rows if (r["threshold"], r["min_frames"], r["smoothing_window"]) == (0.75, 6, 1))
        ax.plot(now["delay_median_ms"], now[rate], marker="D", ms=9, color=INK, ls="none", label="the demo's setting")
        ax.set_xlabel("median delay (ms)", fontsize=10, color=MUTED)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_ylim(bottom=0)
        _style(ax)
    axes[0].set_ylabel("false commands per minute", fontsize=10, color=MUTED)
    axes[0].legend(fontsize=8.5, frameon=False)
    fig.suptitle("Best settings of each kind (no wrong command, at most 3 of 150 attempts missed)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task 24: effect of the threshold and of the smoothing window.")
    parser.add_argument("--logs", type=Path, default=DEFAULT_LOGS)
    parser.add_argument("--attempts", type=int, default=10)
    parser.add_argument("--sequences", type=Path, default=ROOT / "data" / "sequences")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--limit", type=int, default=0, help="only the first N IPN clips (testing)")
    parser.add_argument("--no-ipn", action="store_true", help="only the live logs (no data/ needed)")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args(argv)

    sessions = prepare_sessions(args.logs, args.attempts)
    clips, streams, smooth_jobs = [], [], {}
    if not args.no_ipn:
        if not (args.sequences / "clips.csv").exists():
            sys.exit(f"{args.sequences / 'clips.csv'} not found. Run extract_sequences.py or use --no-ipn.")
        clips = load_clips(args.sequences, limit=args.limit)
        print(f"IPN: {len(clips)} clips, {sum(c.seconds for c in clips) / 60:.1f} min, "
              f"{len({c.person for c in clips})} people", flush=True)
        with ProcessPoolExecutor(args.workers) as pool:
            smooth_jobs = {name: pool.submit(smoothed_counts, (name, clips, args.model))
                           for name in LANDMARK_FILTERS}
            preds = classify_clips(clips, GestureClassifier.load(args.model).pipeline)
            streams = [segment_stream(c, p) for c, p in zip(clips, preds)]
            smooth = landmark_smoothing(clips, {k: j.result() for k, j in smooth_jobs.items()})
        write_csv(args.out / "task24_landmark_smoothing.csv", smooth)
        for r in smooth:
            print("  " + "  ".join(f"{k} {v}" for k, v in r.items()))
    bare = [dataclasses.replace(c, landmarks=np.empty(0)) for c in clips]
    plan, grid_plan = one_at_a_time(), combinations()
    with ProcessPoolExecutor(args.workers, initializer=start_worker, initargs=(sessions, bare, streams)) as pool:
        found = list(pool.map(numbers, [job for _, job in plan + grid_plan], chunksize=4))
    rows = [{**head, **r} for (head, _), r in zip(plan + grid_plan, found)]
    sweeps, grid = rows[:len(plan)], rows[len(plan):]
    write_csv(args.out / "task24_settings.csv", sweeps)
    write_csv(args.out / "task24_combinations.csv", grid)
    for r in sweeps:
        print("  " + "  ".join(f"{k} {v}" for k, v in r.items() if k != "attempts"))
    plot_sweeps(sweeps, args.out / "task24_settings.png")
    plot_frontier(grid, args.out / "task24_frontier.png")
    print(f"Written to {args.out}: task24_*.csv, task24_*.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
