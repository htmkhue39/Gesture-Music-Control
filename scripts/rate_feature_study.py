from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from scripts.error_analysis import own_landmarks, read_csv
from scripts.live_eval import DEFAULT_LOGS
from scripts.settings_study import BLUE, GREY, INK, MUTED, ORANGE, _style, prepare_sessions, write_csv
from src.classify import load_dataset
from src.decision import RuleSettings
from src.gesture_model import DEFAULT_MODEL_PATH, GestureClassifier, train_model
from src.live_eval import NORMAL
from src.replay import (bootstrap_rate, classify_clips, false_commands, feature_matrix, fires, frames_for,
                        load_clips, poisson_interval, rate_per_person, score_attempts, segment_stream)

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("ux", "nx", "nx_angle", "geom")
STEPS = (1, 2, 3, 4, 6)
FAST_PEOPLE = ("linh", "nhi")
CAMERA_FPS = 30
WAIT_MS, REARM_MS = 200, 100


def rule_for(policy: str, fps: float) -> RuleSettings:
    if policy == "6 frames":
        return RuleSettings()
    if policy == "200 ms":
        return RuleSettings(min_frames=frames_for(WAIT_MS, fps), rearm_frames=frames_for(REARM_MS, fps))
    raise ValueError(f"unknown policy {policy!r}")


def live_at(sessions: list[dict], settings: RuleSettings, step: int) -> dict:
    false = wrong = hits = tried = double = 0
    length, delays = 0.0, []
    for phase in range(step):
        for s in sessions:
            rows = s["rows"][phase::step]
            fired = fires(s["preds"][phase::step], settings)
            if s["kind"] == NORMAL:
                false += len(fired)
                length += s["minutes"]
                continue
            r = score_attempts([(rows[i].time_ms, c) for i, c in fired], s["attempts"],
                               settings.commands[s["kind"]])
            tried, hits = tried + r["attempts"], hits + r["hits"]
            wrong, double = wrong + r["wrong"], double + r["double"]
            delays += r["delays"]
    low, high = poisson_interval(round(false / step), length / step)
    return {"live_per_min": round(false / length, 3), "live_low": round(low, 3), "live_high": round(high, 3),
            "recall": round(hits / tried, 4), "wrong_per_attempt": round(wrong / tried, 4),
            "double_per_attempt": round(double / tried, 4),
            "delay_median_ms": round(float(np.median(delays)), 1),
            "delay_p90_ms": round(float(np.percentile(delays, 90)), 1)}


def frame_rate_table(sessions, clips, streams) -> list[dict]:
    fast = [s for s in sessions if s["person"] in FAST_PEOPLE]
    slow = [s for s in sessions if s["person"] not in FAST_PEOPLE]
    rows = []
    for policy in ("6 frames", "200 ms"):
        for step in STEPS:
            fps = CAMERA_FPS / step
            rule = rule_for(policy, fps)
            row = {"rule": policy, "fps": fps, "source": "30 fps logs, every k-th frame", "step": step,
                   "min_frames": rule.min_frames, "rearm_frames": rule.rearm_frames,
                   **live_at(fast, rule, step)}
            if clips:
                found = np.mean([false_commands(streams, rule, step=step, phase=p) for p in range(step)], axis=0)
                n, length = rate_per_person(clips, found)
                low, high = bootstrap_rate(n, length)
                row.update(ipn_per_min=round(float(n.sum() / length.sum()), 3), ipn_low=round(low, 3),
                           ipn_high=round(high, 3))
            rows.append(row)
        if slow:
            rule = rule_for(policy, 15)
            rows.append({"rule": policy, "fps": 15.0, "source": "real 15 fps camera", "step": 1,
                         "min_frames": rule.min_frames, "rearm_frames": rule.rearm_frames,
                         **live_at(slow, rule, 1)})
    return rows


def fold_probabilities(job) -> tuple[str, np.ndarray, np.ndarray]:
    name, X, y, train, test = job
    model = train_model(X[train], y[train])
    return name, test, model.predict_proba(X[test])


def feature_clips(job) -> tuple[str, list[int], dict]:
    name, X, y, clips = job
    model = train_model(X, y)
    streams = [segment_stream(c, p) for c, p in zip(clips, classify_clips(clips, model, name))]
    counts = false_commands(streams, RuleSettings())
    commands: dict[str, int] = {}
    for s in streams:
        for _, c in fires(s, RuleSettings()):
            commands[c] = commands.get(c, 0) + 1
    return name, counts, commands


def milliseconds_per_hand(X, y, clips, name: str, repeats: int = 400) -> tuple[float, float]:
    model = train_model(X, y)
    hands = [(c.landmarks[i], c.handedness[i]) for c in clips for i in np.flatnonzero(c.detected)[:3]][:repeats]
    features, total = [], []
    for lm, side in hands:
        t0 = time.perf_counter()
        x = feature_matrix(lm[None], [side], name)
        t1 = time.perf_counter()
        model.predict_proba(x)
        features.append((t1 - t0) * 1000)
        total.append((time.perf_counter() - t0) * 1000)
    return float(np.median(features)), float(np.median(total))


def own_mask(data: dict, raw_csv: Path, manifest_csv: Path) -> np.ndarray | None:
    if not (raw_csv.exists() and manifest_csv.exists()):
        return None
    manifest = {(r["image_id"], r["hand_idx"]): r for r in read_csv(manifest_csv)}
    wanted = set(zip(data["image_id"], data["hand_idx"]))
    own = own_landmarks([r for r in read_csv(raw_csv) if (r["image_id"], r["hand_idx"]) in wanted], manifest)
    return np.array([own[k] for k in zip(data["image_id"], data["hand_idx"])])


def offline_numbers(proba: np.ndarray, classes: np.ndarray, y: np.ndarray, own: np.ndarray,
                    threshold: float) -> dict:
    pred, conf = classes[proba.argmax(axis=1)], proba.max(axis=1)
    gesture = y != "no_gesture"
    counted = conf >= threshold
    return {"accuracy": round(float((pred == y).mean()), 4),
            "accuracy_own": round(float((pred == y)[own].mean()), 4),
            "gestures_counted": round(float(((pred == y) & counted)[gesture & own].mean()), 4),
            "other_hands_counted": round(float(((pred != "no_gesture") & counted)[~gesture & own].mean()), 4)}


def feature_table(data: dict, own: np.ndarray, clips, workers: int) -> list[dict]:
    from sklearn.model_selection import StratifiedGroupKFold

    y, groups = data["y"], data["groups"]
    classes = np.unique(y)
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(y, y, groups))
    proba = {f: np.zeros((len(y), len(classes))) for f in FEATURES}
    with ProcessPoolExecutor(workers) as pool:
        video = [pool.submit(feature_clips, (f, data["X"][f], y, clips)) for f in FEATURES]
        jobs = [(f, data["X"][f], y, tr, te) for f in FEATURES for tr, te in folds]
        for name, test, p in pool.map(fold_probabilities, jobs):
            proba[name][test] = p
        found = {name: (counts, commands) for name, counts, commands in (v.result() for v in video)}
    reference, length = rate_per_person(clips, found["ux"][0])
    rows = []
    for f in FEATURES:
        n, _ = rate_per_person(clips, found[f][0])
        low, high = bootstrap_rate(n, length)
        d_low, d_high = bootstrap_rate(n, length, other=reference)
        ms_features, ms_total = milliseconds_per_hand(data["X"][f], y, clips, f)
        rows.append({"features": f, "n_features": data["X"][f].shape[1],
                     **offline_numbers(proba[f], classes, y, own, RuleSettings().threshold),
                     "ipn_false": int(n.sum()), "ipn_per_min": round(float(n.sum() / length.sum()), 3),
                     "ipn_low": round(low, 3), "ipn_high": round(high, 3),
                     "change_per_min": round(float((n - reference).sum() / length.sum()), 3),
                     "change_low": round(d_low, 3), "change_high": round(d_high, 3),
                     **{f"ipn_{c}": found[f][1].get(c, 0) for c in RuleSettings().commands.values()},
                     "ms_features": round(ms_features, 3), "ms_total": round(ms_total, 3)})
    return rows


def plot_frame_rate(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    panels = [("delay_median_ms", "median delay (ms)"), ("live_per_min", "false commands per minute, our normal use"),
              ("ipn_per_min", "false commands per minute, IPN video")]
    x = np.arange(len(STEPS))
    for ax, (key, title) in zip(axes, panels):
        for policy, color, label in (("6 frames", BLUE, "always 6 frames (the demo)"),
                                     ("200 ms", ORANGE, "always about 200 ms")):
            part = [r for r in rows if r["rule"] == policy and r["step"] in STEPS
                    and r["source"].startswith("30")]
            if key not in part[0]:
                continue
            ax.plot(x, [r[key] for r in part], color=color, lw=2, marker="o", ms=5, label=label)
            real = [r for r in rows if r["rule"] == policy and r["source"].startswith("real")]
            if real and key == "delay_median_ms":
                ax.plot([1], [real[0][key]], marker="D", ms=8, mfc="none", mec=color, mew=1.8, ls="none",
                        label="Khue's real 15 fps camera" if policy == "6 frames" else None)
        ax.set_xticks(x, [f"{CAMERA_FPS / s:g}" for s in STEPS])
        ax.set_xlabel("frames per second", fontsize=10, color=MUTED)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_ylim(bottom=0)
        _style(ax)
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.suptitle("Lower frame rates, from the 30 fps recordings", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task 25: effect of the frame rate and of the feature set.")
    parser.add_argument("--logs", type=Path, default=DEFAULT_LOGS)
    parser.add_argument("--attempts", type=int, default=10)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--limit", type=int, default=0, help="only the first N IPN clips (testing)")
    parser.add_argument("--only-live", action="store_true", help="only the frame rate on the live logs (no data/)")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args(argv)

    sessions = prepare_sessions(args.logs, args.attempts)
    clips, streams = [], []
    if not args.only_live:
        if not (args.data / "sequences" / "clips.csv").exists():
            sys.exit(f"{args.data / 'sequences'} not found. Run extract_sequences.py or use --only-live.")
        clips = load_clips(args.data / "sequences", limit=args.limit)
        preds = classify_clips(clips, GestureClassifier.load(args.model).pipeline)
        streams = [segment_stream(c, p) for c, p in zip(clips, preds)]
    rates = frame_rate_table(sessions, clips, streams)
    keys = list(dict.fromkeys(k for r in rates for k in r))
    write_csv(args.out / "task25_frame_rate.csv", [{k: r.get(k, "") for k in keys} for r in rates])
    for r in rates:
        print("  " + "  ".join(f"{k} {v}" for k, v in r.items()), flush=True)
    plot_frame_rate(rates, args.out / "task25_frame_rate.png")
    if clips:
        data = load_dataset(args.data / "landmarks_norm.csv", args.data / "features_dist.csv",
                            sources=["class", "idle_hand"])
        own = own_mask(data, args.data / "landmarks_raw.csv", args.data / "hagrid" / "manifest.csv")
        if own is None:
            sys.exit("data/landmarks_raw.csv and data/hagrid/manifest.csv are needed for the feature table.")
        print(f"HaGRID: {len(own)} hands, {int(own.sum())} with their own landmarks", flush=True)
        table = feature_table(data, own, clips, args.workers)
        write_csv(args.out / "task25_features.csv", table)
        for r in table:
            print("  " + "  ".join(f"{k} {v}" for k, v in r.items()))
    print(f"Written to {args.out}: task25_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
