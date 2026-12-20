"""Task 22: false commands per minute and gesture-to-command delay from live demo logs.

Record the sessions with the demo (protocol: docs/task22-live-evaluation.md):

    python scripts/gesture_control.py --dry-run --log results/task22_logs/linh_normal_typing.csv
    python scripts/gesture_control.py --dry-run --log results/task22_logs/linh_palm.csv

then analyse every log in the folder:

    python scripts/live_eval.py                       # 10 attempts per gesture log
    python scripts/live_eval.py --attempts 8          # if you did 8 per gesture

Writes results/task22_sessions.csv (one row per log), task22_delays.csv (one row per
command that started a hold in a gesture log), task22_replay.csv (the same logs replayed
with other thresholds and frame counts) and prints the summary for the report.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decision import RuleSettings
from src.live_eval import (NORMAL, FrameRow, SessionInfo, frames_per_second, gesture_summary,
                           hand_share, logged_mismatches, normal_summary, parse_name,
                           pooled_delays, read_log)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOGS = ROOT / "results" / "task22_logs"
REPLAY_THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.9)
REPLAY_MIN_FRAMES = (3, 4, 6, 8, 10, 12)

Session = tuple[Path, SessionInfo, list[FrameRow]]


def load_sessions(folder: Path) -> list[Session]:
    """Every readable log in `folder` with its session info; bad names and empty logs are skipped."""
    sessions = []
    for path in sorted(folder.glob("*.csv")):
        try:
            info = parse_name(path)
        except ValueError as e:
            print(f"skipped: {e}")
            continue
        rows = read_log(path)
        if len(rows) < 2:
            print(f"skipped: {path.name} has fewer than 2 frames")
            continue
        sessions.append((path, info, rows))
    return sessions


def _round(value, digits: int = 3):
    if isinstance(value, float):
        return "" if math.isnan(value) else round(value, digits)
    return value


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns: list[str] = []
    for row in rows:
        columns += [key for key in row if key not in columns]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: _round(value) for key, value in row.items()} for row in rows)


def analyse(sessions: list[Session], attempts: int,
            settings: RuleSettings) -> tuple[list[dict], list[dict]]:
    """One summary row per session, and one row per right-command event of the gesture logs."""
    session_rows, delay_rows = [], []
    for path, info, rows in sessions:
        base = {"file": path.name, "person": info.person, "kind": info.kind,
                "detail": info.detail, "frames": len(rows), "fps": frames_per_second(rows),
                "hand_share": hand_share(rows),
                "has_capture_time": all(row.capture_ms is not None for row in rows),
                "logged_mismatches": logged_mismatches(rows, settings)}
        if info.kind == NORMAL:
            session_rows.append({**base, **normal_summary(rows, settings)})
            continue
        summary, right = gesture_summary(rows, info.kind, attempts, settings)
        session_rows.append({**base, **summary})
        delay_rows += [{"file": path.name, "person": info.person, "gesture": info.kind,
                        "onset_frame": rows[e.onset].frame, "command_frame": rows[e.index].frame,
                        "delay_frames": e.delay_frames, "delay_ms": e.delay_ms}
                       for e in right]
    return session_rows, delay_rows


def pooled(sessions: list[Session], attempts: int, settings: RuleSettings) -> dict:
    """False events per minute over all normal logs; recall, wrong and delay over all gesture logs."""
    normal = [normal_summary(rows, settings) for _, info, rows in sessions if info.kind == NORMAL]
    total_minutes = sum(s["minutes"] for s in normal)
    hits = tried = wrong = 0
    delays = []
    for _, info, rows in sessions:
        if info.kind == NORMAL:
            continue
        summary, right = gesture_summary(rows, info.kind, attempts, settings)
        hits, tried, wrong = hits + summary["hits"], tried + attempts, wrong + summary["wrong"]
        delays += [e.delay_ms for e in right]
    delay = pooled_delays(delays)
    return {"normal_minutes": total_minutes,
            "false_events_per_min": (sum(s["events"] for s in normal) / total_minutes
                                     if total_minutes else float("nan")),
            "false_presses_per_min": (sum(s["key_presses"] for s in normal) / total_minutes
                                      if total_minutes else float("nan")),
            "attempts": tried, "recall": hits / tried if tried else float("nan"),
            "wrong_per_attempt": wrong / tried if tried else float("nan"),
            "delay_n": delay["n"], "delay_median_ms": delay["median_ms"],
            "delay_p90_ms": delay["p90_ms"]}


def replay_grid(sessions: list[Session], attempts: int, settings: RuleSettings) -> list[dict]:
    """The pooled numbers for other thresholds and frame counts, on the same logs."""
    grid = []
    for threshold in REPLAY_THRESHOLDS:
        for min_frames in REPLAY_MIN_FRAMES:
            other = dataclasses.replace(settings, min_frames=min_frames, threshold=threshold)
            grid.append({"threshold": threshold, "min_frames": min_frames,
                         "chosen": (threshold, min_frames) == (settings.threshold,
                                                               settings.min_frames),
                         **pooled(sessions, attempts, other)})
    return grid


def print_summary(session_rows: list[dict], total: dict) -> None:
    normal = [r for r in session_rows if r["kind"] == NORMAL]
    gesture = [r for r in session_rows if r["kind"] != NORMAL]
    if normal:
        print("\nNormal use (every command is false)")
        print(f"  {'file':<34}{'min':>6}{'fps':>6}{'hand':>6}{'events':>8}{'/min':>7}")
        for r in normal:
            print(f"  {r['file']:<34}{r['minutes']:6.1f}{r['fps']:6.1f}{r['hand_share']:6.0%}"
                  f"{r['events']:8d}{r['events_per_min']:7.2f}")
        print(f"  total {total['normal_minutes']:.1f} min: {total['false_events_per_min']:.2f} "
              f"false commands per minute ({total['false_presses_per_min']:.2f} key presses "
              f"per minute, volume repeats included)")
    if gesture:
        print("\nGestures")
        print(f"  {'file':<34}{'hits':>8}{'wrong':>7}{'extra':>7}{'median ms':>11}{'p90 ms':>8}")
        for r in gesture:
            print(f"  {r['file']:<34}{r['hits']:>4d}/{r['attempts']:<3d}{r['wrong']:7d}"
                  f"{r['extra']:7d}{_fmt(r['delay_median_ms']):>11}{_fmt(r['delay_p90_ms']):>8}")
        print(f"  total: {total['recall']:.0%} of {total['attempts']} attempts fired the right "
              f"command, {total['wrong_per_attempt']:.2f} wrong commands per attempt")
        print(f"  delay over {total['delay_n']} commands: median {_fmt(total['delay_median_ms'])} "
              f"ms, 90th percentile {_fmt(total['delay_p90_ms'])} ms")
    if any(r["logged_mismatches"] for r in session_rows):
        print("\nNote: some logs do not match a replay with these settings (logged_mismatches > 0):"
              " were they recorded with another --threshold / --min-frames?")
    if any(not r["has_capture_time"] for r in session_rows):
        print("Note: some logs have no capture_ms (older demo version): their delays leave out "
              "the processing time of the first frame.")


def _fmt(value: float) -> str:
    return "-" if math.isnan(value) else f"{value:.0f}"


def main(argv: list[str] | None = None) -> int:
    defaults = RuleSettings()
    parser = argparse.ArgumentParser(description="Analyse live demo logs (task 22).")
    parser.add_argument("--logs", type=Path, default=DEFAULT_LOGS, help="folder with the logs")
    parser.add_argument("--attempts", type=int, default=10, help="attempts per gesture log")
    parser.add_argument("--threshold", type=float, default=defaults.threshold,
                        help="decision rule threshold the logs were recorded with")
    parser.add_argument("--min-frames", type=int, default=defaults.min_frames,
                        help="decision rule frame count the logs were recorded with")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--no-replay", action="store_true", help="skip the settings grid")
    args = parser.parse_args(argv)

    settings = RuleSettings(min_frames=args.min_frames, threshold=args.threshold)
    sessions = load_sessions(args.logs) if args.logs.is_dir() else []
    if not sessions:
        print(f"No logs in {args.logs}. Record them first: docs/task22-live-evaluation.md")
        return 1
    session_rows, delay_rows = analyse(sessions, args.attempts, settings)
    total = pooled(sessions, args.attempts, settings)
    write_csv(args.out / "task22_sessions.csv", session_rows)
    write_csv(args.out / "task22_delays.csv", delay_rows)
    print_summary(session_rows, total)
    if not args.no_replay:
        write_csv(args.out / "task22_replay.csv", replay_grid(sessions, args.attempts, settings))
    print(f"\nWritten to {args.out}: task22_sessions.csv, task22_delays.csv"
          + ("" if args.no_replay else ", task22_replay.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
