"""Task 14: jitter against delay for the moving average, the low-pass and the 1-euro filter.

Reads data/sequences/clips.csv and data/sequences/raw/<clip_id>.npz (task 13), runs every filter
setting below over every clip (x and y of the 21 landmarks, in pixels), and measures with
src/filter_metrics.py, for the wrist and for all 21 landmarks together:
  jitter       px per frame, hand still
  slow jitter  px per frame, hand moving slowly (to compare filters with each other)
  delay        ms, hand moving fast

Writes to results/:
  task14_jitter_delay.csv  one row per filter setting; `chosen` marks src.filters.ONE_EURO_PX
  task14_same_jitter.csv   the delay and slow jitter of each curve at the jitter of MovingAverage(5)
  task14_jitter_delay.png  jitter against delay, one curve per filter, the chosen setting marked
  task14_example.png       the wrist of one throw: the task 13 filters and the chosen 1-euro filter
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.filter_metrics import JitterDelay, MeterSettings, prepare
from src.filters import ONE_EURO_PX, filter_sequence, make_filter, matched_alpha

ROOT = Path(__file__).resolve().parents[1]
SEQ = ROOT / "data" / "sequences"

MA_WINDOWS = (1, 2, 3, 4, 5, 6, 7, 9, 11, 15)
LP_ALPHAS = (1.0, 0.7, 0.5, 0.4, 1 / 3, 0.25, 0.2, 0.15, 0.1)
OE_MIN_CUTOFFS = (0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0)   # Hz
OE_BETAS = (0.0, 0.003, 0.01, 0.03, 0.1, 0.3)               # per pixel
OE_D_CUTOFF = 1.0                                           # Hz
POINT_SETS = {"wrist": [0], "all": None}
FAMILY_NAMES = {"ma": "moving average", "lp": "low-pass", "oe": "one-euro"}

# chart colours (light background)
BLUE, GREY, LIGHT, INK = "#2563eb", "#6b7280", "#c7cbd1", "#111827"


@dataclass(frozen=True)
class Setting:
    family: str               # "ma", "lp" or "oe"
    params: tuple             # ((name, value), ...)

    def make(self):
        return make_filter(self.family, **dict(self.params))

    def get(self, name: str, default=float("nan")):
        return dict(self.params).get(name, default)

    @property
    def curve(self) -> str:
        """The curve this setting belongs to in the plot: one per family, one per beta for 1-euro."""
        if self.family == "oe":
            return f"one-euro beta={self.get('beta'):g}"
        return FAMILY_NAMES[self.family]


def one_euro_setting(min_cutoff: float, beta: float, d_cutoff: float = OE_D_CUTOFF) -> Setting:
    return Setting("oe", (("min_cutoff", float(min_cutoff)), ("beta", float(beta)),
                          ("d_cutoff", float(d_cutoff))))


CHOSEN = one_euro_setting(**ONE_EURO_PX)


def settings_grid() -> list[Setting]:
    grid = [Setting("ma", (("window", n),)) for n in MA_WINDOWS]
    grid += [Setting("lp", (("alpha", a),)) for a in LP_ALPHAS]
    grid += [one_euro_setting(fc, b) for b in OE_BETAS for fc in OE_MIN_CUTOFFS]
    if CHOSEN not in grid:
        grid.append(CHOSEN)
    return grid


def load_xy(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(path) as z:
        return z["lm"][..., :2].astype(np.float64), z["t_ms"].astype(np.float64), float(z["fps"])


def measure_clips(job) -> tuple[dict, int, int]:
    """Worker: all settings over a list of clips. Returns the meters, clips used, frames used."""
    paths, settings, meter_settings = job
    meters = {(i, p): JitterDelay(meter_settings) for i in range(len(settings)) for p in POINT_SETS}
    used = frames = 0
    for path in paths:
        xy, t_ms, _ = load_xy(path)
        ref = prepare(xy, meter_settings)
        if not (ref.still.any() or ref.slow.any() or ref.moving.any()):
            continue                     # nothing to measure in this clip (hand mostly missing)
        used += 1
        frames += len(xy)
        for i, s in enumerate(settings):
            y = filter_sequence(xy, s.make(), t_ms)
            for p, sel in POINT_SETS.items():
                meters[(i, p)].add(y, ref, sel)
    return meters, used, frames


def measure(paths: list[Path], settings: list[Setting], meter_settings: MeterSettings,
            workers: int, chunk: int = 20) -> tuple[dict, int, int]:
    jobs = [(paths[i:i + chunk], settings, meter_settings) for i in range(0, len(paths), chunk)]
    total = {(i, p): JitterDelay(meter_settings) for i in range(len(settings)) for p in POINT_SETS}
    used = frames = done = 0

    def collect(result):
        nonlocal used, frames, done
        meters, u, f = result
        for key, m in meters.items():
            total[key].merge(m)
        used += u
        frames += f
        done += 1
        if done % 10 == 0 or done == len(jobs):
            print(f"  {min(done * chunk, len(paths))}/{len(paths)} clips measured", flush=True)

    if workers <= 1:
        for job in jobs:
            collect(measure_clips(job))
    else:
        with Pool(workers) as pool:
            for result in pool.imap_unordered(measure_clips, jobs):
                collect(result)
    return total, used, frames


def result_rows(settings: list[Setting], meters: dict, fps: float) -> list[dict]:
    rows = []
    for i, s in enumerate(settings):
        row = {"family": s.family, "curve": s.curve, "filter": repr(s.make()), "chosen": s == CHOSEN,
               "window": s.get("window", ""), "alpha": _num(s.get("alpha", "")),
               "min_cutoff_hz": s.get("min_cutoff", ""), "beta": s.get("beta", ""),
               "d_cutoff_hz": s.get("d_cutoff", "")}
        for p in POINT_SETS:
            m = meters[(i, p)]
            row[f"jitter_px_{p}"] = round(m.jitter, 4)
            row[f"slow_jitter_px_{p}"] = round(m.slow_jitter, 4)
            row[f"delay_ms_{p}"] = round(m.delay * 1000 / fps, 1)
            row[f"delay_frames_{p}"] = round(m.delay, 3)
            row[f"still_samples_{p}"] = m.still_samples
            row[f"slow_samples_{p}"] = m.slow_samples
            row[f"moving_samples_{p}"] = m.moving_samples
            row[f"delay_at_limit_{p}"] = m.delay_at_limit
        rows.append(row)
    return rows


def _num(v):
    return round(v, 4) if isinstance(v, float) else v


def _smoothing_order(r: dict) -> float:
    """Sort key from light to strong smoothing: bigger window, smaller alpha, lower cutoff."""
    if r["family"] == "ma":
        return float(r["window"])
    if r["family"] == "lp":
        return -float(r["alpha"])
    return -float(r["min_cutoff_hz"])


def curve_points(rows: list[dict], curve: str, p: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Jitter, delay (ms) and rows of one curve, from light to strong smoothing."""
    rs = sorted((r for r in rows if r["curve"] == curve), key=_smoothing_order)
    return (np.array([r[f"jitter_px_{p}"] for r in rs]),
            np.array([r[f"delay_ms_{p}"] for r in rs]), rs)


def value_at_jitter(rows: list[dict], curve: str, p: str, target: float, key: str) -> float:
    """`key`_{p} where a curve first comes down to the target jitter, going from light to strong
    smoothing, interpolated linearly between the two settings around it (NaN if never reached).

    Following the setting order, not sorting by jitter, matters at the strong end, where the
    jitter of a very slow filter can rise again (the filter is still catching up after moves).
    """
    j, _, rs = curve_points(rows, curve, p)
    v = np.array([r[f"{key}_{p}"] for r in rs], dtype=np.float64)
    for k in range(len(j) - 1):
        if j[k] >= target >= j[k + 1]:
            if j[k] == j[k + 1]:
                return float(v[k])
            w = (j[k] - target) / (j[k] - j[k + 1])
            return float(v[k] + w * (v[k + 1] - v[k]))
    return float("nan")


def delay_at_jitter(rows: list[dict], curve: str, p: str, target: float) -> float:
    """Delay (ms) of a curve at the target jitter (see value_at_jitter)."""
    return value_at_jitter(rows, curve, p, target, "delay_ms")


def same_jitter_rows(rows: list[dict], target_window: int) -> list[dict]:
    out = []
    curves = list(dict.fromkeys(r["curve"] for r in rows))
    for p in POINT_SETS:
        ref = next(r for r in rows if r["family"] == "ma" and r["window"] == target_window)
        target = ref[f"jitter_px_{p}"]
        for c in curves:
            _, _, rs = curve_points(rows, c, p)
            near = min(rs, key=lambda r: abs(r[f"jitter_px_{p}"] - target))
            out.append({"points": p, "curve": c, "target_jitter_px": target,
                        "delay_ms_at_target": round(delay_at_jitter(rows, c, p, target), 1),
                        "slow_jitter_px_at_target":
                            round(value_at_jitter(rows, c, p, target, "slow_jitter_px"), 3),
                        "nearest_setting": near["filter"],
                        "nearest_jitter_px": near[f"jitter_px_{p}"],
                        "nearest_delay_ms": near[f"delay_ms_{p}"]})
    return out


def best_one_euro(same: list[dict], p: str) -> dict | None:
    """The 1-euro curve (beta > 0) with the lowest delay at the target jitter."""
    cands = [r for r in same if r["points"] == p and r["curve"].startswith("one-euro")
             and r["curve"] != "one-euro beta=0" and math.isfinite(r["delay_ms_at_target"])]
    return min(cands, key=lambda r: r["delay_ms_at_target"]) if cands else None


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9ca3af")
    ax.grid(color="#e5e7eb", lw=0.6)
    ax.tick_params(labelsize=9, colors=INK)


def _row(rows: list[dict], setting: Setting) -> dict:
    return next(r for r in rows if r["filter"] == repr(setting.make()))


def plot_tradeoff(rows: list[dict], same: list[dict], target_window: int, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"wrist": "Wrist", "all": "All 21 landmarks"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=False)
    chosen = _row(rows, CHOSEN)
    for ax, p in zip(axes, POINT_SETS):
        _style(ax)
        cx, cy = chosen[f"delay_ms_{p}"], chosen[f"jitter_px_{p}"]
        target = next(r["target_jitter_px"] for r in same if r["points"] == p)
        ax.axhline(target, color="#9ca3af", lw=0.8, ls=":")
        ax.text(0.99, target, f"jitter of MA({target_window})", va="bottom", ha="right", fontsize=8,
                color=GREY, transform=ax.get_yaxis_transform())
        for curve in dict.fromkeys(r["curve"] for r in rows):
            if curve == "one-euro beta=0":
                continue                        # the same filter as the low-pass, drawn there
            j, d, rs = curve_points(rows, curve, p)
            beta_text = curve.replace("one-euro beta=", "β=")
            if curve == "moving average":
                ax.plot(d, j, "-o", color=GREY, ms=4, lw=1.4, zorder=3)
                for r in rs:
                    ax.annotate(f"{r['window']}", (r[f"delay_ms_{p}"], r[f"jitter_px_{p}"]),
                                textcoords="offset points", xytext=(4, 3), fontsize=7, color=GREY)
                # family label above the tail of the curve (window 9), the low-pass one below it
                k = next(i for i, r in enumerate(rs) if r["window"] == 9)
                ax.annotate("moving average (number = N)", (d[k], j[k]), textcoords="offset points",
                            xytext=(0, 16), fontsize=8, color=GREY)
            elif curve == "low-pass":
                ax.plot(d, j, "--s", color=GREY, ms=3.5, lw=1.2, zorder=3)
                k = next(i for i, r in enumerate(rs) if math.isclose(r["alpha"], 0.15))
                ax.annotate("low-pass (dashed)", (d[k], j[k]), textcoords="offset points",
                            xytext=(-10, -18), fontsize=8, color=GREY)
            elif curve == chosen["curve"]:
                ax.plot(d, j, "-", color=BLUE, lw=1.8, zorder=4)
                ax.annotate(f"1€, {beta_text}", (d[-1], j[-1]), textcoords="offset points",
                            xytext=(0, -11), fontsize=8, color=BLUE, ha="center")
            else:
                ax.plot(d, j, "-", color=LIGHT, lw=1.2, zorder=2)
                # label (the beta only) at the smooth end, where the curves spread out, unless
                # that end is next to the chosen star or the curve never gets down to the target
                top = j[-1] > target or abs(d[-1] - cx) < 12
                at, off = ((d[0], j[0]), (0, 5)) if top else ((d[-1], j[-1]), (0, -11))
                ax.annotate(beta_text.replace("β=", ""), at, textcoords="offset points",
                            xytext=off, fontsize=7, color="#9ca3af", ha="center")
        ax.text(0.02, 0.03, "thin grey: 1€ with other β (number = β)", transform=ax.transAxes,
                fontsize=8, color="#9ca3af", ha="left", va="bottom")
        ax.plot([cx], [cy], "*", color=BLUE, ms=14, mec="white", mew=1, zorder=5)
        ax.annotate(f"chosen: 1€, {CHOSEN.get('min_cutoff'):g} Hz, β={CHOSEN.get('beta'):g}\n"
                    f"{cy:.2f} px/frame, {cx:.0f} ms", (cx, cy), textcoords="axes fraction",
                    xytext=(0.36, 0.62), fontsize=9, color=BLUE, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8, shrinkB=6))
        ax.set_title(titles[p], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("delay during fast movement (ms)", fontsize=10, color=INK)
        ax.set_ylabel("jitter when still (px per frame)", fontsize=10, color=INK)
        ax.set_xlim(left=min(-5, ax.get_xlim()[0]))
        ax.set_ylim(bottom=0)
        ax.text(0.98, 0.02, "lower left = better", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color=GREY)
    ma = next(r for r in rows if r["family"] == "ma" and r["window"] == target_window)
    title = (f"The chosen 1€ filter shakes less than MA({target_window}) when still "
             f"({chosen['jitter_px_wrist']:.2f} vs {ma['jitter_px_wrist']:.2f} px/frame) and lags "
             f"{chosen['delay_ms_wrist']:.0f} ms instead of {ma['delay_ms_wrist']:.0f} ms (wrist)")
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def example_clip(index: list[dict], seq: Path) -> dict | None:
    """The fully detected throw clip with the widest wrist movement in x."""
    best, best_range = None, -1.0
    for r in index:
        if not r["label"].startswith("throw") or float(r["found_rate"]) < 1:
            continue
        with np.load(seq / "raw" / f"{r['clip_id']}.npz") as z:
            if not z["detected"].all():
                continue
            x = z["lm"][:, 0, 0]
            rng = float(np.nanmax(x) - np.nanmin(x))
            if rng > best_range:
                best_range = rng
                best = {k: z[k] for k in ("clip_id", "label", "lm", "t_ms", "in_segment")}
    return best


def plot_example(clip: dict, shown: list[tuple[str, Setting, dict]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    _style(ax)
    t = (clip["t_ms"] - clip["t_ms"][0]) / 1000
    seg = clip["in_segment"]
    ax.axvspan(t[seg][0], t[seg][-1], color="#f3f4f6", zorder=0)
    ax.text(t[seg][0], 1.0, " annotated throw", transform=ax.get_xaxis_transform(), va="top",
            fontsize=8, color=GREY)
    xy = clip["lm"][..., :2].astype(np.float64)
    ax.plot(t, xy[:, 0, 0], "o", color="#9ca3af", ms=3, label="raw MediaPipe", zorder=2)
    styles = {"ma": dict(color=GREY, lw=1.6), "lp": dict(color=GREY, lw=1.6, ls="--"),
              "oe": dict(color=BLUE, lw=2.2)}
    for name, s, row in shown:
        y = filter_sequence(xy, s.make(), clip["t_ms"])
        ax.plot(t, y[:, 0, 0], zorder=3, **styles[s.family],
                label=f"{name}: {s.make()!r}  (jitter {row['jitter_px_wrist']:.2f} px/frame, "
                      f"delay {row['delay_ms_wrist']:.0f} ms)")
    ax.set_xlabel("time (s)", fontsize=10, color=INK)
    ax.set_ylabel("wrist x (px)", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False, loc="best")
    ax.set_title(f"The chosen 1€ filter stays on the throw, the task 13 filters trail it "
                 f"({clip['label'].item()}, {clip['clip_id'].item()})", fontsize=10.5, color=INK,
                 loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def print_summary(rows: list[dict], same: list[dict], meters: dict, settings: list[Setting],
                  target_window: int) -> None:
    raw = settings.index(Setting("ma", (("window", 1),)))
    key = [Setting("ma", (("window", target_window),)),
           Setting("lp", (("alpha", next(a for a in LP_ALPHAS
                                         if math.isclose(a, matched_alpha(target_window)))),)),
           CHOSEN]
    for p in POINT_SETS:
        m = meters[(raw, p)]
        print(f"\n{p}: {m.still_samples} still, {m.slow_samples} slow and {m.moving_samples} "
              f"moving samples")
        print(f"  {'filter':<48} {'jitter':>7} {'slow jitter':>12} {'delay':>9}")
        for s in [settings[raw]] + key:
            r = _row(rows, s)
            print(f"  {r['filter']:<48} {r[f'jitter_px_{p}']:>7.3f} {r[f'slow_jitter_px_{p}']:>12.3f} "
                  f"{r[f'delay_ms_{p}']:>6.1f} ms" + ("   <- chosen" if r["chosen"] else ""))
        target = next(r["target_jitter_px"] for r in same if r["points"] == p)
        print(f"  at the jitter of MA({target_window}) = {target:.3f} px/frame:")
        for r in (r for r in same if r["points"] == p):
            print(f"    {r['curve']:<20} delay {r['delay_ms_at_target']:>6.1f} ms, "
                  f"slow jitter {r['slow_jitter_px_at_target']:.3f} px/frame")
        b = best_one_euro(same, p)
        if b:
            print(f"  lowest delay at this jitter: {b['curve']}")
    if any(r[f"delay_at_limit_{p}"] for r in rows for p in POINT_SETS):
        print("\nNote: some delays hit the edge of the shifts tried (delay_at_limit in the CSV).")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Task 14: jitter and delay of the three filters.")
    ap.add_argument("--seq", type=Path, default=SEQ, help="folder with clips.csv and raw/")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--labels", nargs="+", help="only these clip labels (default: all)")
    ap.add_argument("--limit", type=int, help="random sample of this many clips (quick test)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--target-window", type=int, default=5,
                    help="compare the filters at the jitter of this moving average")
    ap.add_argument("--still-speed", type=float, default=MeterSettings.still_speed,
                    help="px per frame below which the hand counts as still")
    ap.add_argument("--moving-speed", type=float, default=MeterSettings.moving_speed,
                    help="px per frame above which the hand counts as moving fast")
    args = ap.parse_args(argv)

    index_path = args.seq / "clips.csv"
    if not index_path.exists():
        sys.exit(f"{index_path} not found. Run python scripts/extract_sequences.py first.")
    windows = [n for n in MA_WINDOWS if any(math.isclose(a, matched_alpha(n)) for a in LP_ALPHAS)]
    if args.target_window not in windows:
        ap.error(f"--target-window must be one of {windows} (a moving average whose matched "
                 f"low-pass is in the grid)")
    try:
        meter_settings = MeterSettings(still_speed=args.still_speed, moving_speed=args.moving_speed)
    except ValueError as e:
        ap.error(str(e))
    with open(index_path, newline="", encoding="utf-8") as f:
        index = list(csv.DictReader(f))
    if args.labels:
        index = [r for r in index if r["label"] in set(args.labels)]
    if args.limit:
        pick = np.random.default_rng(0).permutation(len(index))[:args.limit]
        index = [index[i] for i in sorted(pick)]
    if not index:
        sys.exit("no clips selected")
    paths = [args.seq / "raw" / f"{r['clip_id']}.npz" for r in index]
    missing = [p for p in paths if not p.exists()]
    if missing:
        sys.exit(f"{len(missing)} clip files missing, e.g. {missing[0]}. Rerun extract_sequences.py.")
    fps = float(index[0]["fps"])

    settings = settings_grid()
    print(f"{len(index)} clips, {len(settings)} filter settings, {args.workers} workers")
    t0 = time.time()
    meters, used, frames = measure(paths, settings, meter_settings, args.workers)
    print(f"Measured in {time.time() - t0:.0f} s: {used} clips with usable frames, {frames} frames.")

    rows = result_rows(settings, meters, fps)
    same = same_jitter_rows(rows, args.target_window)
    args.results.mkdir(parents=True, exist_ok=True)
    write_csv(args.results / "task14_jitter_delay.csv", rows)
    write_csv(args.results / "task14_same_jitter.csv", same)
    plot_tradeoff(rows, same, args.target_window, args.results / "task14_jitter_delay.png")
    print_summary(rows, same, meters, settings, args.target_window)

    clip = example_clip(index, args.seq)
    if clip is not None:
        ma = Setting("ma", (("window", args.target_window),))
        lp = Setting("lp", (("alpha", next(a for a in LP_ALPHAS
                                           if math.isclose(a, matched_alpha(args.target_window)))),))
        shown = [("moving average (task 13)", ma, _row(rows, ma)),
                 ("low-pass (task 13)", lp, _row(rows, lp)),
                 ("1€ (chosen)", CHOSEN, _row(rows, CHOSEN))]
        plot_example(clip, shown, args.results / "task14_example.png")
    print(f"\nWrote {args.results / 'task14_jitter_delay.csv'}, task14_same_jitter.csv, "
          f"task14_jitter_delay.png and task14_example.png.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
