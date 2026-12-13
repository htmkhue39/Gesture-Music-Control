"""End-to-end test of scripts/jitter_delay_study.py (task 14) on small synthetic clips."""
import csv

import numpy as np
import pytest

from scripts import jitter_delay_study as st


def write_clips(seq, n_clips=4, n=200, sigma=0.3):
    """Clips like the task 13 output: still, a slow move (3 px per frame), a throw (10 px per
    frame), still; white noise."""
    rng = np.random.default_rng(0)
    (seq / "raw").mkdir(parents=True)
    index = []
    for c in range(n_clips):
        clip_id = f"v{c}_000001"
        x = np.concatenate([np.full(60, 400.0), 400.0 - 3.0 * np.arange(1, 31),
                            310.0 - 10.0 * np.arange(1, 31), np.full(80, 10.0)])
        lm = np.zeros((n, 21, 3))
        lm[..., 0] = x[:, None] + 5.0 * np.arange(21)
        lm[..., 1] = 240.0 + 3.0 * np.arange(21)
        lm[..., :2] += rng.normal(scale=sigma, size=(n, 21, 2))
        in_segment = np.zeros(n, bool)
        in_segment[50:130] = True
        np.savez(seq / "raw" / f"{clip_id}.npz", clip_id=np.array(clip_id),
                 label=np.array("throw_right" if c % 2 else "throw_left"), fps=np.array(30.0),
                 lm=lm.astype(np.float32), t_ms=np.arange(n) * 1000 / 30,
                 in_segment=in_segment, detected=np.ones(n, bool))
        index.append({"clip_id": clip_id, "label": "throw_right" if c % 2 else "throw_left",
                      "fps": 30.0, "found_rate": 1.0})
    with open(seq / "clips.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(index[0]))
        wr.writeheader()
        wr.writerows(index)


def test_study_end_to_end(tmp_path, capsys):
    seq, res = tmp_path / "sequences", tmp_path / "results"
    write_clips(seq)
    assert st.main(["--seq", str(seq), "--results", str(res), "--workers", "1"]) == 0
    for name in ("task14_jitter_delay.csv", "task14_same_jitter.csv", "task14_jitter_delay.png",
                 "task14_example.png"):
        assert (res / name).stat().st_size > 0

    with open(res / "task14_jitter_delay.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(st.settings_grid())
    chosen = [r for r in rows if r["chosen"] == "True"]
    assert len(chosen) == 1 and chosen[0]["filter"] == "OneEuro(min_cutoff=1, beta=0.03, d_cutoff=1)"
    ma = {int(r["window"]): r for r in rows if r["family"] == "ma"}
    for p in ("wrist", "all"):
        assert abs(float(ma[1][f"delay_frames_{p}"])) < 0.3          # raw: no delay
        assert float(ma[5][f"delay_frames_{p}"]) == pytest.approx(2.0, abs=0.3)
        assert float(ma[5][f"jitter_px_{p}"]) < float(ma[1][f"jitter_px_{p}"]) / 3
        assert int(ma[1][f"still_samples_{p}"]) > 0 and int(ma[1][f"moving_samples_{p}"]) > 0
        assert int(ma[1][f"slow_samples_{p}"]) > 0
        assert float(ma[5][f"slow_jitter_px_{p}"]) < float(ma[1][f"slow_jitter_px_{p}"])

    with open(res / "task14_same_jitter.csv", newline="", encoding="utf-8") as f:
        same = list(csv.DictReader(f))
    assert {r["points"] for r in same} == {"wrist", "all"}
    oe = [r for r in same if r["points"] == "wrist" and r["curve"] == "one-euro beta=0.03"][0]
    ma5 = [r for r in same if r["points"] == "wrist" and r["curve"] == "moving average"][0]
    assert float(oe["delay_ms_at_target"]) < float(ma5["delay_ms_at_target"])
    out = capsys.readouterr().out
    assert "<- chosen" in out and "lowest delay at this jitter" in out


def test_delay_at_jitter_follows_the_setting_order():
    rows = [{"family": "ma", "window": w, "curve": "moving average", "jitter_px_wrist": j,
             "delay_ms_wrist": d} for w, j, d in [(1, 0.9, 0), (3, 0.4, 33), (5, 0.3, 66),
                                                    (9, 0.2, 120), (15, 0.25, 200)]]
    assert st.delay_at_jitter(rows, "moving average", "wrist", 0.35) == pytest.approx(49.5)
    # 0.22 is crossed between windows 5 and 9; the rise at window 15 is ignored
    assert st.delay_at_jitter(rows, "moving average", "wrist", 0.22) == pytest.approx(109.2)
    assert np.isnan(st.delay_at_jitter(rows, "moving average", "wrist", 0.1))
