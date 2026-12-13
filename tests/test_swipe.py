import dataclasses

import numpy as np
import pytest

from src import swipe as sw


def _hand(x, y, palm=80.0):
    lm = np.zeros((21, 3))
    lm[:, 0], lm[:, 1] = x, y
    lm[9, 1] = y - palm
    lm[5] = [x - 0.3 * palm, y - 0.9 * palm, 0]
    lm[17] = [x + 0.3 * palm, y - 0.8 * palm, 0]
    return lm


def _clip(xs, ys=None, palm=80.0, fps=30.0):
    ys = np.full(len(xs), 300.0) if ys is None else ys
    lm = np.stack([_hand(x, y, palm) for x, y in zip(xs, ys)])
    return lm, np.arange(len(xs)) * 1000.0 / fps


def _move(x0, x1, frames, still=15):
    return np.concatenate([np.full(still, x0), np.linspace(x0, x1, frames), np.full(still, x1)])


RAW = sw.SwipeSettings(speed=4.0, min_frames=3, min_travel=1.0, point=0, filter="ma", filter_params={"window": 1})


def test_palm_size_takes_the_longer_side():
    assert sw.palm_size(_hand(100, 300, 80)[sw.TRACK_POINTS]) == pytest.approx(80)


def test_fast_move_to_image_left_is_a_right_swipe_and_mirroring_flips_it():
    lm, t = _clip(_move(500, 150, 8))
    assert [e for _, e in sw.detect(lm, t, RAW)] == ["swipe_right"]
    lm, t = _clip(_move(150, 500, 8))
    assert [e for _, e in sw.detect(lm, t, RAW)] == ["swipe_left"]
    mirrored = dataclasses.replace(RAW, mirrored=True)
    assert [e for _, e in sw.detect(lm, t, mirrored)] == ["swipe_right"]


def test_slow_short_and_vertical_moves_are_ignored():
    lm, t = _clip(_move(500, 150, 60))
    assert sw.detect(lm, t, RAW) == []
    lm, t = _clip(_move(300, 240, 3))
    assert sw.detect(lm, t, RAW) == []
    lm, t = _clip(np.full(38, 300.0), _move(400, 100, 8))
    assert sw.detect(lm, t, RAW) == []


def test_fires_once_per_stroke_and_cooldown_hides_the_return():
    xs = np.concatenate([np.full(10, 500), np.linspace(500, 150, 8), np.linspace(150, 500, 8)[1:], np.full(10, 500)])
    lm, t = _clip(xs)
    assert [e for _, e in sw.detect(lm, t, RAW)] == ["swipe_right"]
    no_cool = dataclasses.replace(RAW, cooldown_ms=0)
    assert [e for _, e in sw.detect(lm, t, no_cool)] == ["swipe_right", "swipe_left"]


def test_lost_hand_breaks_the_stroke():
    lm, t = _clip(_move(500, 150, 8))
    lm[18:20] = np.nan
    assert sw.detect(lm, t, RAW) == []


def test_live_update_matches_offline_detect_with_every_filter():
    rng = np.random.default_rng(0)
    xs = np.concatenate([_move(500, 120, 7), _move(120, 520, 9, still=25)])
    xs = xs + rng.normal(0, 1.5, len(xs))
    lm, t = _clip(xs)
    lm[40] = np.nan
    oe = dataclasses.replace(RAW, filter="oe", filter_params={"min_cutoff": 1.0, "beta": 0.03})
    for s in (dataclasses.replace(RAW, filter="lp", filter_params={"alpha": 1 / 3}), oe, RAW):
        det = sw.SwipeDetector(s)
        live = [(i, e) for i in range(len(t)) if (e := det.update(lm[i], t[i]))]
        assert live == sw.detect(lm, t, s) and len(live) == 2


def test_defaults_are_the_setting_chosen_on_ipn():
    s = sw.SwipeSettings()
    assert (s.point, s.filter, s.speed, s.min_frames, s.min_travel) == (12, "lp", 10.0, 2, 0.5)
    lm, t = _clip(np.full(38, 300.0))
    lm[15:20, 12, 0] = np.linspace(300, 0, 5)
    lm[20:, 12, 0] = 0
    assert [e for _, e in sw.detect(lm, t)] == ["swipe_right"]


def test_bad_settings_raise():
    with pytest.raises(ValueError):
        sw.SwipeSettings(speed=-1)
    with pytest.raises(ValueError):
        sw.SwipeSettings(min_frames=0)
    with pytest.raises(ValueError):
        sw.SwipeSettings(min_frames=2.5)
    with pytest.raises(ValueError):
        sw.SwipeSettings(point=21)


def test_tracks_the_chosen_landmark():
    lm, t = _clip(np.full(38, 300.0))
    lm[15:23, 12, 0] = np.linspace(300, 0, 8)
    assert sw.detect(lm, t, RAW) == []
    tip = dataclasses.replace(RAW, point=sw.POINTS["middle_tip"])
    assert [e for _, e in sw.detect(lm, t, tip)] == ["swipe_right"]


def test_study_script_scores_throws_and_false_swipes(tmp_path):
    import csv

    from scripts import swipe_study as st

    raw = tmp_path / "seq" / "raw"
    raw.mkdir(parents=True)
    rows = []
    specs = [("throw_left", _move(150, 500, 8), "train"), ("throw_right", _move(500, 150, 8), "train"),
             ("no_gesture", np.full(38, 300.0), "train"), ("throw_left", _move(150, 500, 8), "val"),
             ("throw_right", _move(150, 500, 8), "val"), ("no_gesture", _move(500, 150, 8), "val")]
    for k, (label, xs, split) in enumerate(specs):
        lm, t = _clip(xs)
        seg = np.zeros(len(t), dtype=bool)
        seg[10:28] = True
        cid = f"c{k}"
        np.savez(raw / f"{cid}.npz", lm=lm, t_ms=t, in_segment=seg, detected=np.ones(len(t), dtype=bool))
        rows.append({"clip_id": cid, "label": label, "user_id": f"u{k}", "split": split, "fps": 30})
    with open(tmp_path / "seq" / "clips.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    out = tmp_path / "out"
    st.main(["--sequences", str(tmp_path / "seq"), "--out", str(out), "--clips-out", str(tmp_path / "p.csv"),
             "--points", "wrist", "--filters", "raw", "oe", "--speeds", "4", "8", "--min-frames", "2",
             "--min-travel", "1", "--max-false", "100", "--workers", "1"])
    for name in ("task18_swipe_grid.csv", "task18_swipe_results.csv", "task18_swipe_curve.png",
                 "task18_swipe_example.png"):
        assert (out / name).exists()
    with open(out / "task18_swipe_results.csv", encoding="utf-8") as f:
        res = {(r["filter"], r["split"], r["class"]): r for r in csv.DictReader(f)}
    raw_val = res[("raw", "val", "all")]
    assert float(raw_val["correct"]) == 0.5 and float(raw_val["wrong"]) == 0.5
    assert float(raw_val["false_clip_rate"]) == 1.0
    assert float(res[("raw", "train", "all")]["correct"]) == 1.0
    with open(tmp_path / "p.csv", encoding="utf-8") as f:
        assert sum(1 for _ in f) == 1 + len(specs)
