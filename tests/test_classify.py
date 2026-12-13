import csv
import math

import numpy as np
import pytest

from scripts import train_classifiers as tc
from src import classify as cl
from src import joint_angles as ja
from src.features import CARRY_COLS, FEATURE_NAMES
from src.normalize import META_COLS, NORM_COLS, UPRIGHT_COLS


def _straight_hand():
    lm = np.zeros((21, 3))
    for k, chain in enumerate(ja.CHAINS.values()):
        for step, i in enumerate(chain[1:], start=1):
            lm[i] = [k - 2, -step, 0]
    return lm


def test_angle_names():
    assert len(ja.ANGLE_NAMES) == 19 == len(set(ja.ANGLE_NAMES))
    assert len(ja.BEND_NAMES) == 15 and len(ja.SPREAD_NAMES) == 4
    assert "ja_index_pip" in ja.ANGLE_NAMES and "ja_thumb_ip" in ja.ANGLE_NAMES
    assert ja.SPREAD_NAMES[0] == "js_thumb_index"


def test_straight_fingers_have_no_bend_and_parallel_fingers_no_spread():
    a = dict(zip(ja.ANGLE_NAMES, ja.joint_angles(_straight_hand()[None])[0]))
    for n in ja.BEND_NAMES:
        if n not in ("ja_thumb_cmc", "ja_index_mcp", "ja_middle_mcp", "ja_ring_mcp", "ja_pinky_mcp"):
            assert a[n] == pytest.approx(0, abs=1e-9)
    for n in ja.SPREAD_NAMES:
        assert a[n] == pytest.approx(0, abs=1e-9)


def test_known_bend_and_spread():
    lm = _straight_hand()
    lm[7] = lm[6] + [1, 0, 0]
    lm[8] = lm[7] + [1, 0, 0]
    a = dict(zip(ja.ANGLE_NAMES, ja.joint_angles(lm[None])[0]))
    assert a["ja_index_pip"] == pytest.approx(math.pi / 2)
    assert a["ja_index_dip"] == pytest.approx(0, abs=1e-9)
    lm = _straight_hand()
    lm[10:13] = lm[9] + np.array([[0, 0, 1], [0, 0, 2], [0, 0, 3]])
    a3 = dict(zip(ja.ANGLE_NAMES, ja.joint_angles(lm[None], dims=3)[0]))
    assert a3["js_index_middle"] == pytest.approx(math.pi / 2)
    assert a3["ja_middle_mcp"] == pytest.approx(math.pi / 2)


def test_invariant_to_scale_rotation_and_mirror():
    rng = np.random.default_rng(0)
    lm = rng.normal(0, 1, (21, 3))
    t = math.radians(40)
    rot = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    base = ja.joint_angles(lm[None])[0]
    assert np.allclose(ja.joint_angles((2.5 * lm @ rot.T + 3)[None])[0], base)
    assert np.allclose(ja.joint_angles((lm * [-1, 1, 1])[None])[0], base)


def test_2d_ignores_z_and_bad_input_raises():
    lm = _straight_hand()
    lm[8, 2] = 5
    assert ja.joint_angles(lm[None], dims=2)[0] == pytest.approx(ja.joint_angles(_straight_hand()[None], dims=2)[0])
    assert ja.joint_angles(lm[None], dims=3)[0][ja.ANGLE_NAMES.index("ja_index_dip")] > 0.1
    with pytest.raises(ValueError):
        ja.joint_angles(np.zeros((2, 20, 3)))
    with pytest.raises(ValueError):
        ja.joint_angles(np.zeros((2, 21, 3)), dims=4)


def _write_tables(tmp_path, per_class=30, ipn_rows=4):
    rng = np.random.default_rng(1)
    centres = {c: rng.normal(0, 1, 63) for c in cl.CLASSES}
    norm_rows, dist_rows = [], []
    n = 0
    for c in cl.CLASSES:
        for _ in range(per_class):
            up = centres[c] + rng.normal(0, 0.05, 63)
            meta = {"image_id": f"img{n}", "hand_idx": 0, "label": c, "source": "class",
                    "user_id": f"u{n}", "split": "train", "path": "", "handedness": "Right",
                    "hand_score": 1, "hagrid_diff": ""}
            orient = {"palm_size": 1, "angle": 0.1, "angle_sin": math.sin(0.1), "angle_cos": math.cos(0.1)}
            norm_rows.append({**meta, **orient, **dict(zip(UPRIGHT_COLS, up)), **dict(zip(NORM_COLS, up))})
            dist_rows.append({**meta, **{k: orient[k] for k in CARRY_COLS},
                              **dict(zip(FEATURE_NAMES, rng.normal(0, 1, 20)))})
            n += 1
    for k in range(ipn_rows):
        r = dict(norm_rows[0], image_id=f"ipn{k}", source="ipn", label="no_gesture")
        norm_rows.append(r)
        dist_rows.append(dict(dist_rows[0], image_id=f"ipn{k}", source="ipn", label="no_gesture"))
    paths = []
    for name, rows in (("norm.csv", norm_rows), ("dist.csv", dist_rows)):
        p = tmp_path / name
        with open(p, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        paths.append(p)
    return paths


def test_load_dataset_builds_the_four_feature_sets(tmp_path):
    norm, dist = _write_tables(tmp_path)
    d = cl.load_dataset(norm, dist, sources={"class", "idle_hand"})
    assert len(d["y"]) == 180 and d["classes"] == cl.CLASSES
    assert {k: v.shape[1] for k, v in d["X"].items()} == {"ux": 42, "nx": 42, "nx_angle": 44, "geom": 41}
    assert all(len(d["names"][k]) == d["X"][k].shape[1] for k in d["X"])
    assert len(cl.load_dataset(norm, dist)["y"]) == 184


def test_load_dataset_refuses_misaligned_tables(tmp_path):
    norm, dist = _write_tables(tmp_path)
    with open(dist, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows[0], rows[1] = rows[1], rows[0]
    rows[0]["image_id"], rows[1]["image_id"] = "x", "y"
    with open(dist, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with pytest.raises(ValueError):
        cl.load_dataset(norm, dist)


@pytest.mark.parametrize("model", cl.TASK11_MODELS + cl.TASK12_MODELS + cl.TASK17_MODELS)
def test_every_model_learns_separable_classes_without_sharing_people(model):
    rng = np.random.default_rng(0)
    y = np.repeat(np.array(cl.CLASSES), 25)
    X = rng.normal(0, 0.1, (len(y), 6)) + np.repeat(np.eye(6) * 3, 25, axis=0)
    groups = np.array([f"p{i // 2}" for i in range(len(y))])
    r = cl.evaluate(X, y, groups, model, outer=5, inner=3, n_jobs=1)
    assert r["acc"].mean() > 0.9 and len(r["params"]) == 5
    for g in set(groups):
        assert len(set(r["fold"][groups == g])) == 1
    pc = cl.per_class(y, r["pred"], cl.CLASSES)
    assert [c["class"] for c in pc] == cl.CLASSES and sum(c["support"] for c in pc) == len(y)
    assert cl.confusion(y, r["pred"], cl.CLASSES).sum() == len(y)


def test_script_writes_tables_and_figures(tmp_path):
    norm, dist = _write_tables(tmp_path)
    out = tmp_path / "out"
    tc.main(["--norm", str(norm), "--dist", str(dist), "--out", str(out),
             "--predictions", str(tmp_path / "pred.csv"), "--models", "knn", "naive_bayes",
             "--features", "ux", "geom", "--jobs", "1"])
    for name in ("summary.csv", "per_class.csv", "accuracy_grid.png", "confusion_ux.png",
                 "confusion_geom.png", "confusion_ux.csv"):
        assert (out / name).exists()
    with open(out / "summary.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["model"], r["features"]) for r in rows] == [
        ("knn", "ux"), ("naive_bayes", "ux"), ("knn", "geom"), ("naive_bayes", "geom")]
    assert float(rows[0]["accuracy_mean"]) > 0.9
    with open(tmp_path / "pred.csv", encoding="utf-8") as f:
        assert sum(1 for _ in f) == 1 + 4 * 180
