import csv
import math

import numpy as np
import pytest

from src import features as ft
from src import normalize as nz


def _hand(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (21, 3))


def test_names_match_columns():
    assert len(ft.FEATURE_NAMES) == 20 == len(set(ft.FEATURE_NAMES))
    assert ft.FEATURE_NAMES[:10] == [n for n in ft.FEATURE_NAMES if n.startswith("tt_")]
    assert ft.TIP_TIP + ft.TIP_WRIST == ft.FEATURE_NAMES[:15]
    assert "tt_thumb_index" in ft.FEATURE_NAMES and "tw_pinky" in ft.FEATURE_NAMES
    assert "tb_thumb" in ft.FEATURE_NAMES


def test_known_distances():
    lm = np.zeros((21, 3))
    lm[4] = [3, 4, 0]          # thumb tip: 5 from the wrist
    lm[8] = [3, 0, 0]          # index tip: 4 from the thumb tip
    lm[5] = [0, 4, 0]          # index MCP: 3 from the thumb tip
    lm[4, 2] = 12              # z is ignored in 2-D
    f = dict(zip(ft.FEATURE_NAMES, ft.fingertip_distances(lm[None])[0]))
    assert f["tw_thumb"] == pytest.approx(5)
    assert f["tt_thumb_index"] == pytest.approx(4)
    assert f["tb_thumb"] == pytest.approx(3)
    f3 = dict(zip(ft.FEATURE_NAMES, ft.fingertip_distances(lm[None], dims=3)[0]))
    assert f3["tw_thumb"] == pytest.approx(13)


def test_invariant_to_rotation_and_mirror():
    """Documents a limitation: distances cannot see direction (e.g. like vs dislike)."""
    lm = _hand()
    a = math.radians(70)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    turned = lm.copy()
    turned[:, :2] = lm[:, :2] @ R.T
    mirrored = lm.copy()
    mirrored[:, 0] *= -1
    base = ft.fingertip_distances(lm[None])
    assert np.allclose(base, ft.fingertip_distances(turned[None]))
    assert np.allclose(base, ft.fingertip_distances(mirrored[None]))


def test_rejects_bad_shape():
    with pytest.raises(ValueError):
        ft.fingertip_distances(np.zeros((3, 20, 3)))


def test_features_csv(tmp_path):
    raw = tmp_path / "raw.csv"
    norm = tmp_path / "norm.csv"
    from scripts.extract_landmarks import COLUMNS, LM_COLS
    with open(raw, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLUMNS)
        wr.writeheader()
        for i in range(3):
            lm = _hand(i)
            lm[9] = lm[0] + [0, -2, 0]                    # palm size 2
            r = {c: "" for c in COLUMNS}
            r.update(image_id=f"img{i}", hand_idx=0, label="palm", source="class",
                     user_id=f"u{i}", split="train", detected=1, handedness="Right")
            r.update(dict(zip(LM_COLS, lm.reshape(-1))))
            wr.writerow(r)
    nz.normalize_csv(raw, norm)

    out = tmp_path / "feat.csv"
    assert ft.features_csv(norm, out) == 3
    with open(out, newline="") as f:
        got = list(csv.DictReader(f))
    assert [r["image_id"] for r in got] == ["img0", "img1", "img2"]
    assert {"label", "user_id", "palm_size", "angle_sin", "angle_cos"} <= set(got[0])
    assert set(ft.FEATURE_NAMES) <= set(got[0])
    assert not any(c.startswith(("ux", "nx")) for c in got[0])
    # distances are in palm-size units: raw distance / 2
    lm = _hand(0)
    lm[9] = lm[0] + [0, -2, 0]
    expected = np.linalg.norm(lm[4, :2] - lm[0, :2]) / 2
    assert float(got[0]["tw_thumb"]) == pytest.approx(expected, abs=1e-4)
