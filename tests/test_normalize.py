import csv
import math

import numpy as np
import pytest

from src import normalize as nz


def _hand(seed=0):
    """A fake right hand: wrist at (300, 400), fingers pointing up (image y grows down)."""
    rng = np.random.default_rng(seed)
    lm = np.zeros((21, 3))
    lm[0] = [300, 400, 0]
    lm[9] = [300, 300, -5]          # middle MCP 100 px above the wrist
    lm[5] = [270, 310, 0]           # index MCP  } knuckle width 60 px, shorter than wrist -> MCP9,
    lm[17] = [330, 315, 0]          # pinky MCP  } so the palm size is 100 px
    others = [i for i in range(1, 21) if i not in (5, 9, 17)]
    lm[others] = [300, 330, 0] + rng.normal(0, 40, (len(others), 3))
    return lm


def _rot(lm, deg, center):
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    out = lm.copy()
    out[:, :2] = (lm[:, :2] - center) @ R.T + center
    return out


def test_wrist_at_origin_and_middle_mcp_on_unit_up_axis():
    out, info = nz.normalize_hand(_hand())
    assert np.allclose(out[0], 0)
    assert np.allclose(out[9, :2], [0, -1])
    assert info["palm_size"] == pytest.approx(100)
    assert info["angle"] == pytest.approx(0)


def test_invariant_to_translation_and_scale():
    lm = _hand()
    moved = lm * 2.5
    moved[:, :2] += [123, -45]
    a, _ = nz.normalize_hand(lm)
    b, info = nz.normalize_hand(moved)
    assert np.allclose(a, b)
    assert info["palm_size"] == pytest.approx(250)


@pytest.mark.parametrize("deg", [30, -75, 180])
def test_rotation_is_removed_but_reported(deg):
    lm = _hand()
    a, _ = nz.normalize_hand(lm)
    b, info = nz.normalize_hand(_rot(lm, deg, lm[0, :2]))
    assert np.allclose(a, b)
    # the angle is kept, so thumb up (like) and thumb down (dislike) stay separable
    a = math.radians(deg)
    assert math.sin(info["angle"]) == pytest.approx(math.sin(a), abs=1e-9)
    assert math.cos(info["angle"]) == pytest.approx(math.cos(a), abs=1e-9)


def test_rotate_false_keeps_orientation():
    lm = _rot(_hand(), 90, _hand()[0, :2])
    out, info = nz.normalize_hand(lm, rotate=False)
    assert np.allclose(out[9, :2], [1, 0])       # turned 90 deg clockwise on screen: MCP to the right
    assert math.degrees(info["angle"]) == pytest.approx(90)


def test_left_hand_is_mirrored_to_a_right_hand():
    right = _hand()
    left = right.copy()
    left[:, 0] = 1000 - left[:, 0]          # mirror image of the same hand
    a, _ = nz.normalize_hand(right, handedness="Right")
    b, _ = nz.normalize_hand(left, handedness="Left")
    assert np.allclose(a, b)
    c, _ = nz.normalize_hand(left, handedness="Left", mirror_left=False)
    assert not np.allclose(a, c)


def test_batch_matches_single():
    hands = np.stack([_rot(_hand(s), 20 * s, [300, 400]) for s in range(5)])
    handed = ["Right", "Left", "Right", "Left", "Right"]
    out, size, angle = nz.normalize_batch(hands, handed)
    for i in range(5):
        one, info = nz.normalize_hand(hands[i], handed[i])
        assert np.allclose(out[i], one)
        assert size[i] == pytest.approx(info["palm_size"])
        assert angle[i] == pytest.approx(info["angle"])


def test_foreshortened_hand_uses_knuckle_width():
    """Fingers pointing at the camera: wrist -> MCP9 almost vanishes, the knuckle line does not."""
    lm = _hand()
    lm[9] = lm[0] + [0, -2, 0]                    # wrist -> MCP9 only 2 px
    out, info = nz.normalize_hand(lm)
    assert info["palm_size"] == pytest.approx(np.hypot(60, 5))   # index MCP -> pinky MCP
    assert np.abs(out).max() < 10                  # no blow-up (dividing by 2 px would give ~100)


def test_degenerate_hand_raises():
    lm = np.zeros((21, 3))
    with pytest.raises(ValueError):
        nz.normalize_hand(lm)


def test_normalize_csv(tmp_path):
    from scripts.extract_landmarks import COLUMNS, LM_COLS
    src = tmp_path / "raw.csv"
    rows = []
    for i, (det, handed) in enumerate([(1, "Right"), (0, ""), (1, "Left")]):
        r = {c: "" for c in COLUMNS}
        r.update(image_id=f"img{i}", hand_idx=0, label="palm", source="class", user_id=f"u{i}",
                 split="train", detected=det, handedness=handed)
        if det:
            hand = _hand(i) if i == 0 else _rot(_hand(i), 90, _hand(i)[0, :2])   # img2 turned 90 deg
            r.update(dict(zip(LM_COLS, hand.reshape(-1))))
        rows.append(r)
    with open(src, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLUMNS)
        wr.writeheader()
        wr.writerows(rows)

    out = tmp_path / "norm.csv"
    n_in, n_out = nz.normalize_csv(src, out)
    assert (n_in, n_out) == (3, 2)
    with open(out, newline="") as f:
        got = list(csv.DictReader(f))
    assert [r["image_id"] for r in got] == ["img0", "img2"]
    assert set(nz.NORM_COLS) <= set(got[0]) and set(nz.UPRIGHT_COLS) <= set(got[0])
    assert {"palm_size", "angle_sin", "angle_cos", "user_id", "label"} <= set(got[0])
    assert "wx0" not in got[0] and "x0" not in got[0]
    for r in got:                                   # rotated set: always upright
        assert float(r["nx9"]) == pytest.approx(0, abs=1e-4)
        assert float(r["ny9"]) == pytest.approx(-1, abs=1e-4)
    # unrotated set keeps the direction: img0 points up, img2 (left hand, mirrored) points sideways
    assert (float(got[0]["ux9"]), float(got[0]["uy9"])) == (pytest.approx(0, abs=1e-4), pytest.approx(-1, abs=1e-4))
    assert abs(float(got[1]["ux9"])) == pytest.approx(1, abs=1e-4)
    assert float(got[1]["uy9"]) == pytest.approx(0, abs=1e-4)
