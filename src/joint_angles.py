from __future__ import annotations

import numpy as np

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
CHAINS = {
    "thumb": [0, 1, 2, 3, 4],
    "index": [0, 5, 6, 7, 8],
    "middle": [0, 9, 10, 11, 12],
    "ring": [0, 13, 14, 15, 16],
    "pinky": [0, 17, 18, 19, 20],
}
JOINTS = {"thumb": ["cmc", "mcp", "ip"], "index": ["mcp", "pip", "dip"],
          "middle": ["mcp", "pip", "dip"], "ring": ["mcp", "pip", "dip"],
          "pinky": ["mcp", "pip", "dip"]}

_BEND = []
for _f in FINGERS:
    _c = CHAINS[_f]
    for _j, (_a, _b, _d) in zip(JOINTS[_f], zip(_c, _c[1:], _c[2:])):
        _BEND.append((f"ja_{_f}_{_j}", _a, _b, _d))
_SPREAD = [(f"js_{a}_{b}", CHAINS[a][1], CHAINS[a][4], CHAINS[b][1], CHAINS[b][4])
           for a, b in zip(FINGERS, FINGERS[1:])]

BEND_NAMES = [n for n, *_ in _BEND]
SPREAD_NAMES = [n for n, *_ in _SPREAD]
ANGLE_NAMES = BEND_NAMES + SPREAD_NAMES


def _angle_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    cos = (u * v).sum(-1) / np.maximum(nu * nv, 1e-12)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def joint_angles(landmarks: np.ndarray, dims: int = 3) -> np.ndarray:
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.ndim != 3 or lm.shape[1] != 21 or lm.shape[2] < dims or dims not in (2, 3):
        raise ValueError(f"expected (N, 21, >={dims}) landmarks with dims 2 or 3, got {lm.shape}")
    p = lm[:, :, :dims]
    bend = [np.pi - _angle_between(p[:, a] - p[:, b], p[:, d] - p[:, b]) for _, a, b, d in _BEND]
    spread = [_angle_between(p[:, t1] - p[:, b1], p[:, t2] - p[:, b2])
              for _, b1, t1, b2, t2 in _SPREAD]
    return np.stack(bend + spread, axis=1)
