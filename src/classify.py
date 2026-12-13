from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.features import FEATURE_NAMES
from src.joint_angles import ANGLE_NAMES, joint_angles
from src.normalize import UPRIGHT_COLS

CLASSES = ["palm", "like", "dislike", "peace", "call", "no_gesture"]
ORIENT_COLS = ["angle_sin", "angle_cos"]
UX_COLS = [f"u{a}{i}" for i in range(21) for a in "xy"]
NX_COLS = [f"n{a}{i}" for i in range(21) for a in "xy"]
FEATURE_SETS = {
    "ux": "normalized x, y, not rotated (42)",
    "nx": "normalized x, y, rotated upright (42)",
    "nx_angle": "rotated x, y + hand angle sin/cos (44)",
    "geom": "20 distances + 19 joint angles + hand angle sin/cos (41)",
}
TASK11_MODELS = ["knn", "naive_bayes", "decision_tree"]
TASK12_MODELS = ["random_forest", "svm_linear", "svm_rbf"]
TASK17_MODELS = ["gradient_boosting", "mlp"]


def model_grid(name: str, seed: int = 0):
    if name == "knn":
        return KNeighborsClassifier(), {"clf__n_neighbors": [1, 3, 5, 9, 15, 25],
                                        "clf__weights": ["uniform", "distance"]}
    if name == "naive_bayes":
        return GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]}
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed), {"clf__max_depth": [None, 8, 16, 24],
                                                           "clf__min_samples_leaf": [1, 5, 20]}
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1), \
            {"clf__max_features": ["sqrt", 0.3], "clf__min_samples_leaf": [1, 3]}
    if name == "svm_linear":
        return LinearSVC(dual="auto", max_iter=10000, random_state=seed), \
            {"clf__C": [0.01, 0.1, 1, 10]}
    if name == "svm_rbf":
        return SVC(kernel="rbf", cache_size=1000), {"clf__C": [1, 10, 100],
                                                     "clf__gamma": ["scale", 0.01, 0.1]}
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=300, early_stopping=False, random_state=seed), \
            {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31]}
    if name == "mlp":
        return MLPClassifier(max_iter=300, early_stopping=False,
                             random_state=seed), \
            {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": [1e-4, 1e-2]}
    raise ValueError(f"unknown model {name}")


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_dataset(norm_csv: Path, dist_csv: Path, classes=CLASSES, sources=None,
                 angle_dims: int = 3) -> dict:
    norm, dist = _read(norm_csv), _read(dist_csv)
    if len(norm) != len(dist):
        raise ValueError(f"{norm_csv} and {dist_csv} have different row counts")
    keep = [i for i, r in enumerate(norm)
            if r["label"] in classes and (sources is None or r["source"] in sources)]
    norm = [norm[i] for i in keep]
    dist = [dist[i] for i in keep]
    for a, b in zip(norm, dist):
        if (a["image_id"], a["hand_idx"], a["label"]) != (b["image_id"], b["hand_idx"], b["label"]):
            raise ValueError("landmark and distance rows are not in the same order")

    def mat(rows, cols):
        return np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)

    lm = mat(norm, UPRIGHT_COLS).reshape(-1, 21, 3)
    orient = mat(norm, ORIENT_COLS)
    geom = np.hstack([mat(dist, FEATURE_NAMES), joint_angles(lm, angle_dims), orient])
    return {
        "y": np.array([r["label"] for r in norm]),
        "groups": np.array([r["user_id"] for r in norm]),
        "image_id": [r["image_id"] for r in norm],
        "hand_idx": [r["hand_idx"] for r in norm],
        "X": {"ux": mat(norm, UX_COLS), "nx": mat(norm, NX_COLS),
              "nx_angle": np.hstack([mat(norm, NX_COLS), orient]), "geom": geom},
        "names": {"ux": UX_COLS, "nx": NX_COLS, "nx_angle": NX_COLS + ORIENT_COLS,
                  "geom": FEATURE_NAMES + ANGLE_NAMES + ORIENT_COLS},
        "classes": [c for c in classes if c in {r["label"] for r in norm}],
    }


def evaluate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model: str, outer: int = 5,
             inner: int = 3, seed: int = 0, n_jobs: int = -1) -> dict:
    est, grid = model_grid(model, seed)
    pipe = Pipeline([("scale", StandardScaler()), ("clf", est)])
    outer_cv = StratifiedGroupKFold(n_splits=outer, shuffle=True, random_state=seed)
    pred = np.empty(len(y), dtype=object)
    fold = np.empty(len(y), dtype=int)
    acc, f1, params, fit_s, pred_us = [], [], [], [], []
    for k, (tr, te) in enumerate(outer_cv.split(X, y, groups)):
        search = GridSearchCV(clone(pipe), grid, scoring="accuracy", n_jobs=n_jobs, refit=True,
                              cv=StratifiedGroupKFold(n_splits=inner, shuffle=True,
                                                      random_state=seed + 1 + k))
        t0 = time.perf_counter()
        search.fit(X[tr], y[tr], groups=groups[tr])
        fit_s.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        p = search.predict(X[te])
        pred_us.append((time.perf_counter() - t0) / len(te) * 1e6)
        pred[te], fold[te] = p, k
        acc.append(accuracy_score(y[te], p))
        f1.append(f1_score(y[te], p, average="macro"))
        params.append({k2.removeprefix("clf__"): v for k2, v in search.best_params_.items()})
    return {"pred": pred, "fold": fold, "acc": np.array(acc), "f1": np.array(f1),
            "params": params, "fit_s": float(np.mean(fit_s)), "predict_us": float(np.mean(pred_us))}


def per_class(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> list[dict]:
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    return [{"class": c, "precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
             "f1": round(float(f[i]), 4), "support": int(s[i])} for i, c in enumerate(classes)]


def most_common_params(params: list[dict]) -> str:
    key, n = Counter(json.dumps(p, sort_keys=True) for p in params).most_common(1)[0]
    return f"{key} ({n}/{len(params)} folds)"


def confusion(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> np.ndarray:
    return confusion_matrix(y, pred, labels=classes)
