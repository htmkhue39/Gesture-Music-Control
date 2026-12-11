"""Task 15 research: how trustworthy are the classifier's confidences, what does a threshold
buy, and which simple cue picks the gesturing hand over an idle one?

Reproduces the tables of docs/task15-decision-rule.md:

    python scripts/confidence_study.py --limit 1500   # quick check (~1 min)
    python scripts/confidence_study.py                # full run (~5 min on a laptop CPU)

Writes results/task15_confidence.csv, results/task15_thresholds.csv and
results/task15_hand_cues.csv, and prints the same tables.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.classify import load_dataset

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
CALIBRATION_BINS = 15
NO_GESTURE = "no_gesture"

# The RBF SVM hyperparameters are the ones task 12 chose (C = 10, gamma = scale).
MODELS = {
    "SVC probability=True (Platt)":
        lambda: SVC(C=10, gamma="scale", probability=True, random_state=0),
    "CalibratedClassifierCV(SVC, ensemble=False)":
        lambda: CalibratedClassifierCV(SVC(C=10, gamma="scale"), method="sigmoid", cv=5,
                                       ensemble=False),
    "Random forest (300 trees)":
        lambda: RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=1,
                                       random_state=0),
    "k-NN (k=15, distance)":
        lambda: KNeighborsClassifier(n_neighbors=15, weights="distance"),
}


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_hands(limit: int | None, seed: int = 0) -> dict:
    """HaGRID hands (gesture classes and idle second hands) with `ux` features."""
    data = load_dataset(ROOT / "data/landmarks_norm.csv", ROOT / "data/features_dist.csv",
                        sources={"class", "idle_hand"})
    source_of = {(r["image_id"], r["hand_idx"]): r["source"]
                 for r in read_csv(ROOT / "data/landmarks_norm.csv")}
    sources = np.array([source_of[key] for key in zip(data["image_id"], data["hand_idx"])])
    rows = np.arange(len(data["y"]))
    if limit is not None and limit < len(rows):
        rows = np.sort(np.random.default_rng(seed).choice(rows, size=limit, replace=False))
    return {"X": data["X"]["ux"][rows], "y": data["y"][rows], "groups": data["groups"][rows],
            "source": sources[rows]}


def out_of_fold_probabilities(make_model, hands: dict) -> tuple[np.ndarray, list[str], float, int]:
    """Probabilities for every hand from a model that never saw that person.

    Returns (probabilities, class order, ms for one predict_proba call on a single hand,
    number of hands where `predict` disagrees with the argmax of `predict_proba`).
    """
    X, y, groups = hands["X"], hands["y"], hands["groups"]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    probabilities = None
    classes = None
    disagreements = 0
    for train, test in folds.split(X, y, groups):
        model = Pipeline([("scale", StandardScaler()), ("clf", make_model())])
        with warnings.catch_warnings():
            # SVC(probability=True) is deprecated in scikit-learn 1.9; we measure it on
            # purpose, because it is still the best-calibrated option (see the doc).
            warnings.simplefilter("ignore", FutureWarning)
            model.fit(X[train], y[train])
        if probabilities is None:
            classes = list(model.classes_)
            probabilities = np.zeros((len(y), len(classes)))
        probabilities[test] = model.predict_proba(X[test])
        argmax_labels = np.array(classes)[probabilities[test].argmax(axis=1)]
        disagreements += int((model.predict(X[test]) != argmax_labels).sum())
    single_hand = X[test][:1]
    start = time.perf_counter()
    for _ in range(100):
        model.predict_proba(single_hand)
    single_ms = (time.perf_counter() - start) / 100 * 1000
    return probabilities, classes, single_ms, disagreements


def calibration_error(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Expected calibration error: average gap between confidence and accuracy, per bin."""
    edges = np.linspace(0, 1, CALIBRATION_BINS + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            gap = abs(correct[in_bin].mean() - confidence[in_bin].mean())
            error += in_bin.mean() * gap
    return error


def confidence_row(name: str, probabilities: np.ndarray, classes: list[str], y: np.ndarray,
                   single_ms: float, disagreements: int) -> dict:
    """One row of the 'where the confidence comes from' table."""
    predicted = np.array(classes)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    correct = predicted == y
    true_class_probability = probabilities[np.arange(len(y)), [classes.index(c) for c in y]]
    log_loss = -np.log(np.clip(true_class_probability, 1e-12, 1)).mean()
    return {"model": name, "accuracy": round(correct.mean(), 4),
            "ece": round(calibration_error(confidence, correct), 4),
            "log_loss": round(log_loss, 3), "single_hand_ms": round(single_ms, 2),
            "predict_vs_argmax_disagree": disagreements}


def threshold_rows(name: str, probabilities: np.ndarray, classes: list[str], y: np.ndarray,
                   source: np.ndarray) -> list[dict]:
    """What each threshold keeps: right gestures, wrong gestures, and no_gesture hands that fire.

    no_gesture hands come in two kinds, reported separately: idle second hands of gesture
    images (source idle_hand) and the HaGRID no_gesture class (source class).
    """
    predicted = np.array(classes)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    is_gesture = y != NO_GESTURE
    is_idle = source == "idle_hand"
    is_no_gesture_class = (y == NO_GESTURE) & (source == "class")
    predicts_gesture = predicted != NO_GESTURE
    rows = []
    for threshold in THRESHOLDS:
        accepted = confidence >= threshold
        right = is_gesture & (predicted == y) & accepted
        wrong = is_gesture & (predicted != y) & predicts_gesture & accepted
        idle_fires = is_idle & predicts_gesture & accepted
        no_gesture_class_fires = is_no_gesture_class & predicts_gesture & accepted
        rows.append({"model": name, "threshold": threshold,
                     "gesture_right_accepted": round(right.sum() / is_gesture.sum(), 4),
                     "gesture_wrong_accepted": round(wrong.sum() / is_gesture.sum(), 4),
                     "idle_fires": round(idle_fires.sum() / is_idle.sum(), 4),
                     "no_gesture_class_fires":
                         round(no_gesture_class_fires.sum() / is_no_gesture_class.sum(), 4)})
    return rows


def cue_shares(pairs_values, gesturing_wins) -> tuple[float, float]:
    """Share of (gesturing, idle) value pairs where the cue picks the gesturing hand, and
    share of ties, where the cue cannot choose (pick_hand then takes the first hand)."""
    wins = sum(1 for g, i in pairs_values if gesturing_wins(g, i))
    ties = sum(1 for g, i in pairs_values if g == i)
    return round(wins / len(pairs_values), 3), round(ties / len(pairs_values), 3)


def hand_cue_rows() -> list[dict]:
    """How often a simple cue picks the gesturing hand over the idle hand of the same image."""
    palm_size = {(r["image_id"], r["hand_idx"]): float(r["palm_size"])
                 for r in read_csv(ROOT / "data/landmarks_norm.csv")}
    hands_by_image = defaultdict(list)
    for row in read_csv(ROOT / "data/landmarks_raw.csv"):
        if row["source"] in ("class", "idle_hand") and row["y0"] != "":
            hands_by_image[row["image_id"]].append(row)
    pairs = []
    for hands in hands_by_image.values():
        gesturing = [h for h in hands if h["source"] == "class" and h["label"] != NO_GESTURE]
        idle = [h for h in hands if h["source"] == "idle_hand"]
        pairs += [(g, i) for g in gesturing for i in idle]

    def size(hand):
        return palm_size[(hand["image_id"], hand["hand_idx"])]

    def lower_is_better(g, i):
        return g < i

    def higher_is_better(g, i):
        return g > i

    cues = [
        ("wrist (landmark 0) higher", lambda hand: float(hand["y0"]), lower_is_better),
        ("middle-finger MCP (landmark 9) higher", lambda hand: float(hand["y9"]), lower_is_better),
        ("larger palm size", size, higher_is_better),
        ("higher MediaPipe hand score", lambda hand: float(hand["hand_score"]), higher_is_better),
    ]
    rows = []
    for cue_name, value_of, gesturing_wins in cues:
        pairs_values = [(value_of(g), value_of(i)) for g, i in pairs]
        wins, ties = cue_shares(pairs_values, gesturing_wins)
        rows.append({"cue": cue_name, "pairs": len(pairs), "picks_gesturing_hand": wins,
                     "ties": ties})
    return rows


def print_table(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    print("  " + " | ".join(rows[0]))
    for row in rows:
        print("  " + " | ".join(str(value) for value in row.values()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None,
                        help="use a random subset of this many hands (quick check)")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    hands = load_hands(args.limit)
    print(f"{len(hands['y'])} hands: {(hands['y'] != NO_GESTURE).sum()} gesture, "
          f"{(hands['source'] == 'idle_hand').sum()} idle, "
          f"{((hands['y'] == NO_GESTURE) & (hands['source'] == 'class')).sum()} no_gesture class")
    confidence_table, threshold_table = [], []
    for name, make_model in MODELS.items():
        probabilities, classes, single_ms, disagreements = out_of_fold_probabilities(make_model,
                                                                                     hands)
        confidence_table.append(confidence_row(name, probabilities, classes, hands["y"],
                                               single_ms, disagreements))
        threshold_table += threshold_rows(name, probabilities, classes, hands["y"], hands["source"])
    cue_table = hand_cue_rows()

    print_table("Where the confidence comes from", confidence_table)
    print_table("What a threshold buys", threshold_table)
    print_table("Which hand to listen to", cue_table)
    write_csv(args.out / "task15_confidence.csv", confidence_table)
    write_csv(args.out / "task15_thresholds.csv", threshold_table)
    write_csv(args.out / "task15_hand_cues.csv", cue_table)
    print(f"\nTables in {args.out}")


if __name__ == "__main__":
    main()
