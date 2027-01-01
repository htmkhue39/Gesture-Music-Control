"""Tests for the live gesture model (task 16)."""
import csv
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.classify import UX_COLS
from src.decision import Prediction
from src.gesture_model import (GestureClassifier, best_prediction, hand_features, hand_to_pixels,
                               train_model)
from src.landmarks import Hand
from src.normalize import LM_COLS

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "landmarks_raw.csv"
NORM_CSV = ROOT / "data" / "landmarks_norm.csv"


def synthetic_hand() -> np.ndarray:
    """A hand-like (21, 3) array in pixels: points spread upwards from the wrist."""
    angles = np.linspace(-0.6, 0.6, 21)
    radii = np.linspace(0.0, 120.0, 21)
    x = 300 + radii * np.sin(angles)
    y = 400 - radii * np.cos(angles)
    z = np.linspace(0.0, -10.0, 21)
    return np.column_stack([x, y, z])


def three_class_data():
    """30 samples around each of three points in the 42-number feature space."""
    rng = np.random.default_rng(0)
    centres = {"palm": 0.0, "like": 3.0, "call": -3.0}
    X, y = [], []
    for label, centre in centres.items():
        X.append(centre + rng.normal(0, 0.3, size=(30, 42)))
        y += [label] * 30
    return np.vstack(X), np.array(y)


def test_hand_features_match_training_table():
    if not RAW_CSV.exists() or not NORM_CSV.exists():
        pytest.skip("needs data/landmarks_raw.csv and data/landmarks_norm.csv")
    with open(NORM_CSV, newline="", encoding="utf-8") as f:
        norm_rows = {(r["image_id"], r["hand_idx"]): r for r in csv.DictReader(f)}
    checked = 0
    with open(RAW_CSV, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            key = (raw["image_id"], raw["hand_idx"])
            if raw["source"] != "class" or key not in norm_rows:
                continue
            landmarks = np.array([float(raw[c]) for c in LM_COLS]).reshape(21, 3)
            expected = np.array([float(norm_rows[key][c]) for c in UX_COLS])
            np.testing.assert_allclose(hand_features(landmarks, raw["handedness"]), expected,
                                       atol=1e-4)
            checked += 1
            if checked == 20:
                break
    assert checked == 20


def test_hand_features_shape_and_mirror():
    right = synthetic_hand()
    left = right.copy()
    left[:, 0] = 1000 - left[:, 0]
    features = hand_features(right, "Right")
    assert features.shape == (42,)
    np.testing.assert_allclose(hand_features(left, "Left"), features, atol=1e-9)


def test_hand_to_pixels():
    points = np.tile(np.array([0.5, 0.25, 0.1], dtype=np.float32), (21, 1))
    hand = Hand(landmarks=points, world=points.copy(), handedness="Right", score=0.9)
    np.testing.assert_allclose(hand_to_pixels(hand, 640, 480)[0], [320, 120, 64], atol=1e-4)


def test_predict_returns_argmax_of_proba():
    X, y = three_class_data()
    classifier = GestureClassifier(train_model(X, y))
    sample = X[35]
    proba = classifier.pipeline.predict_proba(sample[None])[0]
    prediction = classifier.predict(sample)
    assert isinstance(prediction, Prediction)
    assert prediction.label == classifier.classes[int(np.argmax(proba))]
    assert prediction.confidence == pytest.approx(float(proba.max()))


def test_save_load_round_trip(tmp_path):
    X, y = three_class_data()
    classifier = GestureClassifier(train_model(X, y))
    path = tmp_path / "model.joblib"
    classifier.save(path)
    loaded = GestureClassifier.load(path, expected_classes=classifier.classes)
    for sample in X[::10]:
        assert loaded.predict(sample) == classifier.predict(sample)


@pytest.mark.parametrize("field, value", [("feature_names", ["a"] * 42),
                                          ("classes", ["palm", "like"])])
def test_load_rejects_mismatched_file(tmp_path, field, value):
    X, y = three_class_data()
    classifier = GestureClassifier(train_model(X, y))
    path = tmp_path / "model.joblib"
    classifier.save(path)
    saved = joblib.load(path)
    saved[field] = value
    joblib.dump(saved, path)
    with pytest.raises(ValueError, match=field):
        GestureClassifier.load(path, expected_classes=classifier.classes)


@pytest.mark.parametrize("columns, labels, message", [
    (slice(0, 40), None, "40 features"),                 # pipeline trained on other features
    (slice(None), {"like": "call"}, "pipeline classes"),  # pipeline trained on other classes
])
def test_load_rejects_pipeline_that_does_not_match_its_metadata(tmp_path, columns, labels, message):
    X, y = three_class_data()
    classifier = GestureClassifier(train_model(X, y))
    other_y = np.array([(labels or {}).get(label, label) for label in y])
    path = tmp_path / "model.joblib"
    classifier.save(path)
    saved = joblib.load(path)
    saved["pipeline"] = train_model(X[:, columns], other_y)
    joblib.dump(saved, path)
    with pytest.raises(ValueError, match=message):
        GestureClassifier.load(path, expected_classes=classifier.classes)


def test_predict_rejects_wrong_shape():
    X, y = three_class_data()
    classifier = GestureClassifier(train_model(X, y))
    with pytest.raises(ValueError):
        classifier.predict(np.zeros(40))


def test_probabilities_match_predict():
    X, y = three_class_data()
    classifier = GestureClassifier(train_model(X, y))
    sample = X[35]
    probabilities = classifier.probabilities(sample)
    assert list(probabilities) == classifier.classes
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert classifier.predict(sample) == best_prediction(probabilities)


def test_best_prediction():
    assert best_prediction({"palm": 0.2, "like": 0.7, "call": 0.1}) == Prediction("like", 0.7)
    assert best_prediction({}) == Prediction(None, 0.0)
