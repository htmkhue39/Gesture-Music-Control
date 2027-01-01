"""Task 16: the static-gesture model used live.

One detected hand becomes a Prediction(label, confidence) in three steps:

1. `hand_to_pixels`: MediaPipe gives x, y in 0..1 of the image; the training table
   (`scripts/extract_landmarks.py`) stores pixels, so we do the same.
2. `hand_features`: normalize the hand exactly like the training data (task 9, not
   rotated) and keep x, y of the 21 points: the 42 `ux` features of tasks 11-12.
3. `GestureClassifier.predict`: RBF SVM, label = most likely class, confidence = its
   probability.

The model is trained once with `scripts/train_final_model.py` and saved to
`models/gesture_svm.joblib`.
"""
from __future__ import annotations

import warnings
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.classify import CLASSES, UX_COLS
from src.decision import Prediction
from src.landmarks import Hand
from src.normalize import normalize_hand

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "gesture_svm.joblib"

# Hyperparameters chosen in tasks 11-12 (RBF SVM on ux).
SVM_C = 10
SVM_GAMMA = "scale"


def hand_to_pixels(hand: Hand, width: int, height: int) -> np.ndarray:
    """MediaPipe landmarks (0..1 of the image) -> pixels, as in the training table.

    z is scaled by the width, like `scripts/extract_landmarks.py` does.
    """
    landmarks = hand.landmarks.astype(np.float64)
    pixels = landmarks.copy()
    pixels[:, 0] = landmarks[:, 0] * width
    pixels[:, 1] = landmarks[:, 1] * height
    pixels[:, 2] = landmarks[:, 2] * width
    return pixels


def hand_features(landmarks_px: np.ndarray, handedness: str | None) -> np.ndarray:
    """The 42 `ux` features of one hand, in the order of `src.classify.UX_COLS`.

    landmarks_px: (21, 3) in pixels. Left hands are mirrored to right hands, as in
    training. Raises ValueError for a degenerate hand (palm size zero).
    """
    upright, _ = normalize_hand(landmarks_px, handedness, rotate=False)
    return upright[:, :2].reshape(-1)          # x0, y0, x1, y1, ... like UX_COLS


def train_model(X: np.ndarray, y: np.ndarray) -> Pipeline:
    """Fit the scaler + RBF SVM pipeline (same steps as `src.classify`)."""
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=SVM_C, gamma=SVM_GAMMA, probability=True,
                    cache_size=1000, random_state=0)),
    ])
    with _quiet_probability_warning():
        pipeline.fit(X, y)
    return pipeline


class GestureClassifier:
    """A trained pipeline plus the checks that keep live features and model in step."""

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.classes = [str(c) for c in pipeline.classes_]

    def probabilities(self, features: np.ndarray) -> dict[str, float]:
        """{class: probability} for one hand, in the order of `self.classes`."""
        features = np.asarray(features, dtype=np.float64)
        if features.shape != (len(UX_COLS),):
            raise ValueError(f"expected {len(UX_COLS)} features, got shape {features.shape}")
        with _quiet_probability_warning():
            values = self.pipeline.predict_proba(features[None])[0]
        return {label: float(p) for label, p in zip(self.classes, values)}

    def predict(self, features: np.ndarray) -> Prediction:
        """Label = class with the highest probability, confidence = that probability."""
        return best_prediction(self.probabilities(features))

    def save(self, path: Path) -> None:
        """Save the pipeline with the class list and feature names it was trained on."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "classes": self.classes,
                     "feature_names": list(UX_COLS)}, path)

    @classmethod
    def load(cls, path: Path, expected_classes=CLASSES) -> "GestureClassifier":
        """Load a saved model; refuse one trained on other features or classes."""
        saved = joblib.load(Path(path))
        if list(saved["feature_names"]) != list(UX_COLS):
            raise ValueError(f"{path}: feature_names do not match the ux features; "
                             "retrain with python scripts/train_final_model.py")
        if sorted(saved["classes"]) != sorted(expected_classes):
            raise ValueError(f"{path}: classes {saved['classes']} do not match "
                             f"{list(expected_classes)}; retrain with "
                             "python scripts/train_final_model.py")
        classifier = cls(saved["pipeline"])
        # The lists above are only notes saved next to the pipeline: check the pipeline itself.
        if classifier.pipeline.n_features_in_ != len(UX_COLS):
            raise ValueError(f"{path}: the pipeline expects {classifier.pipeline.n_features_in_} "
                             f"features, not {len(UX_COLS)}; retrain with "
                             "python scripts/train_final_model.py")
        if sorted(classifier.classes) != sorted(expected_classes):
            raise ValueError(f"{path}: the pipeline classes {classifier.classes} do not match "
                             f"{list(expected_classes)}; retrain with "
                             "python scripts/train_final_model.py")
        return classifier


def best_prediction(probabilities: dict[str, float]) -> Prediction:
    """The most likely class and its probability; no class at all gives Prediction(None, 0).

    We never call `pipeline.predict`: with probability=True it can disagree with
    `predict_proba` (task 15 docs, Sec. 1), and then label and confidence would not match.
    """
    if not probabilities:
        return Prediction(None, 0.0)
    label = max(probabilities, key=probabilities.get)
    return Prediction(label, probabilities[label])


@contextmanager
def _quiet_probability_warning():
    """Hide scikit-learn 1.9's FutureWarning about SVC(probability=True).

    We use it on purpose: it gives the best-calibrated confidence (task 15 docs, Sec. 1).
    It still works in the pinned scikit-learn 1.9.1.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        yield
