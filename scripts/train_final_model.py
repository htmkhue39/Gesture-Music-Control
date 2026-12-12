"""Task 16: train the final gesture model on all HaGRID hands and save it.

    python scripts/train_final_model.py        # -> models/gesture_svm.joblib (a few seconds)

The model (RBF SVM on the ux features, C = 10, gamma = scale) was chosen in tasks 11-12,
where its accuracy on people not seen in training was measured (0.96). Here it is trained
once on every hand, so this script only prints the training accuracy as a sanity check.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classify import load_dataset
from src.gesture_model import DEFAULT_MODEL_PATH, GestureClassifier, train_model

HAGRID_SOURCES = ["class", "idle_hand"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and save the live gesture model.")
    parser.add_argument("--norm", type=Path, default=ROOT / "data" / "landmarks_norm.csv")
    parser.add_argument("--dist", type=Path, default=ROOT / "data" / "features_dist.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args(argv)

    if not args.norm.exists():
        print(f"{args.norm} not found. Run the data steps in the README first.")
        return 1
    data = load_dataset(args.norm, args.dist, sources=HAGRID_SOURCES)
    X, y = data["X"]["ux"], data["y"]
    print(f"{len(y)} hands, {len(data['classes'])} classes:")
    for label, count in sorted(Counter(y).items()):
        print(f"  {label:<12}{count:>6}")

    classifier = GestureClassifier(train_model(X, y))
    correct = sum(classifier.predict(x).label == label for x, label in zip(X, y))
    print(f"training accuracy {correct / len(y):.3f} (on the training hands, a sanity check only)")

    classifier.save(args.out)
    print(f"saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
