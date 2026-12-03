"""Fingertip-distance feature table from the normalized landmarks (task 10).

Usage (venv activated, repo root):
    python scripts/make_distance_features.py
    python scripts/make_distance_features.py --in data/landmarks_norm.csv --out data/features_dist.csv --dims 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import FEATURE_NAMES, features_csv

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fingertip distances (palm-size units), one row per hand.")
    ap.add_argument("--in", dest="src", type=Path, default=ROOT / "data" / "landmarks_norm.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "features_dist.csv")
    ap.add_argument("--dims", type=int, choices=(2, 3), default=2, help="2 = x, y (default); 3 = with z")
    args = ap.parse_args(argv)
    if not args.src.exists():
        sys.exit(f"{args.src} not found. Run scripts/normalize_landmarks.py first.")
    n = features_csv(args.src, args.out, dims=args.dims)
    print(f"{n} hands x {len(FEATURE_NAMES)} features written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
