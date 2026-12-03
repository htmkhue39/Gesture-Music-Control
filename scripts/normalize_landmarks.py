"""Normalize the raw landmark CSV from extract_landmarks.py (task 9).

Usage (venv activated, repo root):
    python scripts/normalize_landmarks.py
    python scripts/normalize_landmarks.py --in data/landmarks_raw.csv --out data/landmarks_norm.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.normalize import normalize_csv

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Wrist-centred, palm-scaled landmarks, unrotated (ux..) and rotated (nx..).")
    ap.add_argument("--in", dest="src", type=Path, default=ROOT / "data" / "landmarks_raw.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "landmarks_norm.csv")
    ap.add_argument("--no-mirror", action="store_true", help="do not flip left hands to right hands")
    args = ap.parse_args(argv)
    if not args.src.exists():
        sys.exit(f"{args.src} not found. Run scripts/extract_landmarks.py first.")
    n_in, n_out = normalize_csv(args.src, args.out, mirror_left=not args.no_mirror)
    print(f"{n_in} rows read, {n_out} hands written to {args.out} "
          f"({n_in - n_out} without a hand dropped).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
