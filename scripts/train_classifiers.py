from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.classify import (FEATURE_SETS, TASK11_MODELS, TASK12_MODELS, TASK17_MODELS, confusion,
                          evaluate, load_dataset, most_common_params, per_class)

ROOT = Path(__file__).resolve().parents[1]
ALL_MODELS = TASK11_MODELS + TASK12_MODELS + TASK17_MODELS
LABEL = {"knn": "k-NN", "naive_bayes": "Naive Bayes", "decision_tree": "Decision tree",
         "random_forest": "Random forest", "svm_linear": "SVM linear", "svm_rbf": "SVM RBF",
         "gradient_boosting": "Gradient boosting", "mlp": "Neural network"}
INK, MUTED = "#1f2328", "#59636e"


def plot_confusions(cms: dict, classes: list[str], feats: str, accs: dict, path: Path) -> None:
    models = [m for m in ALL_MODELS if m in cms]
    cols = min(4, len(models))
    rows = (len(models) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows), squeeze=False)
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    for ax, m in zip(axes.flat, models):
        cm = cms[m].astype(float)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j]:
                    ax.text(j, i, f"{norm[i, j]:.2f}".lstrip("0") if norm[i, j] < 1 else "1",
                            ha="center", va="center", fontsize=7.5,
                            color="white" if norm[i, j] > 0.6 else INK)
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8, color=MUTED)
        ax.set_yticks(range(len(classes)), classes, fontsize=8, color=MUTED)
        ax.set_title(f"{LABEL[m]}  (accuracy {accs[m]:.3f})", fontsize=10, color=INK)
        ax.set_xlabel("predicted", fontsize=8, color=MUTED)
        ax.set_ylabel("true", fontsize=8, color=MUTED)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(f"Confusion matrices, feature set '{feats}' (row-normalized = recall)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy_grid(summary: list[dict], path: Path) -> None:
    models = [m for m in ALL_MODELS if any(r["model"] == m for r in summary)]
    feats = [f for f in FEATURE_SETS if any(r["features"] == f for r in summary)]
    grid = np.full((len(models), len(feats)), np.nan)
    for r in summary:
        grid[models.index(r["model"]), feats.index(r["features"])] = r["accuracy_mean"]
    lo = np.nanmin(grid)
    fig, ax = plt.subplots(figsize=(1.6 * len(feats) + 2.2, 0.55 * len(models) + 1.4))
    ax.imshow(grid, cmap="Blues", vmin=lo - 0.15, vmax=1.0, aspect="auto")
    best = np.nanmax(grid)
    for i in range(len(models)):
        for j in range(len(feats)):
            v = grid[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                        fontweight="bold" if v == best else "normal",
                        color="white" if (v - lo + 0.15) / (1.15 - lo) > 0.75 else INK)
    ax.set_xticks(range(len(feats)), feats, fontsize=9, color=MUTED)
    ax.set_yticks(range(len(models)), [LABEL[m] for m in models], fontsize=9, color=MUTED)
    ax.set_title("Accuracy, 5-fold CV split by person", fontsize=10, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tasks 11, 12 and 17: compare classifiers on landmark features.")
    ap.add_argument("--norm", type=Path, default=ROOT / "data" / "landmarks_norm.csv")
    ap.add_argument("--dist", type=Path, default=ROOT / "data" / "features_dist.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--predictions", type=Path, default=ROOT / "data" / "predictions_task11-12.csv")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--features", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS))
    ap.add_argument("--sources", nargs="+", default=["class", "idle_hand"],
                    help="sources to use (HaGRID = class idle_hand; add ipn for IPN no_gesture)")
    ap.add_argument("--outer", type=int, default=5)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="a random subset of N hands (testing)")
    args = ap.parse_args(argv)

    for p in (args.norm, args.dist):
        if not p.exists():
            sys.exit(f"{p} not found. Run normalize_landmarks.py and make_distance_features.py first.")
    data = load_dataset(args.norm, args.dist, sources=set(args.sources))
    idx = np.arange(len(data["y"]))
    if args.limit:
        idx = np.sort(np.random.default_rng(args.seed).permutation(idx)[:args.limit])
    y, groups, classes = data["y"][idx], data["groups"][idx], data["classes"]
    image_id = [data["image_id"][i] for i in idx]
    hand_idx = [data["hand_idx"][i] for i in idx]
    print(f"{len(y)} hands, {len(set(groups))} people, classes {classes}")
    args.out.mkdir(parents=True, exist_ok=True)

    summary, classes_rows, pred_rows = [], [], []
    for feats in args.features:
        X = data["X"][feats][idx]
        cms, accs = {}, {}
        for m in args.models:
            t0 = time.time()
            r = evaluate(X, y, groups, m, args.outer, args.inner, args.seed, args.jobs)
            cms[m], accs[m] = confusion(y, r["pred"], classes), float(r["acc"].mean())
            pc = per_class(y, r["pred"], classes)
            summary.append({
                "task": 11 if m in TASK11_MODELS else 12 if m in TASK12_MODELS else 17, "model": m, "features": feats,
                "n_features": X.shape[1], "accuracy_mean": round(float(r["acc"].mean()), 4),
                "accuracy_std": round(float(r["acc"].std()), 4),
                "macro_f1_mean": round(float(r["f1"].mean()), 4),
                "macro_precision": round(float(np.mean([c["precision"] for c in pc])), 4),
                "macro_recall": round(float(np.mean([c["recall"] for c in pc])), 4),
                "fit_seconds": round(r["fit_s"], 2), "predict_us_per_hand": round(r["predict_us"], 2),
                "best_params": most_common_params(r["params"])})
            classes_rows += [{"model": m, "features": feats, **c} for c in pc]
            pred_rows += [{"image_id": image_id[i], "hand_idx": hand_idx[i],
                           "user_id": groups[i], "label": y[i], "features": feats, "model": m,
                           "pred": r["pred"][i], "fold": int(r["fold"][i])} for i in range(len(y))]
            s = summary[-1]
            print(f"  {feats:<9}{LABEL[m]:<15} acc {s['accuracy_mean']:.3f} ± {s['accuracy_std']:.3f}  "
                  f"macro F1 {s['macro_f1_mean']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        plot_confusions(cms, classes, feats, accs, args.out / f"confusion_{feats}.png")
        with open(args.out / f"confusion_{feats}.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["model", "true"] + classes)
            for m, cm in cms.items():
                for c, row in zip(classes, cm):
                    wr.writerow([m, c] + [int(v) for v in row])
        write_csv(args.out / "summary.csv", summary)
        write_csv(args.out / "per_class.csv", classes_rows)

    plot_accuracy_grid(summary, args.out / "accuracy_grid.png")
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.predictions, pred_rows)
    best = max(summary, key=lambda r: r["accuracy_mean"])
    print(f"\nBest: {LABEL[best['model']]} on '{best['features']}', accuracy {best['accuracy_mean']:.3f}")
    print(f"Tables and figures in {args.out}, predictions in {args.predictions}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
