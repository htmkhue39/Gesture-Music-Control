# Task 17: Extra classifiers (gradient boosting and a small neural network)

> Try gradient boosting and a small neural network on the same features. End: two more rows in the comparison table.

Code: `src/classify.py` (`TASK17_MODELS`), `scripts/train_classifiers.py`. Tests: `tests/test_classify.py`.
Same data, feature sets and nested cross-validation as tasks 11 and 12 (`docs/task11-12-classifiers.md`, Sec. 2):
10,111 HaGRID hands from 7,541 people, 6 classes, 5 outer folds split by person, hyperparameters chosen in 3 inner folds.

```bash
python scripts/train_classifiers.py --models gradient_boosting mlp --limit 1500   # quick test
python scripts/train_classifiers.py                                              # all 8 models x 4 feature sets (~50 min)
```

The full run rewrites `results/summary.csv`, `per_class.csv`, `confusion_<set>.png/.csv` and `accuracy_grid.png`
with all eight models. The six models of tasks 11 and 12 give exactly the same accuracies as before (same seeds).

## 1. Models and grids

| Model | scikit-learn | Fixed | Grid |
| --- | --- | --- | --- |
| Gradient boosting | `HistGradientBoostingClassifier` | 300 boosting rounds, no early stopping | learning rate ∈ {0.05, 0.1}, max leaves per tree ∈ {15, 31} |
| Neural network | `MLPClassifier` | ReLU, Adam, at most 300 epochs, stops when the training loss stops falling | hidden layers ∈ {(64), (128, 64)}, L2 penalty α ∈ {1e-4, 1e-2} |

Like all other models, the inputs are standardized inside the pipeline, fitted on the training folds only.

**Why the network has no early stopping.** scikit-learn's early stopping holds out a random 10 % of the training rows. That
split is not by person, and on small data it is very noisy: in the unit test (150 hands) it stopped training after a few epochs,
and fold accuracies dropped to 0.13–0.93. Stopping on the training loss, with the L2 penalty from the grid against overfitting,
gives stable results.

## 2. Results

### 2.1 Accuracy (mean ± std over 5 folds), all eight models

| Model | `ux` | `nx` | `nx_angle` | `geom` |
| --- | --- | --- | --- | --- |
| k-NN | 0.957 ± 0.002 | 0.949 ± 0.004 | 0.953 ± 0.003 | 0.950 ± 0.003 |
| Naive Bayes | 0.910 ± 0.002 | 0.916 ± 0.005 | 0.919 ± 0.005 | 0.894 ± 0.006 |
| Decision tree | 0.944 ± 0.005 | 0.936 ± 0.004 | 0.941 ± 0.006 | 0.924 ± 0.003 |
| Random forest | 0.957 ± 0.002 | 0.952 ± 0.003 | 0.955 ± 0.003 | 0.952 ± 0.002 |
| Linear SVM | 0.957 ± 0.003 | 0.944 ± 0.002 | 0.951 ± 0.004 | 0.949 ± 0.002 |
| **RBF SVM** | **0.961 ± 0.002** | **0.955 ± 0.002** | **0.961 ± 0.001** | **0.959 ± 0.001** |
| **Gradient boosting (new)** | 0.960 ± 0.002 | 0.954 ± 0.003 | 0.959 ± 0.002 | 0.957 ± 0.002 |
| **Neural network (new)** | 0.960 ± 0.002 | 0.953 ± 0.003 | 0.960 ± 0.001 | 0.951 ± 0.003 |

Chosen hyperparameters (most common over the 5 outer folds, `results/summary.csv`):

- Gradient boosting: learning rate 0.05–0.1 and 15–31 leaves. No setting won in most folds, so the results are not sensitive to these values.
- Neural network: one hidden layer of 64 units with α = 0.01 in 3–5 of 5 folds on every feature set. The bigger network did not help.

### 2.2 Per class on `ux`

| Class | RBF SVM recall | Gradient boosting recall | Neural network recall |
| --- | --- | --- | --- |
| palm | 0.995 | 0.993 | 0.993 |
| like | 0.974 | 0.972 | 0.974 |
| dislike | 0.983 | 0.982 | 0.984 |
| peace | 0.992 | 0.993 | 0.991 |
| call | 0.976 | 0.969 | 0.969 |
| no_gesture | 0.903 | 0.905 | 0.902 |

Precision, F1 and the other feature sets: `results/per_class.csv`. Confusion matrices: `results/confusion_<set>.png`.

The errors are the same as for the RBF SVM (task 11–12, Sec. 4):

- **no_gesture** is the weak class. The idle second hands are recalled at 0.813 (RBF SVM), 0.818 (gradient boosting) and 0.813 (network), the no_gesture class images at 0.98.
  Most of these errors come from wrong landmarks, not from the classifiers: see the correction in `docs/task11-12-classifiers.md`, Sec. 4.
- **Like vs dislike** on `ux` is never swapped by any of the three (2,888 hands).
  On `geom` it is 13 times for gradient boosting and 13 for the network, against 15 for the RBF SVM.

### 2.3 Timing on `ux` (one outer fold, ~8,000 training hands, laptop CPU)

| Model | Fit, with grid search | Predict, per hand (batch) |
| --- | --- | --- |
| RBF SVM | 7 s | 135 µs |
| Gradient boosting | 63 s | 51 µs |
| Neural network | 35 s | 1.2 µs |

This run shared the CPU with the clip extraction of task 13, so the fit times are higher than in task 11–12, Sec. 3.3.
All three predict far faster than one 30 fps frame (33 ms).

## 3. Findings

1. **Neither new model beats the RBF SVM.** Both reach 0.960 on `ux`, 0.1 points below it. That gap is smaller than one standard deviation over the folds,
   so the three models are equally good on this data. The ranking of the feature sets does not change: unrotated `ux` or `nx_angle` is best.
2. **The limit is the data, not the model.** Five very different models (k-NN, random forest, linear and RBF SVM, boosting, network)
   all land at 0.957–0.961 on `ux` and make the same mistakes. Most errors are idle second hands that look like a gesture (task 11–12, Sec. 4, point 5).
   A more powerful classifier cannot fix a label that is ambiguous in the landmarks.
3. **The small network is the cheapest to run.** It predicts in about 1 µs per hand, about 100 times faster than the RBF SVM, at the same accuracy.
   Gradient boosting fits slowest and brings no gain.

**For task 16:** the RBF SVM on `ux` stays the main choice. The neural network on `ux` is an equal alternative if prediction time matters in the live demo.

## 4. Limitations

- The grids are small (4 settings each) to keep the full run under an hour.
- Only one network shape family (1–2 dense layers) is tried. A network on the landmark sequences (time) is outside this task.
- Fit times were measured on a busy CPU (Sec. 2.3).

## 5. References

- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017 (the histogram method behind `HistGradientBoostingClassifier`).
- Kingma, D. P. & Ba, J. (2015). *Adam: A Method for Stochastic Optimization*. ICLR 2015.
- `docs/task11-12-classifiers.md` (setup, the other six models).
