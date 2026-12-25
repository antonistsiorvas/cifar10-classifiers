# Assignment 2: Support Vector Machine on CIFAR-10

Due: 28 December 2026, 23:59

Train a Support Vector Machine, written from scratch in NumPy (SMO, one-vs-one), on all 10
CIFAR-10 classes and compare it with 1-NN, 3-NN and Nearest Class Centroid from
[the interim assignment](../interim/) and with an MLP with one hidden layer trained with the
hinge loss.

## Structure

| File | Contents |
|---|---|
| [`svm.py`](svm.py) | The SVM: kernels (linear, polynomial, RBF), SMO for two classes, one-vs-one for many classes |
| [`data.py`](data.py) | Load CIFAR-10, train/validation split, stratified subsets |
| [`mlp.py`](mlp.py) | The `MLP` (one hidden layer) and the multi-class hinge loss |
| [`train.py`](train.py) | Training and evaluation of one run (SVM pair by pair, MLP), saving the results |
| [`experiments.py`](experiments.py) | Experiments E1–E6 and the command line (the only entry point) |
| [`figures.py`](figures.py) | The figures: from the saved results, plus the decision boundaries of small 2D SVMs |
| [`colab_experiments.ipynb`](colab_experiments.ipynb) | Runs the experiments on Google Colab (see [Running on Colab](#running-on-colab)) |
| `results/` | Output of the experiments (see [Outputs](#outputs)) |

## Setup

- **Data:** the official 50,000 / 10,000 split. The 50,000 training images are split
  (stratified, seed 42) into **45,000 train / 5,000 validation**, with exactly the same indices
  as in [assignment 1](../assignment-1/). Settings are chosen on validation only; the accuracy on
  the 10,000 test images is reported for every run of E2–E6 but never used to choose.
- **Features:** the raw pixels / 255 (3,072 features, float32). No PCA: the E1 timing shows
  that training is fast enough on the raw pixels.
- **gamma0** = 1 / (n_features × variance of the training features) = 5.140e-03, the
  `gamma="scale"` of scikit-learn. All RBF and polynomial gammas are multiples of it.
- **SVM:** SMO with tol 1e-3 and at most 200,000 iterations per pair; 45 one-vs-one pairs,
  votes with ties broken by the sum of f(x). The SVM runs on the CPU.
- **Convergence:** after every pair, the SMO stopping value max F[j] − min F[i] (the KKT gap)
  is computed again from the trained pair. A pair counts as converged if it is below 2 × tol
  (the factor 2 allows for float32 rounding; E1 has 1.0014e-3). A run is converged only if
  all 45 pairs are.
- **MLP:** exactly the settings of E1 in assignment 1 (ReLU, Adam lr 1e-3, batch 128, at most
  50 epochs, early stopping on the validation loss with patience 8, seed 42, same initial
  weights), only with our multi-class hinge loss (`hinge_loss`) instead of cross-entropy.
  The best width is trained once more with weight decay 5e-4. The MLP runs on the GPU.

## Run

From the repo root:

```bash
python assignment-2/experiments.py --exp E1       # one experiment
python assignment-2/experiments.py --exp E2 E3    # several
python assignment-2/experiments.py --exp all      # everything, in order E1-E6
python assignment-2/experiments.py --exp all --smoke   # quick test, into results_smoke/
python assignment-2/experiments.py --exp E2 --subset 10000  # E2-E4 on a 10,000-image subset
python assignment-2/figures.py                    # figures into results/figures/
python assignment-2/figures.py --boundaries       # only the decision boundaries (no results needed)
```

`--smoke` uses 2,000 training images (1,000 for E2–E4) and 2 MLP epochs, and writes to
`results_smoke/` (gitignored).

Runs whose `metrics.json` exists are skipped. An SVM saves every class pair as soon as it is
trained, so an interrupted run continues from its last finished pair; its training time is the
sum of the saved times of all 45 pairs. To rerun a run, delete its folder in `results/runs/`
and its row in `results/summary.csv`.

## Running on Colab

[`colab_experiments.ipynb`](colab_experiments.ipynb) runs everything on a free Colab T4 runtime
(CPU for the SVM, GPU for the MLP)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/antonistsiorvas/cifar10-classifiers/blob/main/assignment-2/colab_experiments.ipynb)

1. Open the notebook from GitHub in Colab (badge above) and select *Runtime → Change runtime
   type → T4 GPU*.
2. Run cells 1–6 (GPU check, mount Drive, clone the repo, install missing packages, download
   CIFAR-10, link `assignment-2/results/` to `MyDrive/cifar10-classifiers/assignment-2-results/`).
   Committed results (e.g. E1) are copied to Drive first and are not run again.
3. Cell 7 runs all experiments in smoke mode and shows their times.
4. Run the experiment cells E1–E6 in order, in one session or across several. E5 needs E2–E4.
5. After a disconnect, run cells 1–6 again and continue with the interrupted experiment cell:
   finished runs are skipped and an interrupted SVM continues from its last finished pair.
6. Cell 9 shows `summary.csv` and what is left; cell 10 zips the Drive folder (without the
   `pairs/` checkpoints) into `MyDrive/cifar10-classifiers/assignment-2-results.zip` and
   downloads it. Extract it into `assignment-2/results/` locally and commit.

## Experiments

| Exp | What | Training images | Runs |
|---|---|---|---|
| E1 | One class pair (cat vs dog), our SVM against `SVC` with the same C = 1, gamma = gamma0 and tol: times (kernel matrix and SMO separately), max difference of f(x), agreement of predictions | 9,000 (all cats and dogs) | 1 |
| E2 | Linear kernel, C in {0.01, 0.1, 1, 10} | 45,000 | 4 |
| E3 | RBF kernel, C in {0.1, 1, 10, 100} × gamma in {1/4, 1, 4} × gamma0 | 45,000 | 12 |
| E4 | Polynomial kernel, degree in {2, 3} × C in {0.1, 1, 10}, gamma = gamma0, r = 1 | 45,000 | 6 |
| E5 | One model per kernel in which every pair has its own setting, chosen from E2, E3, E4 with the one-standard-error rule | 45,000 | 3 |
| E6 | MLP with one hidden layer of 128, 256, 512, 1024 units and hinge loss; then the best width with weight decay 5e-4 | 45,000 | 5 |
| | **Total** | | **31** |

**The one-standard-error rule.** Of the settings whose validation accuracy is within one
standard error of the best one, we take the simplest. The standard error is
√(acc × (1 − acc) / n) of the best accuracy, with n the number of validation images. Simplest
means a smoother kernel first (lower degree, smaller gamma), then a smaller C. Differences
smaller than the noise of the validation set therefore do not decide the choice.

- **(a) One setting for all 45 pairs:** chosen on the 10-class validation accuracy (n = 5,000).
  This model is already one of the runs of E2–E4, so it is not trained again: E5 saves the name
  of the chosen run of each kernel in `results/chosen_svms.json`.
- **(b) `E5_<kernel>_per_pair`:** the setting of every pair is chosen on its own, on the accuracy of that pair
  on the validation images of its two classes (n = 1,000). E2–E4 save this accuracy as
  `pair_val` in `metrics.json`.

If a chosen value is the smallest or largest value of its grid, E5 prints a `NOTE` and saves it
(`on_grid_edge` in `chosen_svms.json` for (a), `pairs_on_grid_edge` in `metrics.json` for (b)); the weight decay run of E6 does the
same. E6 still takes the width with the highest validation accuracy.

## Results

### E1: our SVM against scikit-learn's SVC (cat vs dog)

RBF, C = 1, gamma = gamma0, tol = 1e-3, 9,000 training and 1,000 validation images (all the
cats and dogs), run locally on a 12-core CPU.

| | Our SVM | SVC |
|---|---|---|
| Train accuracy | 82.30% | 82.30% |
| Validation accuracy | 65.40% | 65.40% |
| Training time | 2.41 s (kernel matrix 2.29 s + SMO 0.13 s) | 125.6 s |
| Prediction time (1,000 images) | 0.30 s | 19.9 s |
| Support vectors | 7,712 | 7,713 |

The two models give the same prediction for 100% of the validation images and 99.98% of the
training images; f(x) differs by at most 6.2e-4 (validation) and 8.7e-4 (train). The KKT gap
is 1.0014e-3, so SMO converged. `SVC` was run with its default 200 MB kernel cache, smaller
than this kernel matrix (324 MB in float32).

### E2–E5

Not run yet: the tables are filled in from `results/summary.csv`.

### E6: MLP with the hinge loss

45,000 training images, run on a Colab GPU. The last column is the test accuracy of the same
network with cross-entropy (E1 of [assignment 1](../assignment-1/README.md)).

| Hidden units | Weight decay | Train | Validation | Test | Training time | Best epoch | Test, cross-entropy |
|---|---|---|---|---|---|---|---|
| 128 | 0 | 53.01% | 48.06% | 48.09% | 31.5 s | 33 | 45.64% |
| 256 | 0 | 54.58% | 49.02% | 48.56% | 27.9 s | 29 | 49.22% |
| **512** | 0 | 56.36% | **50.06%** | 49.70% | 30.1 s | 29 | 50.71% |
| 1024 | 0 | 54.00% | 48.80% | 49.37% | 29.2 s | 21 | 50.86% |
| 512 | 5e-4 | 50.09% | 46.54% | 47.62% | 31.1 s | 29 | – |

The best width on validation is 512. Weight decay 5e-4 lowers its accuracy on all three sets.

### Baselines

From [the interim assignment](../interim/README.md): trained on all **50,000** training
images (no validation split) and timed in a different run, so their times are not comparable.

| Classifier | Raw pixels (same features as here) | Best setting |
|---|---|---|
| 1-NN | 35.39% | 39.08% (PCA 50) |
| 3-NN | 33.03% | 37.47% (PCA 50) |
| NCC | 27.74% | 27.74% (raw pixels) |

The cross-entropy MLPs with the same widths come from E1 of
[assignment 1](../assignment-1/README.md): test accuracy 45.64% (128), 49.22% (256), 50.71% (512),
50.86% (1024).

## Outputs

For every run, in `results/runs/<run_name>/`:

- `metrics.json`: the full config and the results: train/validation accuracy, training time,
  prediction time on the validation set, device; for the SVM also the number of support
  vectors (summed over the 45 pairs, and unique training images), the largest KKT gap, the
  number of pairs that did not converge and `converged`. For E2–E6 also
  test accuracy, test prediction time, per-class accuracy and confusion matrix. E1 also has
  the `SVC` results and the comparison.
- `test_predictions.npy` (E2–E6): the predicted label of each of the 10,000 test images
- `history.csv` (E6): loss and accuracy per epoch, as in assignment 1
- `pairs/` (E5 only, gitignored): the 45 trained pairs, support vectors as uint8. E2–E4
  delete theirs when they are finished.

Plus one row per run in `results/summary.csv`, with `NA` for settings that do not apply, and
the figures of `figures.py` in `results/figures/`:

- `boundary_kernels.png`, `boundary_C.png`: decision boundary, margins and support vectors of
  our SVM for the three kernels, and for the RBF kernel with C in {0.1, 1, 100}. Only an
  illustration: small SVMs trained on 150 airplane and frog training images reduced to 2 PCA
  components, not the models of E1–E5
- `rbf_heatmap.png`: validation accuracy of E3 over C and gamma
- `confusion_matrix_best_svm.png`, `examples_best_svm.png`: the final SVM (the chosen runs of
  E2–E4 and the E5 models) with the highest
  validation accuracy: its test confusion matrix and 5 correct and 5 wrong test images
- `test_accuracy.png`: test accuracy of the final SVMs, E6, the E1 MLPs of assignment 1 and the interim baselines
- `training_time.png`: training time of the final SVMs and the E6 models
