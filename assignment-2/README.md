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
- **Features:** the raw pixels / 255 (3,072 features, float32). No PCA.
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

### E2–E5: the SVM on all 10 classes

45,000 training images, run locally on a 12-core CPU. Bold: the setting chosen for each kernel
with the one-standard-error rule. Training time is the sum over the 45 pairs (kernel matrix +
SMO), prediction time is for the 10,000 test images, and support vectors are the unique
training images that are a support vector of at least one pair.

Pairs that are not converged were stopped by the limit of 200,000 iterations. Where the KKT gap
is large (above 1), the accuracy is that of an unfinished SVM and does not show the effect of C.

**E2, linear kernel**

| C | Train | Validation | Test | Training time | Prediction time | Support vectors | Pairs converged | Largest KKT gap |
|---|---|---|---|---|---|---|---|---|
| **0.01** | 47.13% | **42.06%** | 42.31% | 335 s | 152 s | 40,799 | 45 of 45 | 1.8e-03 |
| 0.1 | 52.02% | 40.62% | 40.74% | 874 s | 120 s | 40,004 | 7 of 45 | 2.4e-02 |
| 1 | 43.16% | 33.50% | 33.32% | 868 s | 125 s | 39,078 | 0 of 45 | 6.1e+00 |
| 10 | 29.84% | 25.92% | 26.21% | 820 s | 103 s | 34,289 | 0 of 45 | 5.6e+00 |

**E3, RBF kernel**

| C | gamma / gamma0 | Train | Validation | Test | Training time | Prediction time | Support vectors | Pairs converged | Largest KKT gap |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.25 | 41.80% | 41.26% | 41.37% | 175 s | 218 s | 43,183 | 45 of 45 | 9.9e-04 |
| 0.1 | 1 | 47.43% | 44.64% | 45.35% | 177 s | 203 s | 42,388 | 45 of 45 | 1.0e-03 |
| 0.1 | 4 | 39.17% | 33.62% | 33.79% | 181 s | 286 s | 43,838 | 45 of 45 | 1.0e-03 |
| 1 | 0.25 | 52.71% | 48.14% | 48.61% | 184 s | 171 s | 40,533 | 45 of 45 | 1.0e-03 |
| 1 | 1 | 70.06% | 53.32% | 53.93% | 202 s | 172 s | 40,084 | 45 of 45 | 1.0e-03 |
| 1 | 4 | 94.90% | 51.34% | 51.80% | 202 s | 267 s | 43,163 | 45 of 45 | 1.0e-03 |
| 10 | 0.25 | 71.86% | 53.60% | 53.59% | 263 s | 147 s | 38,625 | 45 of 45 | 1.4e-03 |
| **10** | **1** | 98.02% | **55.64%** | 56.47% | 263 s | 174 s | 40,953 | 45 of 45 | 1.5e-03 |
| 10 | 4 | 100.00% | 53.44% | 53.40% | 215 s | 277 s | 43,888 | 45 of 45 | 1.0e-03 |
| 100 | 0.25 | 96.78% | 53.76% | 53.97% | 549 s | 143 s | 38,711 | 18 of 45 | 7.6e-03 |
| 100 | 1 | 100.00% | 55.08% | 55.64% | 288 s | 174 s | 41,049 | 43 of 45 | 4.0e-03 |
| 100 | 4 | 100.00% | 53.38% | 53.31% | 215 s | 276 s | 43,883 | 45 of 45 | 1.0e-03 |

**E4, polynomial kernel**

| Degree | C | Train | Validation | Test | Training time | Prediction time | Support vectors | Pairs converged | Largest KKT gap |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.1 | 53.28% | 48.26% | 48.35% | 214 s | 136 s | 39,981 | 44 of 45 | 2.2e-03 |
| 2 | 1 | 69.99% | 51.42% | 51.56% | 649 s | 118 s | 38,226 | 25 of 45 | 5.6e-03 |
| 2 | 10 | 90.98% | 50.14% | 50.27% | 916 s | 119 s | 39,446 | 0 of 45 | 2.7e+00 |
| **3** | **0.1** | 73.68% | **53.00%** | 52.65% | 754 s | 140 s | 38,239 | 14 of 45 | 5.6e-02 |
| 3 | 1 | 87.97% | 49.54% | 49.44% | 834 s | 144 s | 39,676 | 0 of 45 | 9.3e+00 |
| 3 | 10 | 78.43% | 46.86% | 47.25% | 841 s | 146 s | 39,960 | 0 of 45 | 5.1e+00 |

**E5, one setting for all pairs against one setting per pair**

| Kernel | Setting | Train | Validation | Test | Training time | Prediction time | Support vectors | Pairs converged | Largest KKT gap |
|---|---|---|---|---|---|---|---|---|---|
| Linear | one (`E2_linear_C0.01`) | 47.13% | 42.06% | 42.31% | 335 s | 152 s | 40,799 | 45 of 45 | 1.8e-03 |
| Linear | per pair | 47.13% | 42.06% | 42.31% | 209 s | 128 s | 40,799 | 45 of 45 | 1.8e-03 |
| RBF | one (`E3_rbf_C10_g1`) | 98.02% | 55.64% | 56.47% | 263 s | 174 s | 40,953 | 45 of 45 | 1.5e-03 |
| RBF | per pair | 79.56% | 55.70% | 54.70% | 284 s | 156 s | 40,061 | 43 of 45 | 4.0e-03 |
| Polynomial | one (`E4_poly_d3_C0.1`) | 73.68% | 53.00% | 52.65% | 754 s | 140 s | 38,239 | 14 of 45 | 5.6e-02 |
| Polynomial | per pair | 66.46% | 51.96% | 51.36% | 602 s | 123 s | 38,768 | 26 of 45 | 2.8e-01 |

- The best SVM on the test set is the RBF kernel with C = 10 and gamma = gamma0. It converged, and
  its C and gamma are inside the grid.
- For the linear and the polynomial kernel the chosen C is the smallest one tried, so a smaller
  C might do better. The chosen polynomial model did not fully converge.
- Per pair, the linear kernel gets C = 0.01 for all 45 pairs, so it is the same model as in E2.
  Its training time was 209 s instead of 335 s: times differ this much between runs on the same
  computer, so small differences in training time mean nothing.
- One setting per pair did not help: RBF has almost the same validation accuracy (55.70% against
  55.64%, 3 images) but a lower test accuracy (54.70% against 56.47%), and the polynomial is
  lower on both.
- `confusion_matrix_best_svm.png` and `examples_best_svm.png` show `E3_rbf_C10_g1`: on validation
  it is within one standard error (0.70%) of `E5_rbf_per_pair`, and it is simpler.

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
- `confusion_matrix_best_svm.png`, `examples_best_svm.png`: test confusion matrix and 5 correct
  and 5 wrong test images of the best final SVM. The final SVMs are the chosen runs of E2–E4 and
  the E5 models; the best is the one with the highest validation accuracy, but an SVM with one
  setting for all pairs is preferred to one of E5 if it is within one standard error
- `test_accuracy.png`: test accuracy of the final SVMs, E6, the E1 MLPs of assignment 1 and the interim baselines
- `training_time.png`: training time of the final SVMs and the E6 models
