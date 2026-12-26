import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common.cifar10 import CLASS_NAMES, load_cifar10, to_images
from data import train_val_split
from svm import SVM

# Test accuracy of the interim assignment on the raw pixels (interim/README.md).
# Trained on all 50,000 training images and timed in a different run.
INTERIM = {"1-NN": 0.3539, "3-NN": 0.3303, "NCC": 0.2774}

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
SVM_COLOR = "#257de0"
MLP_COLOR = "#f47230"
CE_COLOR = "#00b894"
INTERIM_COLOR = "#b3b3b3"

# The two classes of the decision boundary figures (airplane, frog) and the images per class
BOUNDARY_PAIR = (0, 6)
BOUNDARY_N = 75

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load_runs(results_dir, prefix):
    runs = []
    for path in sorted(results_dir.glob(f"runs/{prefix}*/metrics.json")):
        with open(path) as f:
            runs.append(json.load(f))
    if prefix == "E6_":
        # by width, the weight decay run after the run without it
        runs.sort(key=lambda run: (run["config"]["hidden"], run["config"]["weight_decay"]))
    return runs


def save(fig, out_dir, name):
    fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}.png")


def rbf_heatmap(results_dir, out_dir):
    runs = load_runs(results_dir, "E3_")
    Cs = sorted({run["config"]["C"] for run in runs})
    factors = sorted({run["config"]["gamma_factor"] for run in runs})
    acc = np.zeros((len(Cs), len(factors)))
    for run in runs:
        acc[Cs.index(run["config"]["C"]), factors.index(run["config"]["gamma_factor"])] = \
            run["results"]["val_acc"]
    n_train = runs[0]["config"]["n_train"]

    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(acc, cmap="Blues")
    best = np.unravel_index(acc.argmax(), acc.shape)
    for r in range(len(Cs)):
        for c in range(len(factors)):
            dark = acc[r, c] > acc.min() + 0.6 * (acc.max() - acc.min())
            ax.text(c, r, f"{acc[r, c]:.1%}", ha="center", va="center",
                    color="white" if dark else TEXT,
                    fontweight="bold" if (r, c) == best else "normal")
    ax.add_patch(plt.Rectangle((best[1] - 0.5, best[0] - 0.5), 1, 1, fill=False,
                               edgecolor=TEXT, linewidth=2))
    ax.set_xticks(range(len(factors)), [f"{f:g} × γ0" for f in factors])
    ax.set_yticks(range(len(Cs)), [f"{C:g}" for C in Cs])
    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, label="validation accuracy", format=lambda x, _: f"{x:.0%}")
    ax.set_title(f"RBF SVM, validation accuracy\n(trained on {n_train:,} images, best boxed)")
    save(fig, out_dir, "rbf_heatmap")


def final_svms(results_dir):
    # For every kernel, the run of E2-E4 that experiments.py chose, and the per-pair SVMs of E5
    with open(results_dir / "chosen_svms.json") as f:
        chosen = json.load(f)
    runs = []
    for choice in chosen.values():
        with open(results_dir / "runs" / choice["name"] / "metrics.json") as f:
            runs.append(json.load(f))
    return runs + load_runs(results_dir, "E5_")


def best_svm(results_dir):
    # The final SVM with the highest validation accuracy (not test, to keep the test set unseen).
    # If it has one setting per pair (E5), an SVM with one setting for all pairs is simpler, so
    # we take the best of those when it is within one standard error, as in experiments.py.
    def val_acc(run):
        return run["results"]["val_acc"]

    runs = final_svms(results_dir)
    best = max(runs, key=val_acc)
    simple = max((run for run in runs if run["config"]["experiment"] != "E5"), key=val_acc)
    standard_error = np.sqrt(val_acc(best) * (1 - val_acc(best)) / best["results"]["n_val"])
    return simple if val_acc(simple) >= val_acc(best) - standard_error else best


def confusion_matrix(results_dir, out_dir):
    run = best_svm(results_dir)
    matrix = np.array(run["results"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(matrix, cmap="Blues")
    for r in range(10):
        for c in range(10):
            dark = matrix[r, c] > 0.6 * matrix.max()
            ax.text(c, r, matrix[r, c], ha="center", va="center", fontsize=8,
                    color="white" if dark else TEXT)
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.spines[:].set_visible(False)
    ax.set_title(f"Confusion matrix on the test set: {run['config']['name']} "
                 f"(test accuracy {run['results']['test_acc']:.2%})")
    save(fig, out_dir, "confusion_matrix_best_svm")


def examples(results_dir, out_dir, n=5):
    run = best_svm(results_dir)
    y_pred = np.load(results_dir / "runs" / run["config"]["name"] / "test_predictions.npy")
    _, _, x_test, y_test = load_cifar10()
    images = to_images(x_test)

    rng = np.random.default_rng(42)
    correct = rng.choice(np.flatnonzero(y_pred == y_test), n, replace=False)
    wrong = rng.choice(np.flatnonzero(y_pred != y_test), n, replace=False)

    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 5.2))
    for row, (title, picks) in enumerate([("Correct", correct), ("Wrong", wrong)]):
        for ax, i in zip(axes[row], picks):
            ax.imshow(images[i], interpolation="nearest")
            ax.set_title(f"true: {CLASS_NAMES[y_test[i]]}\npred: {CLASS_NAMES[y_pred[i]]}",
                         fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        axes[row, 0].set_ylabel(title, fontsize=12)
    fig.suptitle(f"{run['config']['name']}: examples of test images (test index chosen at random)")
    save(fig, out_dir, "examples_best_svm")


def bar_labels(ax, bars, texts):
    for bar, text in zip(bars, texts):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, "  " + text,
                va="center", fontsize=9, color=TEXT)


def test_accuracy(results_dir, out_dir):
    names, accs, colors, hatches = [], [], [], []
    for run in final_svms(results_dir):
        names.append(f"SVM {run['config']['kernel']} ({run['config']['name']})")
        accs.append(run["results"]["test_acc"])
        colors.append(SVM_COLOR)
        hatches.append("")
    e1_runs = []
    for run in load_runs(results_dir, "E6_"):
        names.append(f"MLP hinge ({run['config']['name']})")
        accs.append(run["results"]["test_acc"])
        colors.append(MLP_COLOR)
        hatches.append("")
        if run["config"]["e1_run"] not in e1_runs and run["config"]["weight_decay"] == 0:
            e1_runs.append(run["config"]["e1_run"])
    for name in e1_runs:
        path = HERE.parent / "assignment-1" / "results" / "runs" / name / "metrics.json"
        with open(path) as f:
            run = json.load(f)
        names.append(f"MLP cross-entropy (assignment 1, {name})")
        accs.append(run["results"]["test_acc"])
        colors.append(CE_COLOR)
        hatches.append("")
    for name, acc in INTERIM.items():
        names.append(f"{name}, raw pixels (interim, 50,000 train)")
        accs.append(acc)
        colors.append(INTERIM_COLOR)
        hatches.append("//")

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1))
    y = np.arange(len(names))[::-1]
    bars = ax.barh(y, accs, color=colors, hatch=hatches, edgecolor="white", height=0.7)
    bar_labels(ax, bars, [f"{a:.2%}" for a in accs])
    ax.set_yticks(y, names)
    ax.set_xlim(0, max(accs) * 1.15)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("test accuracy (10,000 test images)")
    ax.set_title("Test accuracy of the final models")
    save(fig, out_dir, "test_accuracy")


def training_time(results_dir, out_dir):
    names, times, colors, labels = [], [], [], []
    for runs, color, model in [(final_svms(results_dir), SVM_COLOR, "SVM"),
                               (load_runs(results_dir, "E6_"), MLP_COLOR, "MLP hinge")]:
        for run in runs:
            n_train = run["config"]["n_train"]
            names.append(f"{model} ({run['config']['name']})")
            times.append(run["results"]["train_time_s"])
            colors.append(color)
            labels.append(f"{run['results']['train_time_s']:.1f} s ({run['results']['device']})")

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1))
    y = np.arange(len(names))[::-1]
    bars = ax.barh(y, times, color=colors, edgecolor="white", height=0.7)
    bar_labels(ax, bars, labels)
    ax.set_yticks(y, names)
    ax.set_xscale("log")
    ax.set_xlim(min(times) / 2, max(times) * 8)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("training time (s, log scale)")
    ax.set_title(f"Training time on {n_train:,} training images\n"
                 "(SVM on the CPU, MLP on the GPU, so the times are not on the same hardware)")
    save(fig, out_dir, "training_time")


def boundary_points():
    # Images of two classes as 2 numbers each: the first two PCA components of the training
    # images of these classes, scaled to variance 1
    p, q = BOUNDARY_PAIR
    x_all, y_all, _, _ = load_cifar10()
    train_idx, _ = train_val_split(y_all)
    x, y = x_all[train_idx], y_all[train_idx]
    mask = (y == p) | (y == q)
    x, y = x[mask].astype(np.float32) / 255, y[mask]

    pca = PCA(n_components=2, whiten=True, random_state=42)
    points = pca.fit_transform(x).astype(np.float64)

    rng = np.random.default_rng(42)
    keep = []
    for c in (p, q):
        keep.extend(rng.choice(np.flatnonzero(y == c), BOUNDARY_N, replace=False))
    return points[keep], y[keep], pca.explained_variance_ratio_.sum()


def draw_boundary(ax, svm, X, y, title):
    # Train our SVM on the 2D points and draw f(x) = 0 (boundary) and f(x) = -1, +1 (margins)
    p, q = BOUNDARY_PAIR
    pair = svm.fit_pair(X, y, p, q)
    support_vectors = pair[2]
    accuracy = np.mean(np.where(svm.decision(X, pair) >= 0, p, q) == y)

    # f(x) on a grid of points that covers the plot
    x1 = np.linspace(X[:, 0].min() - 0.3, X[:, 0].max() + 0.3, 300)
    x2 = np.linspace(X[:, 1].min() - 0.3, X[:, 1].max() + 0.3, 300)
    grid_1, grid_2 = np.meshgrid(x1, x2)
    grid = np.column_stack([grid_1.ravel(), grid_2.ravel()])
    f = svm.decision(grid, pair).reshape(grid_1.shape)

    ax.contourf(grid_1, grid_2, f, levels=[-np.inf, 0, np.inf],
                colors=[MLP_COLOR, SVM_COLOR], alpha=0.12)
    ax.contour(grid_1, grid_2, f, levels=[-1, 0, 1], colors=TEXT,
               linestyles=["dashed", "solid", "dashed"], linewidths=[1.2, 2, 1.2])
    for c, color, marker in [(p, SVM_COLOR, "o"), (q, MLP_COLOR, "^")]:
        ax.scatter(X[y == c, 0], X[y == c, 1], s=28, color=color, marker=marker,
                   edgecolor="white", linewidth=0.5, zorder=3)
    ax.scatter(support_vectors[:, 0], support_vectors[:, 1], s=75, facecolor="none",
               edgecolor=TEXT, linewidth=0.7, zorder=4)
    ax.set_title(f"{title}\n{len(support_vectors)} support vectors, "
                 f"{accuracy:.0%} of the points correct", fontsize=10)
    ax.set_xlabel("PCA component 1")


def boundary_figure(settings, points, title, out_dir, name):
    # One plot per setting, all on the same points
    X, y, explained = points
    fig, axes = plt.subplots(1, len(settings), figsize=(4.4 * len(settings), 4.6), sharey=True)
    for ax, (label, params) in zip(axes, settings):
        draw_boundary(ax, SVM(**params), X, y, label)
    axes[0].set_ylabel("PCA component 2")

    p, q = BOUNDARY_PAIR
    handles = [
        Line2D([], [], color=SVM_COLOR, marker="o", linestyle="", label=CLASS_NAMES[p]),
        Line2D([], [], color=MLP_COLOR, marker="^", linestyle="", label=CLASS_NAMES[q]),
        Line2D([], [], color=TEXT, marker="o", markersize=9, markerfacecolor="none",
               linestyle="", label="support vector"),
        Line2D([], [], color=TEXT, linewidth=2, label="decision boundary, f(x) = 0"),
        Line2D([], [], color=TEXT, linewidth=1.2, linestyle="dashed", label="margins, f(x) = ±1"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5,
               frameon=False)
    fig.suptitle(f"{title}\n(illustration: {len(y)} training images, 2 PCA components = "
                 f"{explained:.0%} of the variance)", fontsize=12)
    fig.tight_layout()
    save(fig, out_dir, name)


def boundary_kernels(points, out_dir):
    # gamma = 1 / (n_features * variance), as gamma0 of the experiments
    gamma = 1 / (2 * points[0].var())
    settings = [
        ("Linear, C = 1", {"kernel": "linear", "C": 1}),
        ("Polynomial, degree 3, C = 1", {"kernel": "poly", "C": 1, "gamma": gamma, "r": 1.0, "d": 3}),
        ("RBF, C = 1", {"kernel": "rbf", "C": 1, "gamma": gamma}),
    ]
    boundary_figure(settings, points, "Decision boundary of each kernel", out_dir,
                    "boundary_kernels")


def boundary_C(points, out_dir):
    gamma = 1 / (2 * points[0].var())
    settings = []
    for C in [0.1, 1, 100]:
        settings.append((f"RBF, C = {C:g}", {"kernel": "rbf", "C": C, "gamma": gamma}))
    boundary_figure(settings, points, "Effect of C on the decision boundary", out_dir,
                    "boundary_C")


def main():
    parser = argparse.ArgumentParser(description="Make the figures from the saved results")
    parser.add_argument("--results", default="results",
                        help="results folder inside assignment-2/, e.g. results_smoke")
    parser.add_argument("--boundaries", action="store_true",
                        help="make only the decision boundary figures (no results needed)")
    args = parser.parse_args()
    results_dir = HERE / args.results
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    points = boundary_points()
    boundary_kernels(points, out_dir)
    boundary_C(points, out_dir)
    if args.boundaries:
        return

    rbf_heatmap(results_dir, out_dir)
    confusion_matrix(results_dir, out_dir)
    examples(results_dir, out_dir)
    test_accuracy(results_dir, out_dir)
    training_time(results_dir, out_dir)


if __name__ == "__main__":
    main()
