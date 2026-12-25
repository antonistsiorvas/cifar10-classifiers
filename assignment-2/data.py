import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.cifar10 import download_cifar10, load_cifar10

SEED = 42


def train_val_split(y):
    # Copied from assignment-1/data.py, so the 45,000 / 5,000 split is the same
    rng = np.random.default_rng(SEED)
    val_idx = []
    for c in range(10):
        class_idx = np.flatnonzero(y == c)
        val_idx.extend(rng.choice(class_idx, 500, replace=False))
    val_idx = np.sort(val_idx)
    train_idx = np.setdiff1d(np.arange(len(y)), val_idx)
    return train_idx, val_idx


def stratified_subset(y, size):
    # size / 10 random samples of every class
    rng = np.random.default_rng(SEED)
    idx = []
    for c in range(10):
        class_idx = np.flatnonzero(y == c)
        idx.extend(rng.choice(class_idx, size // 10, replace=False))
    return np.sort(idx)


def load_data():
    download_cifar10()
    x_all, y_all, x_test, y_test = load_cifar10()
    train_idx, val_idx = train_val_split(y_all)

    x_train = x_all[train_idx].astype(np.float32) / 255
    x_val = x_all[val_idx].astype(np.float32) / 255
    x_test = x_test.astype(np.float32) / 255
    y_train = y_all[train_idx]
    y_val = y_all[val_idx]

    n_features = x_train.shape[1]
    info = {
        "n_features": n_features,
        "gamma0": float(1 / (n_features * x_train.var(dtype=np.float64))),
    }
    return x_train, y_train, x_val, y_val, x_test, y_test, info
