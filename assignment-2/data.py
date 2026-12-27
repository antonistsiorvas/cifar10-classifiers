import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.cifar10 import download_cifar10, load_cifar10

SEED = 42

def train_val_split(y):
    # Split the 50,000 training images into 45,000 train / 5,000 validation. Gives the same split with assignment-1
    gnrtor = np.random.default_rng(SEED)
    train_idx = []
    val_idx = []
    # Claude Code suggested using the generator from NumPy
    for cl in range(10):
        cl_idxs = np.flatnonzero(np.array(y) == cl)
        val_idx.extend(gnrtor.choice(cl_idxs, 500, replace=False))
    val_idx = np.sort(val_idx)
    # For the final step of creating the train_idx array,
    # Claude Code suggested this change: train_idx = np.setdiff1d(np.arange(len(y)), val_idx)
    # To avoid for loops etc
    val_len = len(val_idx)
    st_pos = 0
    for i in range(val_len):
        for j in range(st_pos,val_idx[i]):
            train_idx.append(j)
        st_pos = val_idx[i]+1
    for j in range(val_idx[val_len-1]+1,len(y)):
        train_idx.append(j)
    train_idx = np.array(train_idx)
    return train_idx, val_idx


def stratified_subset(y, size):
    # Returns one sorted array of indices, with size / 10 random images from every class
    gnrtor = np.random.default_rng(SEED)
    subset_idx = []
    for cl in range(10):
        cl_idxs = np.flatnonzero(np.array(y) == cl)
        subset_idx.extend(gnrtor.choice(cl_idxs, size // 10, replace=False))
    subset_idx = np.sort(subset_idx)
    return subset_idx


def load_data():
    # Splitting the data into train/val/test, normalizing training data to [0,1], calculating gamma like it is calculated in scikit-learn
    download_cifar10()
    x_train_val, y_train_val, x_test, y_test = load_cifar10()
    train_idx, val_idx = train_val_split(y_train_val)

    x_train = x_train_val[train_idx].astype(np.float32) / 255
    y_train = y_train_val[train_idx]
    x_val = x_train_val[val_idx].astype(np.float32) / 255
    y_val = y_train_val[val_idx]
    x_test = x_test.astype(np.float32) / 255
    n_features = x_train.shape[1]
    info = {
        "n_features": n_features,
        "gamma0": 1 / (n_features * x_train.var(dtype=np.float64)) 
    }
    return x_train, y_train, x_val, y_val, x_test, y_test, info
