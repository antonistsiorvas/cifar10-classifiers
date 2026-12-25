import copy
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlp import MLP, hinge_loss
from svm import SVM

SUMMARY_COLUMNS = [
    "experiment", "name", "model", "n_features", "n_train",
    "kernel", "C", "gamma_factor", "gamma", "degree", "coef0", "tol", "max_iter",
    "hidden", "loss", "weight_decay", "lr", "batch_size", "epochs", "patience",
    "train_acc", "val_acc", "test_acc", "train_time_s", "predict_time_s", "test_predict_time_s",
    "n_sv", "n_sv_unique", "converged", "max_kkt_gap", "best_epoch", "epochs_run", "device",
]


def save_run(config, results, run_dir, summary_path):
    run_dir.mkdir(parents=True, exist_ok=True)

    # One row in summary.csv, NA for the settings that do not apply
    row = {}
    for column in SUMMARY_COLUMNS:
        if column in results:
            row[column] = results[column]
        elif column in config:
            row[column] = config[column]
        else:
            row[column] = "NA"
    write_header = not summary_path.exists()
    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    with open(run_dir / "metrics.json", "w") as f:
        json.dump({"config": config, "results": results}, f, indent=2)


def kkt_gap(model, pair, X, y, C):
    # The stopping value of smo, max F[j] - min F[i], computed again from a trained pair.
    # It is below tol (up to rounding) only if smo stopped before max_iter.
    p, q, sv, coef, b = pair
    y_pm = np.where(y == p, 1, -1)

    # alpha of every sample: find each support vector among the rows of X
    row_of = {}
    for a in range(len(X)):
        row_of[X[a].tobytes()] = a
    alpha = np.zeros(len(X))
    for k in range(len(sv)):
        a = row_of[sv[k].astype(np.float32).tobytes()]
        alpha[a] = abs(coef[k])

    F = model.decision(X, pair) - b - y_pm
    min_i = np.inf
    max_j = -np.inf
    for a in range(len(X)):
        below_c = alpha[a] < C * (1 - 1e-6)
        if (y_pm[a] > 0 and below_c) or (y_pm[a] < 0 and alpha[a] > 0):
            min_i = min(min_i, F[a])
        if (y_pm[a] > 0 and alpha[a] > 0) or (y_pm[a] < 0 and below_c):
            max_j = max(max_j, F[a])
    return float(max_j - min_i)


def run_s1(config, x_train, y_train, x_val, y_val, run_dir, summary_path):
    # One class pair: our SVM against sklearn's SVC with the same C, gamma and tol
    p, q = config["pair"]
    train_mask = (y_train == p) | (y_train == q)
    val_mask = (y_val == p) | (y_val == q)
    X, y = x_train[train_mask], y_train[train_mask]
    X_val, y_val = x_val[val_mask], y_val[val_mask]

    model = SVM(kernel="rbf", C=config["C"], tol=config["tol"], max_iter=config["max_iter"],
                gamma=config["gamma"])

    # Time the kernel matrix alone; fit_pair = kernel matrix + SMO
    start = time.perf_counter()
    model.kernel(X, X, **model.kernel_params)
    kernel_time = time.perf_counter() - start

    start = time.perf_counter()
    pair = model.fit_pair(X, y, p, q)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    f_val = model.decision(X_val, pair)
    predict_time = time.perf_counter() - start
    f_train = model.decision(X, pair)
    gap = kkt_gap(model, pair, X, y, config["C"])

    svc = SVC(C=config["C"], kernel="rbf", gamma=config["gamma"], tol=config["tol"])
    start = time.perf_counter()
    svc.fit(X, y)
    svc_train_time = time.perf_counter() - start

    # SVC gives f(x) > 0 for its second class (q), ours for p, so change the sign
    start = time.perf_counter()
    svc_f_val = -svc.decision_function(X_val)
    svc_predict_time = time.perf_counter() - start
    svc_f_train = -svc.decision_function(X)

    pred_train = np.where(f_train >= 0, p, q)
    pred_val = np.where(f_val >= 0, p, q)
    svc_pred_train = np.where(svc_f_train >= 0, p, q)
    svc_pred_val = np.where(svc_f_val >= 0, p, q)

    results = {
        "train_acc": float(np.mean(pred_train == y)),
        "val_acc": float(np.mean(pred_val == y_val)),
        "train_time_s": train_time,
        "kernel_time_s": kernel_time,
        "smo_time_s": train_time - kernel_time,
        "predict_time_s": predict_time,
        "n_sv": len(pair[2]),
        "kkt_gap": gap,
        "converged": gap < 2 * config["tol"],
        "svc_train_acc": float(np.mean(svc_pred_train == y)),
        "svc_val_acc": float(np.mean(svc_pred_val == y_val)),
        "svc_train_time_s": svc_train_time,
        "svc_predict_time_s": svc_predict_time,
        "svc_n_sv": int(svc.n_support_.sum()),
        "max_diff_f_train": float(np.abs(f_train - svc_f_train).max()),
        "max_diff_f_val": float(np.abs(f_val - svc_f_val).max()),
        "agreement_train": float(np.mean(pred_train == svc_pred_train)),
        "agreement_val": float(np.mean(pred_val == svc_pred_val)),
        "device": "cpu",
    }
    config["n_train"] = len(y)
    save_run(config, results, run_dir, summary_path)
    return results


def kernel_params(config):
    if config["kernel"] == "rbf":
        return {"gamma": config["gamma"]}
    if config["kernel"] == "poly":
        return {"gamma": config["gamma"], "r": config["coef0"], "d": config["degree"]}
    return {}


class PerPairSVM(SVM):
    # One-vs-one SVM where every pair has its own C and kernel settings (E5 per pair).
    # The voting of SVM.predict is used as it is; only the decision of a pair changes.
    def __init__(self, pair_settings, tol, max_iter):
        self.pair_models = {}
        for key, setting in pair_settings.items():
            p, q = key.split("_")
            self.pair_models[(int(p), int(q))] = SVM(
                kernel=setting["kernel"], C=setting["C"], tol=tol, max_iter=max_iter,
                **kernel_params(setting))

    def decision(self, X, model):
        return self.pair_models[(model[0], model[1])].decision(X, model)


def pair_model(model, p, q):
    # The SVM that trains the pair p, q: the model itself, or the pair's own SVM
    if isinstance(model, PerPairSVM):
        return model.pair_models[(p, q)]
    return model


def predict_in_batches(model, X, batch_size=1000):
    # A batch of 1,000 rows against the support vectors of one pair needs only tens of MB
    predictions = []
    for start in range(0, len(X), batch_size):
        predictions.append(model.predict(X[start:start + batch_size]))
    return np.concatenate(predictions)


def test_results(y_test, test_pred, run_dir):
    np.save(run_dir / "test_predictions.npy", test_pred)
    matrix = np.zeros((10, 10), dtype=int)
    for true, pred in zip(y_test, test_pred):
        matrix[true, pred] += 1
    per_class = []
    for c in range(10):
        per_class.append(float(matrix[c, c] / matrix[c].sum()))
    return {
        "test_acc": float(np.mean(test_pred == y_test)),
        "per_class_acc": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def train_pairs(model, config, x_train, y_train, pairs_dir):
    # Train one class pair at a time and save it, so that an interrupted run
    # continues from the last finished pair
    pairs_dir.mkdir(parents=True, exist_ok=True)
    for p in range(10):
        for q in range(p + 1, 10):
            path = pairs_dir / f"{p}_{q}.npz"
            if path.exists():
                continue

            svm = pair_model(model, p, q)
            start = time.perf_counter()
            pair = svm.fit_pair(x_train, y_train, p, q)
            train_time = time.perf_counter() - start

            mask = (y_train == p) | (y_train == q)
            gap = kkt_gap(svm, pair, x_train[mask], y_train[mask], svm.C)

            # Pixels are integers / 255, so uint8 keeps them exactly in 4x less space
            sv = np.rint(pair[2] * 255).astype(np.uint8)
            assert np.array_equal(sv.astype(np.float32) / 255, pair[2])

            # Write to a temporary file first, so a disconnect never leaves half a file
            tmp = pairs_dir / f"{p}_{q}.tmp.npz"
            np.savez(tmp, sv=sv, coef=pair[3], b=pair[4], train_time=train_time, kkt_gap=gap)
            tmp.replace(path)
            print(f"  pair {p}-{q}: {len(sv)} SVs  {train_time:.1f} s  KKT gap {gap:.1e}")


def load_pairs(model, config, pairs_dir):
    # Put the saved pairs into the model, so that model.predict works
    model.classes = np.arange(10)
    model.models = []
    train_time = 0.0
    gaps = []
    n_sv = 0
    unique = set()
    for p in range(10):
        for q in range(p + 1, 10):
            saved = np.load(pairs_dir / f"{p}_{q}.npz")
            sv = saved["sv"]
            for row in sv:
                unique.add(hash(row.tobytes()))
            sv = sv.astype(np.float32) / 255
            model.models.append((p, q, sv, saved["coef"], float(saved["b"])))
            train_time += float(saved["train_time"])
            gaps.append(float(saved["kkt_gap"]))
            n_sv += len(sv)

    n_not_converged = 0
    for gap in gaps:
        if gap >= 2 * config["tol"]:
            n_not_converged += 1
    return {
        "train_time_s": train_time,
        "n_sv": n_sv,
        "n_sv_unique": len(unique),
        "max_kkt_gap": max(gaps),
        "n_pairs_not_converged": n_not_converged,
        "converged": n_not_converged == 0,
    }


def run_svm(config, x_train, y_train, x_val, y_val, x_test, y_test, run_dir, summary_path):
    # x_test is None for E2-E4: they are only used to choose the settings on validation
    if "pair_settings" in config:
        # E5 per pair: every pair has its own C and kernel settings
        model = PerPairSVM(config["pair_settings"], config["tol"], config["max_iter"])
    else:
        model = SVM(kernel=config["kernel"], C=config["C"], tol=config["tol"],
                    max_iter=config["max_iter"], **kernel_params(config))
    pairs_dir = run_dir / "pairs"
    train_pairs(model, config, x_train, y_train, pairs_dir)
    results = load_pairs(model, config, pairs_dir)

    # The accuracy of every pair on the validation images of its two classes,
    # for the per-pair choice of E5
    pair_val = {}
    for pair in model.models:
        p, q = pair[0], pair[1]
        mask = (y_val == p) | (y_val == q)
        pred = np.where(model.decision(x_val[mask], pair) >= 0, p, q)
        pair_val[f"{p}_{q}"] = {"acc": float(np.mean(pred == y_val[mask])),
                                "n": int(mask.sum())}
    results["pair_val"] = pair_val
    results["n_val"] = len(y_val)

    start = time.perf_counter()
    val_pred = predict_in_batches(model, x_val)
    results["predict_time_s"] = time.perf_counter() - start
    results["val_acc"] = float(np.mean(val_pred == y_val))
    print(f"  predicting the {len(x_train)} training images ...")
    train_pred = predict_in_batches(model, x_train)
    results["train_acc"] = float(np.mean(train_pred == y_train))

    if x_test is not None:
        start = time.perf_counter()
        test_pred = predict_in_batches(model, x_test)
        results["test_predict_time_s"] = time.perf_counter() - start
        results.update(test_results(y_test, test_pred, run_dir))
    results["device"] = "cpu"

    config["n_train"] = len(y_train)
    save_run(config, results, run_dir, summary_path)
    if x_test is None:
        # The E2-E4 models are not needed again; their support vectors take a lot of space
        shutil.rmtree(pairs_dir)
    return results


def train_one_epoch(model, optimizer, loss_fn, x, y, batch_size):
    model.train()
    order = torch.randperm(len(x), device=x.device)
    total_loss = 0.0
    correct = 0
    for start in range(0, len(x), batch_size):
        idx = order[start:start + batch_size]
        xb = x[idx]
        yb = y[idx]

        out = model(xb)
        loss = loss_fn(out, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(yb)
        correct += (out.argmax(dim=1) == yb).sum().item()
    return total_loss / len(x), correct / len(x)


def evaluate(model, loss_fn, x, y):
    model.eval()
    total_loss = 0.0
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), 1000):
            out = model(x[start:start + 1000])
            total_loss += loss_fn(out, y[start:start + 1000]).item() * len(out)
            outputs.append(out)
    out = torch.cat(outputs)
    accuracy = (out.argmax(dim=1) == y).float().mean().item()
    return total_loss / len(x), accuracy, out


def run_mlp(config, x_train, y_train, x_val, y_val, x_test, y_test, run_dir, summary_path):
    # Same training as E1 of assignment 1 (seed, Adam, batches, early stopping on the
    # validation loss), only the loss is the multi-class hinge loss
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = torch.from_numpy(x_train).to(device)
    x_val = torch.from_numpy(x_val).to(device)
    x_test = torch.from_numpy(x_test).to(device)
    y_train = torch.from_numpy(y_train).to(device)
    y_val = torch.from_numpy(y_val).to(device)

    model = MLP(x_train.shape[1], config["hidden"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                 weight_decay=config["weight_decay"])
    loss_fn = hinge_loss

    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = None
    train_start = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, optimizer, loss_fn, x_train, y_train,
                                                config["batch_size"])
        val_loss, val_acc, _ = evaluate(model, loss_fn, x_val, y_val)
        epoch_time = time.perf_counter() - epoch_start
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "epoch_time_s": epoch_time})
        print(f"  epoch {epoch:2d}  train loss {train_loss:.4f} acc {train_acc:.2%}  "
              f"val loss {val_loss:.4f} acc {val_acc:.2%}  {epoch_time:.1f} s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config["patience"]:
            print(f"  early stopping: no improvement for {config['patience']} epochs")
            break
    train_time = time.perf_counter() - train_start

    model.load_state_dict(best_weights)
    _, train_acc, _ = evaluate(model, loss_fn, x_train, y_train)
    start = time.perf_counter()
    _, val_acc, _ = evaluate(model, loss_fn, x_val, y_val)
    predict_time = time.perf_counter() - start
    start = time.perf_counter()
    model.eval()
    with torch.no_grad():
        test_pred = model(x_test).argmax(dim=1).cpu().numpy()
    test_predict_time = time.perf_counter() - start

    results = {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "train_time_s": train_time,
        "predict_time_s": predict_time,
        "test_predict_time_s": test_predict_time,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "device": str(device),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    results.update(test_results(y_test, test_pred, run_dir))
    with open(run_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    config["n_train"] = len(y_train)
    save_run(config, results, run_dir, summary_path)
    return results
