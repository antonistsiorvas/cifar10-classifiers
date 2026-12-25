import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data, stratified_subset
from train import run_mlp, run_s1, run_svm

HERE = Path(__file__).resolve().parent
SMOKE_TRAIN = 2000
SMOKE_SUBSET = 1000

SVM_DEFAULTS = {"model": "svm", "tol": 1e-3, "max_iter": 200000}
# The settings of E1 in assignment 1, only the loss is different
MLP_DEFAULTS = {"model": "mlp", "activation": "relu", "loss": "hinge", "optimizer": "adam",
                "lr": 1e-3, "batch_size": 128, "epochs": 50, "patience": 8, "seed": 42,
                "weight_decay": 0.0}
WEIGHT_DECAY = 5e-4

E1 = [
    {"name": "E1_rbf_cat_dog", "kernel": "rbf", "C": 1.0, "gamma_factor": 1.0, "pair": [3, 5]},
]

E2 = []
for C in [0.01, 0.1, 1, 10]:
    E2.append({"name": f"E2_linear_C{C:g}", "kernel": "linear", "C": C})

E3 = []
for C in [0.1, 1, 10, 100]:
    for factor in [0.25, 1, 4]:
        E3.append({"name": f"E3_rbf_C{C:g}_g{factor:g}", "kernel": "rbf", "C": C,
                   "gamma_factor": factor})

E4 = []
for degree in [2, 3]:
    for C in [0.1, 1, 10]:
        E4.append({"name": f"E4_poly_d{degree}_C{C:g}", "kernel": "poly", "C": C,
                   "degree": degree, "gamma_factor": 1.0, "coef0": 1.0})

E6 = []
for hidden in [128, 256, 512, 1024]:
    E6.append({"name": f"E6_mlp_hinge_h{hidden}", "hidden": hidden,
               "e1_run": f"E1_mlp_h{hidden}"})

# E5 is chosen from E2-E4 (one model per kernel, see s5_entries), and E6 gets one more
# run with weight decay
EXPERIMENTS = {"E1": E1, "E2": E2, "E3": E3, "E4": E4, "E5": [], "E6": E6}
GRIDS = {"E2": ["C"], "E3": ["C", "gamma_factor"], "E4": ["C", "degree"], "E6": ["hidden"]}
# For the one-standard-error rule: the settings from simplest to most complex, compared
# in this order. A smoother kernel (lower degree, smaller gamma) comes first, then a smaller C.
SIMPLICITY = {"linear": ["C"], "rbf": ["gamma_factor", "C"], "poly": ["degree", "C"]}
SETTINGS = ["kernel", "C", "gamma_factor", "gamma", "degree", "coef0"]


def best_run(out_dir, exp):
    # The config of the run of exp with the highest validation accuracy (the first one if tied)
    best = None
    for run in load_runs(out_dir, exp):
        if best is None or run["results"]["val_acc"] > best["results"]["val_acc"]:
            best = run
    return best["config"]


def grid_edges(exp, config):
    # The settings whose chosen value is the smallest or largest value of the grid
    edges = []
    for key in GRIDS[exp]:
        values = []
        for entry in EXPERIMENTS[exp]:
            values.append(entry[key])
        if config[key] == min(values) or config[key] == max(values):
            edges.append(key)
    return edges


def load_runs(out_dir, exp):
    runs = []
    for entry in EXPERIMENTS[exp]:
        path = out_dir / "runs" / entry["name"] / "metrics.json"
        if not path.exists():
            sys.exit(f"{entry['name']} is not finished: run {exp} first")
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def one_se_choice(runs, accuracies, n_val):
    # The one-standard-error rule: of the runs whose accuracy is within one standard
    # error of the best accuracy, the simplest one (see SIMPLICITY)
    best = max(accuracies)
    se = (best * (1 - best) / n_val) ** 0.5
    kernel = runs[0]["config"]["kernel"]
    choice = None
    for run, acc in zip(runs, accuracies):
        if acc < best - se:
            continue
        key = []
        for setting in SIMPLICITY[kernel]:
            key.append(run["config"][setting])
        if choice is None or key < choice_key:
            choice = run
            choice_key = key
    return choice["config"], best, se


def copy_settings(config):
    setting = {}
    for key in SETTINGS:
        if key in config:
            setting[key] = config[key]
    return setting


def s5_entries(out_dir):
    # Chooses the final SVMs from the validation accuracies of E2-E4
    chosen = {}
    entries = []
    for exp in ["E2", "E3", "E4"]:
        runs = load_runs(out_dir, exp)
        kernel = runs[0]["config"]["kernel"]

        # (a) one setting for all 45 pairs, from the 10-class validation accuracy. This model
        # is already trained and tested in E2-E4, so only its name is saved
        accuracies = []
        for run in runs:
            accuracies.append(run["results"]["val_acc"])
        config, best, se = one_se_choice(runs, accuracies, runs[0]["results"]["n_val"])
        edges = grid_edges(exp, config)
        chosen[kernel] = {"name": config["name"], "best_val_acc": best, "standard_error": se,
                          "on_grid_edge": edges}
        print(f"Chosen {kernel} SVM: {config['name']}")
        if edges:
            print(f"NOTE: {config['name']} is on the edge of the grid for {', '.join(edges)}")

        # (b) every pair its own setting, from that pair's validation accuracy: trained in E5
        pair_settings = {}
        pairs_on_edge = []
        for p in range(10):
            for q in range(p + 1, 10):
                key = f"{p}_{q}"
                accuracies = []
                for run in runs:
                    accuracies.append(run["results"]["pair_val"][key]["acc"])
                n_val = runs[0]["results"]["pair_val"][key]["n"]
                config, best, se = one_se_choice(runs, accuracies, n_val)
                pair_settings[key] = copy_settings(config)
                pair_settings[key]["selected_from"] = config["name"]
                if grid_edges(exp, config):
                    pairs_on_edge.append(key)
        entry = {"name": f"E5_{kernel}_per_pair", "kernel": kernel,
                 "pair_settings": pair_settings, "pairs_on_grid_edge": pairs_on_edge}
        if pairs_on_edge:
            print(f"NOTE: {entry['name']}: {len(pairs_on_edge)} of 45 pairs use a setting "
                  f"on the edge of the grid")
        entries.append(entry)
    with open(out_dir / "chosen_svms.json", "w") as f:
        json.dump(chosen, f, indent=2)
    return entries


def weight_decay_entry(out_dir):
    best = best_run(out_dir, "E6")
    hidden = best["hidden"]
    edges = grid_edges("E6", best)
    if edges:
        print(f"NOTE: the best E6 run {best['name']} is on the edge of the grid")
    return {"name": f"E6_mlp_hinge_h{hidden}_wd{WEIGHT_DECAY:g}", "hidden": hidden,
            "weight_decay": WEIGHT_DECAY, "e1_run": best["e1_run"],
            "selected_from": best["name"], "on_grid_edge": edges}


def run_entry(exp, entry, data, out_dir, args):
    x_train, y_train, x_val, y_val, x_test, y_test, info = data
    config = {"experiment": exp}
    if exp == "E6":
        config.update(MLP_DEFAULTS)
    else:
        config.update(SVM_DEFAULTS)
    config.update(entry)
    config["n_features"] = info["n_features"]
    if "gamma_factor" in config:
        config["gamma"] = config["gamma_factor"] * info["gamma0"]
    if args.smoke and exp == "E6":
        config["epochs"] = 2

    run_dir = out_dir / "runs" / config["name"]
    if (run_dir / "metrics.json").exists():
        print(f"{config['name']}: already done, skipping")
        return
    print(f"{config['name']}:")
    summary = out_dir / "summary.csv"

    if exp == "E1":
        r = run_s1(config, x_train, y_train, x_val, y_val, run_dir, summary)
        print(f"  ours: train {r['train_acc']:.2%}  val {r['val_acc']:.2%}  "
              f"kernel {r['kernel_time_s']:.1f} s + SMO {r['smo_time_s']:.1f} s  "
              f"{r['n_sv']} SVs  KKT gap {r['kkt_gap']:.2e}")
        print(f"  SVC:  train {r['svc_train_acc']:.2%}  val {r['svc_val_acc']:.2%}  "
              f"fit {r['svc_train_time_s']:.1f} s  {r['svc_n_sv']} SVs")
        print(f"  max |f - f_SVC| on val {r['max_diff_f_val']:.2e}  "
              f"same predictions on val {r['agreement_val']:.2%}")
        return

    if exp in ["E2", "E3", "E4"]:
        x, y = x_train, y_train
        if args.smoke:
            keep = stratified_subset(y_train, SMOKE_SUBSET)
            x, y = x_train[keep], y_train[keep]
        elif args.subset:
            keep = stratified_subset(y_train, args.subset)
            x, y = x_train[keep], y_train[keep]
        r = run_svm(config, x, y, x_val, y_val, x_test, y_test, run_dir, summary)
    elif exp == "E5":
        r = run_svm(config, x_train, y_train, x_val, y_val, x_test, y_test, run_dir, summary)
    else:
        r = run_mlp(config, x_train, y_train, x_val, y_val, x_test, y_test, run_dir, summary)

    line = f"  -> train {r['train_acc']:.2%}  val {r['val_acc']:.2%}"
    if "test_acc" in r:
        line += f"  test {r['test_acc']:.2%}"
    line += f"  ({r['train_time_s']:.1f} s"
    if "converged" in r:
        line += f", {r['n_sv']} SVs, converged: {r['converged']}"
    print(line + ")")


def main():
    parser = argparse.ArgumentParser(description="Run the experiments E1-E6")
    parser.add_argument("--exp", nargs="+", required=True, help="e.g. --exp E1 E2, or --exp all")
    parser.add_argument("--subset", type=int,
                        help="train E2-E4 on a stratified subset of this size "
                             "(default: all 45,000 training images)")
    parser.add_argument("--smoke", action="store_true",
                        help=f"quick test: {SMOKE_TRAIN} training images ({SMOKE_SUBSET} for "
                             "E2-E4), 2 MLP epochs, into results_smoke/")
    args = parser.parse_args()

    if args.exp == ["all"]:
        names = list(EXPERIMENTS.keys())
    else:
        names = args.exp
    if args.smoke:
        out_dir = HERE / "results_smoke"
    else:
        out_dir = HERE / "results"

    data = load_data()
    x_train, y_train, x_val, y_val, x_test, y_test, info = data
    if args.smoke:
        keep = stratified_subset(y_train, SMOKE_TRAIN)
        data = (x_train[keep], y_train[keep], x_val, y_val, x_test, y_test, info)
    print(f"Train {data[0].shape}, validation {x_val.shape}, test {x_test.shape}")
    print(f"Features: {info['n_features']}, gamma0 = {info['gamma0']:.3e}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "data.json", "w") as f:
        json.dump(info, f, indent=2)

    for exp in names:
        if exp == "E5":
            entries = s5_entries(out_dir)
        else:
            entries = EXPERIMENTS[exp]
        print(f"=== {exp}: {len(entries)} runs ===")
        for entry in entries:
            run_entry(exp, entry, data, out_dir, args)
        if exp == "E6":
            run_entry(exp, weight_decay_entry(out_dir), data, out_dir, args)


if __name__ == "__main__":
    main()
