from pathlib import Path
import argparse
import csv
import json
import pickle
import shutil
import subprocess
import sys

import jsonlines
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "tinyBenchmarks" / "tutorials"
sys.path.insert(0, str(TUTORIALS))

from utils import create_responses, prepare_data, scenarios  # noqa: E402


DELTA = 0.02
DEFAULT_KS = "5,10,20,50"
DEFAULT_SEEDS = "0,1,2"


def parse_ints(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def mmlu_scores(y_mmlu, subscenario_local_positions):
    return np.mean(
        [y_mmlu[:, positions].mean(axis=1) for positions in subscenario_local_positions],
        axis=0,
    )


def create_irt_dataset(responses, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(path, mode="w") as writer:
        for row_id, row in enumerate(responses):
            writer.write(
                {
                    "subject_id": str(row_id),
                    "responses": {f"q{item_id}": int(value) for item_id, value in enumerate(row)},
                }
            )


def train_irt(dataset_path, model_dir, dim, epochs, lr, device):
    model_dir.mkdir(parents=True, exist_ok=True)
    done = model_dir / "best_parameters.json"
    if done.exists():
        return
    py_irt_exe = Path(sys.executable).parent / "Scripts" / "py-irt.exe"
    py_irt_cmd = str(py_irt_exe) if py_irt_exe.exists() else "py-irt"
    cmd = [
        py_irt_cmd,
        "train",
        "multidim_2pl",
        str(dataset_path),
        str(model_dir),
        "--dims",
        str(dim),
        "--lr",
        str(lr),
        "--epochs",
        str(epochs),
        "--device",
        device,
        "--priors",
        "hierarchical",
        "--seed",
        "42",
        "--deterministic",
        "--log-every",
        str(max(epochs, 1)),
    ]
    log_path = model_dir / "train.log"
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def load_irt_parameters(model_dir):
    with (model_dir / "best_parameters.json").open() as handle:
        params = json.load(handle)
    disc = np.asarray(params["disc"], dtype=float)
    diff = np.asarray(params["diff"], dtype=float)
    if diff.ndim == 1:
        diff = diff[:, None]
    return disc, diff


def item_probs(theta, disc, diff):
    return expit((disc * theta[None, :] - diff).sum(axis=1))


def fit_theta(responses, disc, diff, dim):
    responses = np.asarray(responses, dtype=float)

    def neg_log_like(theta):
        probs = np.clip(item_probs(theta, disc, diff), 1e-10, 1 - 1e-10)
        return -np.sum(responses * np.log(probs) + (1 - responses) * np.log(1 - probs))

    return minimize(neg_log_like, np.zeros(dim), method="BFGS").x


def select_irt_anchors(disc, diff, n_anchors, seed):
    embedding = np.hstack([disc, diff])
    kmeans = KMeans(n_clusters=n_anchors, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(embedding)
    anchors = []
    weights = []
    for cluster_id in range(n_anchors):
        members = np.flatnonzero(labels == cluster_id)
        center = kmeans.cluster_centers_[cluster_id]
        distances = np.linalg.norm(embedding[members] - center, axis=1)
        anchors.append(int(members[int(np.argmin(distances))]))
        weights.append(float(len(members)))
    anchors = np.asarray(anchors, dtype=int)
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return anchors, weights


def pairwise_acc_delta(true_scores, pred_scores, delta=DELTA):
    total = 0
    correct = 0
    for i in range(len(true_scores)):
        true_diff = true_scores[i + 1 :] - true_scores[i]
        pred_diff = pred_scores[i + 1 :] - pred_scores[i]
        mask = (np.abs(true_diff) > 0) & (np.abs(true_diff) < delta)
        total += int(mask.sum())
        correct += int(np.sum(np.sign(true_diff[mask]) == np.sign(pred_diff[mask])))
    return correct / total if total else np.nan, total


def auc_or_nan(y_true, y_score):
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_score))


def evaluate_subset(y_test, full_scores, disc, diff, selected, weights, method):
    dim = disc.shape[1]
    selected = np.asarray(selected, dtype=int)
    eval_items = np.setdiff1d(np.arange(y_test.shape[1]), selected, assume_unique=False)

    raw_scores = y_test[:, selected] @ weights
    if method == "raw":
        pred_scores = raw_scores
        auc = np.nan
    else:
        thetas = np.vstack(
            [fit_theta(y_test[row, selected], disc[selected], diff[selected], dim) for row in range(y_test.shape[0])]
        )
        probs = np.vstack([item_probs(theta, disc, diff) for theta in thetas])
        pirt_lambda = len(selected) / y_test.shape[1]
        pirt_scores = pirt_lambda * raw_scores + (1 - pirt_lambda) * probs[:, eval_items].mean(axis=1)
        pred_scores = pirt_scores
        auc = auc_or_nan(y_test[:, eval_items], probs[:, eval_items])

    spearman = float(spearmanr(full_scores, pred_scores).statistic)
    pairwise, n_pairs = pairwise_acc_delta(full_scores, pred_scores)
    return {
        "spearman": spearman,
        "pairwise_delta2": pairwise,
        "auc": auc,
        "n_pairs_delta2": n_pairs,
    }


def append_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames = [
        "k",
        "seed",
        "dim",
        "epochs",
        "subset_type",
        "method",
        "spearman",
        "pairwise_delta2",
        "auc",
        "n_pairs_delta2",
    ]
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def existing_keys(path):
    if not path.exists():
        return set()
    with path.open(newline="") as handle:
        return {
            (int(row["k"]), int(row["seed"]), row["subset_type"], row["method"])
            for row in csv.DictReader(handle)
        }


def dim_for_k(k):
    if k <= 10:
        return 1
    return 2


def print_summary(path):
    import pandas as pd

    df = pd.read_csv(path)
    summary = (
        df.groupby(["k", "subset_type", "method"])[["spearman", "pairwise_delta2", "auc"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", default=DEFAULT_KS)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--subset-size", type=int, default=100)
    parser.add_argument("--out", default=str(ROOT / "results" / "pilot_limited_train_mmlu.csv"))
    parser.add_argument("--work-dir", default=str(ROOT / "results" / "pilot_limited_train_mmlu_work"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    work_dir = Path(args.work_dir)
    if args.force and out_path.exists():
        out_path.unlink()
    completed = existing_keys(out_path)

    with (TUTORIALS / "data" / "lb.pickle").open("rb") as handle:
        data = pickle.load(handle)
    scenarios_position, subscenarios_position = prepare_data(scenarios, data)
    y = create_responses(scenarios, data)
    mmlu_global = np.asarray(scenarios_position["mmlu"], dtype=int)
    y_mmlu = y[:, mmlu_global].astype(int)

    global_to_local = {int(global_idx): local_idx for local_idx, global_idx in enumerate(mmlu_global)}
    subscenario_local_positions = [
        np.asarray([global_to_local[int(idx)] for idx in subscenarios_position["mmlu"][sub]], dtype=int)
        for sub in scenarios["mmlu"]
    ]

    y_test = y_mmlu[:100]
    y_pool = y_mmlu[100:]
    full_scores = mmlu_scores(y_test, subscenario_local_positions)

    for k in parse_ints(args.ks):
        dim = dim_for_k(k)
        for seed in parse_ints(args.seeds):
            needed = {
                (k, seed, "irt_anchor", "raw"),
                (k, seed, "irt_anchor", "pirt"),
                (k, seed, "random", "raw"),
                (k, seed, "random", "pirt"),
            }
            if needed.issubset(completed):
                print(f"skip k={k} seed={seed}: already complete")
                continue

            rng = np.random.default_rng(seed)
            train_rows = rng.choice(np.arange(y_pool.shape[0]), size=k, replace=False)
            train_matrix = y_pool[train_rows]

            run_dir = work_dir / f"k{k}_seed{seed}_d{dim}_e{args.epochs}"
            dataset_path = run_dir / "irt_dataset.jsonlines"
            model_dir = run_dir / "irt_model"
            if args.force and run_dir.exists():
                shutil.rmtree(run_dir)
            if not dataset_path.exists():
                create_irt_dataset(train_matrix, dataset_path)
            print(f"training/evaluating k={k} seed={seed} dim={dim} epochs={args.epochs} device={args.device}")
            train_irt(dataset_path, model_dir, dim, args.epochs, args.lr, args.device)
            disc, diff = load_irt_parameters(model_dir)

            irt_selected, irt_weights = select_irt_anchors(disc, diff, args.subset_size, seed)
            random_selected = rng.choice(np.arange(y_test.shape[1]), size=args.subset_size, replace=False)
            random_weights = np.ones(args.subset_size) / args.subset_size

            rows = []
            for subset_type, selected, weights in [
                ("irt_anchor", irt_selected, irt_weights),
                ("random", random_selected, random_weights),
            ]:
                for method in ["raw", "pirt"]:
                    metrics = evaluate_subset(y_test, full_scores, disc, diff, selected, weights, method)
                    rows.append(
                        {
                            "k": k,
                            "seed": seed,
                            "dim": dim,
                            "epochs": args.epochs,
                            "subset_type": subset_type,
                            "method": method,
                            **metrics,
                        }
                    )
            append_rows(out_path, rows)
            completed.update((int(row["k"]), int(row["seed"]), row["subset_type"], row["method"]) for row in rows)

    print(f"wrote {out_path}")
    print_summary(out_path)


if __name__ == "__main__":
    main()
