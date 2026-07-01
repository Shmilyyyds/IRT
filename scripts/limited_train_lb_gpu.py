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
DEFAULT_KS = "5,10,20,50,100,200,295"
DEFAULT_SEEDS = "0,1,2,3,4,5,6,7,8,9"
DEFAULT_DIMS = "5,10"


def parse_ints(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_floats(text):
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def effective_dims_for_k(k, requested_dims, policy):
    if policy == "fixed":
        return requested_dims
    if k <= 10:
        return [1, 2]
    if k <= 20:
        return [1, 2, 5]
    if k <= 50:
        return [2, 5]
    return requested_dims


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


def train_irt(dataset_path, model_dir, dim, epochs, lr, device, retry_lrs):
    model_dir.mkdir(parents=True, exist_ok=True)
    if (model_dir / "best_parameters.json").exists():
        return
    shutil.rmtree(model_dir)
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    py_irt_exe = Path(sys.executable).parent / "Scripts" / "py-irt.exe"
    py_irt_cmd = str(py_irt_exe) if py_irt_exe.exists() else "py-irt"
    candidate_lrs = []
    for candidate in [lr] + retry_lrs:
        if candidate not in candidate_lrs:
            candidate_lrs.append(candidate)

    failures = []
    for attempt, attempt_lr in enumerate(candidate_lrs):
        lr_tag = str(attempt_lr).replace(".", "p")
        attempt_dir = model_dir.parent / f"{model_dir.name}_attempt{attempt}_lr{lr_tag}"
        if attempt_dir.exists() and not (attempt_dir / "best_parameters.json").exists():
            shutil.rmtree(attempt_dir)
        if not (attempt_dir / "best_parameters.json").exists():
            attempt_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                py_irt_cmd,
                "train",
                "multidim_2pl",
                str(dataset_path),
                str(attempt_dir),
                "--dims",
                str(dim),
                "--lr",
                str(attempt_lr),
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
            with (attempt_dir / "train.log").open("w", encoding="utf-8", errors="replace") as log:
                try:
                    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
                except subprocess.CalledProcessError as exc:
                    failures.append((attempt_lr, exc.returncode, attempt_dir / "train.log"))
                    continue
        if (attempt_dir / "best_parameters.json").exists():
            if model_dir.exists():
                shutil.rmtree(model_dir)
            shutil.copytree(attempt_dir, model_dir)
            with (model_dir / "successful_lr.txt").open("w") as handle:
                handle.write(str(attempt_lr))
            return

    message = "\n".join(
        f"lr={attempt_lr} exit={returncode} log={log_path}"
        for attempt_lr, returncode, log_path in failures
    )
    raise RuntimeError(f"py-irt training failed for {model_dir} after retries:\n{message}")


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


def fit_theta(responses, disc, diff):
    dim = disc.shape[1]
    responses = np.asarray(responses, dtype=float)

    def neg_log_like(theta):
        probs = np.clip(item_probs(theta, disc, diff), 1e-10, 1 - 1e-10)
        return -np.sum(responses * np.log(probs) + (1 - responses) * np.log(1 - probs))

    return minimize(neg_log_like, np.zeros(dim), method="BFGS").x


def build_balance_weights(y, scenarios_position, subscenarios_position):
    weights = np.ones(y.shape[1])
    n_items = len(scenarios_position["mmlu"])
    n_subscenarios = len(scenarios["mmlu"])
    for subscenario in scenarios["mmlu"]:
        item_positions = subscenarios_position["mmlu"][subscenario]
        weights[item_positions] = n_items / (n_subscenarios * len(item_positions))
    return weights


def binarize_like_tutorial(y, train_rows, scenarios_position):
    y_bin = np.zeros(y.shape)
    thresholds = {}
    grid = np.linspace(0.01, 0.99, 100)
    y_train = y[train_rows]
    for scenario in scenarios:
        ind = scenarios_position[scenario]
        errors = [
            np.mean(np.abs((y_train[:, ind] > c).mean(axis=1) - y_train[:, ind].mean(axis=1)))
            for c in grid
        ]
        threshold = float(grid[int(np.argmin(errors))])
        thresholds[scenario] = threshold
        y_bin[:, ind] = (y[:, ind] > threshold).astype(int)
    return y_bin, thresholds


def true_scores_by_scenario(y_test, balance_weights, scenarios_position):
    return {
        scenario: (balance_weights * y_test)[:, scenarios_position[scenario]].mean(axis=1)
        for scenario in scenarios
    }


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


def scenario_metrics(true_scores, pred_scores):
    pairwise, n_pairs = pairwise_acc_delta(true_scores, pred_scores)
    return {
        "mae": float(np.mean(np.abs(pred_scores - true_scores))),
        "spearman": float(spearmanr(true_scores, pred_scores).statistic),
        "pairwise_delta2": pairwise,
        "n_pairs_delta2": n_pairs,
    }


def select_irt_anchors_for_scenario(disc, diff, item_indices, n_anchors, seed):
    item_indices = np.asarray(item_indices, dtype=int)
    embedding = np.hstack([disc[item_indices], diff[item_indices]])
    kmeans = KMeans(n_clusters=n_anchors, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(embedding)
    selected = []
    weights = []
    for cluster_id in range(n_anchors):
        members = np.flatnonzero(labels == cluster_id)
        center = kmeans.cluster_centers_[cluster_id]
        distances = np.linalg.norm(embedding[members] - center, axis=1)
        selected.append(int(item_indices[members[int(np.argmin(distances))]]))
        weights.append(float(len(members)))
    weights = np.asarray(weights, dtype=float)
    return np.asarray(selected, dtype=int), weights / weights.sum()


def random_weights(selected, balance_weights):
    weights = balance_weights[selected].astype(float)
    return weights / weights.sum()


def select_subsets(disc, diff, y_shape, scenarios_position, balance_weights, subset_size, seed):
    rng = np.random.default_rng(seed)
    subsets = {"irt_anchor": {}, "random": {}}
    for scenario in scenarios:
        scenario_items = np.asarray(scenarios_position[scenario], dtype=int)
        irt_selected, irt_weights = select_irt_anchors_for_scenario(
            disc, diff, scenario_items, subset_size, seed
        )
        random_selected = rng.choice(scenario_items, size=subset_size, replace=False)
        subsets["irt_anchor"][scenario] = (irt_selected, irt_weights)
        subsets["random"][scenario] = (
            random_selected,
            random_weights(random_selected, balance_weights),
        )
    return subsets


def flatten_selected(subset_by_scenario):
    return np.hstack([subset_by_scenario[scenario][0] for scenario in scenarios]).astype(int)


def estimate_thetas(y_bin_test, selected, disc, diff):
    return np.vstack(
        [fit_theta(y_bin_test[row, selected], disc[selected], diff[selected]) for row in range(y_bin_test.shape[0])]
    )


def pirt_scores_for_scenario(y_test, probs, selected, scenario_items, balance_weights):
    selected = np.asarray(selected, dtype=int)
    scenario_items = np.asarray(scenario_items, dtype=int)
    unseen = np.setdiff1d(scenario_items, selected, assume_unique=False)
    data_part = (balance_weights * y_test)[:, selected].mean(axis=1)
    irt_part = (balance_weights[unseen] * probs[:, unseen]).mean(axis=1)
    pirt_lambda = len(selected) / len(scenario_items)
    return pirt_lambda * data_part + (1 - pirt_lambda) * irt_part


def evaluate_subset_type(
    y_test,
    y_bin_test,
    true_scores,
    disc,
    diff,
    subset_by_scenario,
    scenarios_position,
    balance_weights,
    lambdas,
):
    selected_all = flatten_selected(subset_by_scenario)
    thetas = estimate_thetas(y_bin_test, selected_all, disc, diff)
    probs = np.vstack([item_probs(theta, disc, diff) for theta in thetas])

    rows = []
    for scenario in scenarios:
        selected, raw_weights = subset_by_scenario[scenario]
        scenario_items = np.asarray(scenarios_position[scenario], dtype=int)
        raw_scores = y_test[:, selected] @ raw_weights
        pirt_scores = pirt_scores_for_scenario(
            y_test, probs, selected, scenario_items, balance_weights
        )
        gpirt_scores = lambdas[scenario] * raw_scores + (1 - lambdas[scenario]) * pirt_scores
        eval_items = np.setdiff1d(scenario_items, selected, assume_unique=False)
        auc = auc_or_nan(y_bin_test[:, eval_items], probs[:, eval_items])
        for method, pred_scores, method_auc in [
            ("raw", raw_scores, np.nan),
            ("pirt", pirt_scores, auc),
            ("gpirt", gpirt_scores, auc),
        ]:
            metrics = scenario_metrics(true_scores[scenario], pred_scores)
            metrics["auc"] = method_auc
            rows.append((scenario, method, metrics))
    return rows


def validation_split_indices(n_train):
    val_ind = list(range(0, n_train, 5))
    if len(val_ind) == n_train and n_train > 1:
        val_ind = [0]
    train_ind = [i for i in range(n_train) if i not in val_ind]
    if not train_ind:
        train_ind = val_ind
    return train_ind, val_ind


def validation_errors(y_raw_train, y_bin_train, disc, diff, scenarios_position, balance_weights):
    train_ind, val_ind = validation_split_indices(y_bin_train.shape[0])
    seen_items = list(range(0, y_bin_train.shape[1], 2))
    unseen_items = list(range(1, y_bin_train.shape[1], 2))
    thetas = np.vstack(
        [
            fit_theta(y_bin_train[j, seen_items], disc[seen_items], diff[seen_items])
            for j in val_ind
        ]
    )
    probs = np.vstack([item_probs(theta, disc, diff) for theta in thetas])
    errors_by_scenario = []
    for scenario in scenarios:
        scenario_unseen = [i for i in unseen_items if i in scenarios_position[scenario]]
        pred = (balance_weights[scenario_unseen] * probs[:, scenario_unseen]).mean(axis=1)
        true = y_raw_train[val_ind][:, scenario_unseen].mean(axis=1)
        errors_by_scenario.append(float(np.mean(np.abs(pred - true))))
    return errors_by_scenario


def choose_dimension_and_lambdas(
    y_raw_train,
    y_bin_train,
    train_rows,
    dims,
    run_dir,
    epochs,
    lr,
    device,
    retry_lrs,
    scenarios_position,
    balance_weights,
    subset_size,
):
    train_ind, _ = validation_split_indices(y_bin_train.shape[0])
    val_dataset = run_dir / "irt_val_dataset.jsonlines"
    if not val_dataset.exists():
        create_irt_dataset(y_bin_train[train_ind], val_dataset)

    dim_errors = []
    dim_errors_by_scenario = []
    for dim in dims:
        model_dir = run_dir / f"irt_val_model_d{dim}"
        train_irt(val_dataset, model_dir, dim, epochs, lr, device, retry_lrs)
        disc, diff = load_irt_parameters(model_dir)
        errors = validation_errors(
            y_raw_train, y_bin_train, disc, diff, scenarios_position, balance_weights
        )
        dim_errors_by_scenario.append(errors)
        dim_errors.append(float(np.mean(errors)))

    best_idx = int(np.argmin(dim_errors))
    best_dim = int(dims[best_idx])
    best_errors = dim_errors_by_scenario[best_idx]

    lambdas = {}
    for scenario, bias in zip(scenarios, best_errors):
        scenario_items = scenarios_position[scenario]
        variance = float(np.var(y_raw_train[:, scenario_items], axis=1).mean())
        lambdas[scenario] = (bias**2) / (variance / (4 * subset_size) + bias**2)
    return best_dim, lambdas, dim_errors, dim_errors_by_scenario


def append_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames = [
        "k",
        "seed",
        "dim",
        "epochs",
        "scenario",
        "subset_type",
        "method",
        "lambda",
        "mae",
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
            (
                int(row["k"]),
                int(row["seed"]),
                row["scenario"],
                row["subset_type"],
                row["method"],
            )
            for row in csv.DictReader(handle)
        }


def print_summary(path):
    import pandas as pd

    df = pd.read_csv(path)
    summary = (
        df.groupby(["k", "subset_type", "method"])[
            ["mae", "spearman", "pairwise_delta2", "auc"]
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", default=DEFAULT_KS)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--dims", default=DEFAULT_DIMS)
    parser.add_argument(
        "--dim-policy",
        choices=["auto", "fixed"],
        default="auto",
        help="auto caps IRT dimensions for small k to avoid unstable high-dimensional fits.",
    )
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument(
        "--retry-lrs",
        default="0.03,0.01,0.003",
        help="Comma-separated learning rates to try if py-irt fails with --lr.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--subset-size", type=int, default=100)
    parser.add_argument("--out", default=str(ROOT / "results" / "limited_train_lb_gpu.csv"))
    parser.add_argument("--work-dir", default=str(ROOT / "results" / "limited_train_lb_gpu_work"))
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
    balance_weights = build_balance_weights(y, scenarios_position, subscenarios_position)
    y_test = y[:100]
    pool_rows = np.arange(100, y.shape[0])
    true_scores = true_scores_by_scenario(y_test, balance_weights, scenarios_position)
    requested_dims = parse_ints(args.dims)

    for k in parse_ints(args.ks):
        dims = effective_dims_for_k(k, requested_dims, args.dim_policy)
        for seed in parse_ints(args.seeds):
            needed = {
                (k, seed, scenario, subset_type, method)
                for scenario in scenarios
                for subset_type in ["irt_anchor", "random"]
                for method in ["raw", "pirt", "gpirt"]
            }
            if needed.issubset(completed):
                print(f"skip k={k} seed={seed}: already complete")
                continue

            rng = np.random.default_rng(seed)
            train_rows = rng.choice(pool_rows, size=k, replace=False)
            y_bin, thresholds = binarize_like_tutorial(y, train_rows, scenarios_position)
            y_raw_train = y[train_rows]
            y_bin_train = y_bin[train_rows].astype(int)
            y_bin_test = y_bin[:100].astype(int)

            run_dir = work_dir / f"k{k}_seed{seed}_dims{'-'.join(map(str, dims))}_e{args.epochs}"
            if args.force and run_dir.exists():
                shutil.rmtree(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            with (run_dir / "thresholds.json").open("w") as handle:
                json.dump(thresholds, handle, indent=2)

            print(
                f"training/evaluating k={k} seed={seed} dims={dims} "
                f"epochs={args.epochs} device={args.device}"
            )
            best_dim, lambdas, dim_errors, dim_errors_by_scenario = choose_dimension_and_lambdas(
                y_raw_train,
                y_bin_train,
                train_rows,
                dims,
                run_dir,
                args.epochs,
                args.lr,
                args.device,
                parse_floats(args.retry_lrs),
                scenarios_position,
                balance_weights,
                args.subset_size,
            )
            with (run_dir / "validation.json").open("w") as handle:
                json.dump(
                    {
                        "dims": dims,
                        "dim_errors": dim_errors,
                        "dim_errors_by_scenario": dim_errors_by_scenario,
                        "best_dim": best_dim,
                        "lambdas": lambdas,
                    },
                    handle,
                    indent=2,
                )

            full_dataset = run_dir / "irt_dataset.jsonlines"
            if not full_dataset.exists():
                create_irt_dataset(y_bin_train, full_dataset)
            model_dir = run_dir / f"irt_model_d{best_dim}"
            train_irt(
                full_dataset,
                model_dir,
                best_dim,
                args.epochs,
                args.lr,
                args.device,
                parse_floats(args.retry_lrs),
            )
            disc, diff = load_irt_parameters(model_dir)

            subsets = select_subsets(
                disc,
                diff,
                y.shape,
                scenarios_position,
                balance_weights,
                args.subset_size,
                seed,
            )

            rows = []
            for subset_type, subset_by_scenario in subsets.items():
                evaluated = evaluate_subset_type(
                    y_test,
                    y_bin_test,
                    true_scores,
                    disc,
                    diff,
                    subset_by_scenario,
                    scenarios_position,
                    balance_weights,
                    lambdas,
                )
                for scenario, method, metrics in evaluated:
                    rows.append(
                        {
                            "k": k,
                            "seed": seed,
                            "dim": best_dim,
                            "epochs": args.epochs,
                            "scenario": scenario,
                            "subset_type": subset_type,
                            "method": method,
                            "lambda": lambdas[scenario],
                            **metrics,
                        }
                    )
            append_rows(out_path, rows)
            completed.update(
                (
                    int(row["k"]),
                    int(row["seed"]),
                    row["scenario"],
                    row["subset_type"],
                    row["method"],
                )
                for row in rows
            )

    print(f"wrote {out_path}")
    print_summary(out_path)


if __name__ == "__main__":
    main()
