import argparse
import json
import sys
from pathlib import Path

import jsonlines
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "tinyBenchmarks" / "tutorials"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TUTORIALS))

from utils import prepare_data, scenarios  # noqa: E402
from scripts.limited_train_lb_gpu import train_irt  # noqa: E402


def make_response_holdout(shape, holdout_fraction, seed):
    n_models, n_items = shape
    if n_models < 2:
        raise ValueError("Response holdout requires at least two models.")
    rng = np.random.default_rng(seed)
    holdout = rng.random(shape) < holdout_fraction

    # Every model must retain training and held-out responses.
    for model in range(n_models):
        if holdout[model].all():
            holdout[model, rng.integers(n_items)] = False
        if not holdout[model].any():
            candidates = np.flatnonzero((~holdout).sum(axis=0) > 1)
            holdout[model, rng.choice(candidates)] = True

    # Item parameters cannot be learned if every model response is held out.
    for item in np.flatnonzero((~holdout).sum(axis=0) == 0):
        model = rng.integers(n_models)
        holdout[model, item] = False

    return ~holdout, holdout


def load_dense_dataset(path):
    rows = list(jsonlines.open(path))
    item_names = list(rows[0]["responses"].keys())
    responses = np.asarray(
        [[row["responses"][item] for item in item_names] for row in rows], dtype=int
    )
    return rows, item_names, responses


def write_sparse_dataset(rows, item_names, responses, train_mask, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(path, mode="w") as writer:
        for model, row in enumerate(rows):
            writer.write(
                {
                    "subject_id": row["subject_id"],
                    "responses": {
                        item: int(responses[model, item_index])
                        for item_index, item in enumerate(item_names)
                        if train_mask[model, item_index]
                    },
                }
            )


def load_aligned_parameters(path, subject_ids, item_names):
    with path.open() as handle:
        params = json.load(handle)
    ability = np.asarray(params["ability"], dtype=float)
    disc = np.asarray(params["disc"], dtype=float)
    diff = np.asarray(params["diff"], dtype=float)
    if diff.ndim == 1:
        diff = diff[:, None]

    saved_subjects = [params["subject_ids"][str(i)] for i in range(len(ability))]
    saved_items = [params["item_ids"][str(i)] for i in range(len(disc))]
    subject_order = [saved_subjects.index(subject) for subject in subject_ids]
    item_order = [saved_items.index(item) for item in item_names]
    return ability[subject_order], disc[item_order], diff[item_order]


def auc_or_nan(labels, scores):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return np.nan
    return float(roc_auc_score(labels, scores))


def evaluate_auc(responses, probabilities, mask, scenario_positions):
    rows = [
        {
            "group": "pooled",
            "n_responses": int(mask.sum()),
            "positive_rate": float(responses[mask].mean()),
            "auc": auc_or_nan(responses[mask], probabilities[mask]),
        }
    ]
    for model in range(responses.shape[0]):
        model_mask = mask[model]
        rows.append(
            {
                "group": f"model:{model}",
                "n_responses": int(model_mask.sum()),
                "positive_rate": float(responses[model, model_mask].mean()),
                "auc": auc_or_nan(
                    responses[model, model_mask], probabilities[model, model_mask]
                ),
            }
        )
    for scenario, positions in scenario_positions.items():
        scenario_mask = mask[:, positions]
        scenario_labels = responses[:, positions][scenario_mask]
        scenario_probs = probabilities[:, positions][scenario_mask]
        rows.append(
            {
                "group": f"scenario:{scenario}",
                "n_responses": int(scenario_mask.sum()),
                "positive_rate": float(scenario_labels.mean()),
                "auc": auc_or_nan(scenario_labels, scenario_probs),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dim", type=int)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--retry-lrs", default="0.03,0.01,0.003")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    dataset_path = run_dir / "irt_dataset.jsonlines"
    rows, item_names, responses = load_dense_dataset(dataset_path)
    train_mask, holdout_mask = make_response_holdout(
        responses.shape, args.holdout_fraction, args.seed
    )

    with (TUTORIALS / "data" / "lb.pickle").open("rb") as handle:
        import pickle

        lb = pickle.load(handle)
    scenario_positions, _ = prepare_data(scenarios, lb)

    if args.dim is None:
        with (run_dir / "validation.json").open() as handle:
            dim = int(json.load(handle)["best_dim"])
    else:
        dim = args.dim

    output_dir = run_dir / f"response_holdout_seed{args.seed}_p{args.holdout_fraction:g}"
    output_dir.mkdir(parents=True, exist_ok=True)
    sparse_path = output_dir / "irt_dataset_train_sparse.jsonlines"
    model_dir = output_dir / f"irt_model_d{dim}"
    if args.force and model_dir.exists():
        import shutil

        shutil.rmtree(model_dir)
    write_sparse_dataset(rows, item_names, responses, train_mask, sparse_path)
    train_irt(
        sparse_path,
        model_dir,
        dim,
        args.epochs,
        args.lr,
        args.device,
        [float(x) for x in args.retry_lrs.split(",") if x],
    )

    subject_ids = [row["subject_id"] for row in rows]
    ability, disc, diff = load_aligned_parameters(
        model_dir / "best_parameters.json", subject_ids, item_names
    )
    probabilities = expit(ability @ disc.T - diff.sum(axis=1)[None, :])

    train_results = evaluate_auc(responses, probabilities, train_mask, scenario_positions)
    holdout_results = evaluate_auc(
        responses, probabilities, holdout_mask, scenario_positions
    )
    results = pd.DataFrame(
        [{"split": "train", **row} for row in train_results]
        + [{"split": "holdout", **row} for row in holdout_results]
    )
    results.to_csv(output_dir / "response_auc.csv", index=False)

    summary = {
        "shape": list(responses.shape),
        "dim": dim,
        "holdout_fraction_requested": args.holdout_fraction,
        "train_responses": int(train_mask.sum()),
        "holdout_responses": int(holdout_mask.sum()),
        "holdout_fraction_actual": float(holdout_mask.mean()),
        "train_pooled_auc": train_results[0]["auc"],
        "holdout_pooled_auc": holdout_results[0]["auc"],
    }
    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    print(results[results["group"].str.startswith(("pooled", "scenario:"))].to_string(index=False))


if __name__ == "__main__":
    main()
