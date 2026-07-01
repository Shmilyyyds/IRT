from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


def audit_selection_frame(frame):
    duplicate = bad_budget = bad_weights = 0
    for row in frame.itertuples(index=False):
        selected = [int(value) for value in str(row.selected_items).split()]
        weights = [float(value) for value in str(row.weights).split()]
        duplicate += int(len(selected) != len(set(selected)))
        bad_budget += int(len(selected) != int(row.budget))
        bad_weights += int(not np.isclose(np.sum(weights), 1.0, atol=1e-6))
    return {
        "selection_units": int(len(frame)),
        "duplicate_anchor_units": duplicate,
        "bad_budget_units": bad_budget,
        "bad_weight_sum_units": bad_weights,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit a TinyBench anchor comparison run.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--expected-episodes", type=int)
    parser.add_argument("--expected-budgets")
    parser.add_argument("--expected-selection-seeds", type=int)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    selections = pd.read_csv(run_dir / "selections.csv")
    metrics = pd.read_csv(run_dir / "metrics.csv")
    audit = audit_selection_frame(selections)
    audit["metric_units"] = int(len(metrics))
    audit["duplicate_metric_unit_ids"] = int(metrics["unit_id"].duplicated().sum())
    defined = metrics[["mae", "rmse"]].to_numpy(dtype=float)
    audit["nonfinite_required_metrics"] = int((~np.isfinite(defined)).sum())
    optional = metrics[["spearman", "pairwise_delta2"]].to_numpy(dtype=float)
    audit["nonfinite_optional_rank_metrics"] = int((~np.isfinite(optional)).sum())
    audit["episodes_found"] = int(metrics["episode"].nunique())
    audit["budgets_found"] = sorted(metrics["budget"].unique().astype(int).tolist())
    audit["selection_seeds_found"] = int(metrics["selection_seed"].nunique())
    audit["expected_count_failures"] = 0
    if args.expected_episodes is not None:
        audit["expected_count_failures"] += int(
            audit["episodes_found"] != args.expected_episodes
        )
    if args.expected_budgets:
        expected_budgets = sorted(
            int(value) for value in args.expected_budgets.split(",") if value
        )
        audit["expected_count_failures"] += int(
            audit["budgets_found"] != expected_budgets
        )
    if args.expected_selection_seeds is not None:
        audit["expected_count_failures"] += int(
            audit["selection_seeds_found"] != args.expected_selection_seeds
        )
    audit["leakage_metadata_failures"] = 0
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        prepared = config.get("prepared_config", {})
        lambdas = config.get("lambda_config", {})
        audit["leakage_metadata_failures"] += int(
            prepared.get("outer_heldout_used_for_scaler") is not False
        )
        audit["leakage_metadata_failures"] += int(
            lambdas.get("outer_heldout_used") is not False
        )
    else:
        audit["leakage_metadata_failures"] += 1
    hard_keys = [
        "duplicate_anchor_units",
        "bad_budget_units",
        "bad_weight_sum_units",
        "duplicate_metric_unit_ids",
        "nonfinite_required_metrics",
        "expected_count_failures",
        "leakage_metadata_failures",
    ]
    audit["hard_failures"] = int(sum(audit[key] for key in hard_keys))
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if audit["hard_failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
