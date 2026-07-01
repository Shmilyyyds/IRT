from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted_sorted = np.maximum.accumulate(
        np.minimum(1.0, p_values[order] * (len(p_values) - np.arange(len(p_values))))
    )
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def paired_bootstrap(values, replicates, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.asarray(
        [values[rng.integers(0, len(values), len(values))].mean() for _ in range(replicates)]
    )
    return np.quantile(means, [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(description="Summarize TinyBench anchor comparisons.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--primary-budget", type=int, default=75)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--holm-correction", action="store_true")
    args = parser.parse_args()
    frame = pd.read_csv(Path(args.run_dir) / "metrics.csv")
    group_cols = [
        "episode",
        "evaluation_set",
        "selection_mode",
        "budget",
        "layer",
        "method",
        "estimator",
        "theta_setting",
    ]
    episodes = frame.groupby(group_cols, dropna=False)[
        ["mae", "rmse", "spearman", "pairwise_delta2"]
    ].mean().reset_index()
    summary_cols = group_cols[1:]
    summary = episodes.groupby(summary_cols, dropna=False)[
        ["mae", "rmse", "spearman", "pairwise_delta2"]
    ].agg(["mean", "std", "count"]).reset_index()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(out_dir / "episode_means.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    comparisons = []
    primary = episodes[
        (episodes.evaluation_set == "external")
        & (episodes.budget == args.primary_budget)
    ]
    for keys, group in primary.groupby(
        ["selection_mode", "layer", "estimator", "theta_setting"], dropna=False
    ):
        pivot = group.pivot(index="episode", columns="method", values=["mae", "spearman", "pairwise_delta2"])
        for metric in ["mae", "spearman", "pairwise_delta2"]:
            for reference in [
                "baseline",
                "joint_fit_official",
                "random",
                "random_baseline",
            ]:
                if (metric, "corrected") not in pivot or (metric, reference) not in pivot:
                    continue
                pair = pivot[[(metric, "corrected"), (metric, reference)]].dropna()
                differences = pair.iloc[:, 0] - pair.iloc[:, 1]
                interval = paired_bootstrap(differences, args.bootstrap_replicates)
                p_value = float(wilcoxon(differences).pvalue) if np.any(differences) else 1.0
                comparisons.append(
                    {
                        "selection_mode": keys[0],
                        "layer": keys[1],
                        "estimator": keys[2],
                        "theta_setting": keys[3],
                        "metric": metric,
                        "reference": reference,
                        "mean_difference": differences.mean(),
                        "ci_low": interval[0],
                        "ci_high": interval[1],
                        "p_value": p_value,
                    }
                )
    comparison_frame = pd.DataFrame(comparisons)
    if len(comparison_frame) and args.holm_correction:
        comparison_frame["holm_p_value"] = holm_adjust(comparison_frame["p_value"])
    comparison_frame.to_csv(out_dir / "paired_comparisons.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
