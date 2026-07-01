from pathlib import Path
import argparse

import pandas as pd


METHOD_LABELS = {
    "baseline": "Baseline",
    "joint_fit_official": "Joint-fit",
    "corrected": "Corrected",
    "random": "Random",
    "oracle": "Oracle",
}
METHOD_ORDER = ["Baseline", "Joint-fit", "Corrected", "Random", "Oracle"]
METRICS = ["mae", "spearman", "pairwise_delta2"]


def build_metric_table(frame, selection_mode, metric):
    required = {
        "episode",
        "evaluation_set",
        "selection_mode",
        "budget",
        "layer",
        "method",
        "estimator",
        metric,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"metrics.csv is missing columns: {sorted(missing)}")
    selected = frame[
        (frame["evaluation_set"] == "external")
        & (frame["selection_mode"] == selection_mode)
        & (frame["layer"] == "A")
        & (frame["estimator"] == "cluster_weighted_raw")
        & frame["method"].isin(METHOD_LABELS)
    ].copy()
    if selected.empty:
        raise ValueError(f"No primary Layer A rows found for {selection_mode}.")
    episode_means = (
        selected.groupby(["episode", "budget", "method"], as_index=False)[metric].mean()
    )
    table = episode_means.groupby(["budget", "method"])[metric].mean().unstack()
    table = table.rename(columns=METHOD_LABELS)
    return table.reindex(columns=METHOD_ORDER)


def markdown_table(table, digits):
    display = table.reset_index().rename(columns={"budget": "题量"})
    columns = list(display.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in display.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.{digits}f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create the final external Layer A cluster-weighted Global/Stratified "
            "MAE, Spearman, and PairwiseAcc tables."
        )
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--digits", type=int, default=4)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(run_dir / "metrics.csv")
    sections = [
        "# TinyBench Layer A 最终结果表",
        "",
        "口径：external、Layer A、cluster_weighted_raw；MAE 越低越好，"
        "Spearman 与 PairwiseAcc 越高越好。",
    ]
    metric_titles = {
        "mae": "MAE",
        "spearman": "Spearman",
        "pairwise_delta2": "PairwiseAcc_delta<2%",
    }
    for mode in ["global", "stratified"]:
        for metric in METRICS:
            table = build_metric_table(frame, mode, metric)
            table.to_csv(out_dir / f"{mode}_{metric}.csv")
            sections.extend(
                [
                    "",
                    f"## {mode.title()}：{metric_titles[metric]}",
                    "",
                    markdown_table(table, args.digits),
                ]
            )
    report = "\n".join(sections) + "\n"
    (out_dir / "tables.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
