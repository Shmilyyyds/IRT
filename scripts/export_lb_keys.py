import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np


BENCHMARK_SCENARIOS = {
    "harness_arc_challenge_25": ("arc", "arc_prompts.csv", ""),
    "harness_hellaswag_10": ("hellaswag", "hellaswag_prompts.csv", ""),
    "harness_truthfulqa_mc_0": ("truthfulqa", "truthfulqa_prompts.csv", ""),
    "harness_winogrande_5": ("winogrande", "winogrande_prompts.csv", ""),
    "harness_gsm8k_5": ("gsm8k", "gsm8k_prompts.csv", ""),
}


def parse_scenario(scenario):
    prefix = "harness_hendrycksTest_"
    suffix = "_5"
    if scenario.startswith(prefix) and scenario.endswith(suffix):
        subject = scenario[len(prefix) : -len(suffix)]
        return "mmlu", f"mmlu_{subject}_prompts.csv", subject
    if scenario in BENCHMARK_SCENARIOS:
        return BENCHMARK_SCENARIOS[scenario]
    return "unknown", "", ""


def load_prompts(prompt_dir, prompt_file):
    if not prompt_file:
        return {}
    path = prompt_dir / prompt_file
    prompts = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            prompts[int(row["item"])] = row["prompt"]
    return prompts


def helm_model_name(model_name):
    name = model_name
    if name.startswith("open-llm-leaderboard/"):
        name = name.split("/", 1)[1]
    if name.startswith("details_"):
        name = name[len("details_") :]
    return name.replace("__", "/")


def fmt_score(value):
    if np.isnan(value):
        return ""
    return f"{value:.6f}"


def single_line_text(value):
    return str(value).replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\n")


def scenario_scores_by_model(lb_data, models):
    by_scenario = {}
    by_benchmark = {
        "arc": [],
        "gsm8k": [],
        "hellaswag": [],
        "mmlu": [],
        "truthfulqa": [],
        "winogrande": [],
    }
    all_blocks = []
    for scenario, payload in lb_data.items():
        correctness = np.asarray(payload["correctness"], dtype=float)
        scores = np.nanmean(correctness, axis=0)
        by_scenario[scenario] = scores
        benchmark, _, _ = parse_scenario(scenario)
        if benchmark in by_benchmark:
            by_benchmark[benchmark].append(correctness)
        all_blocks.append(correctness)

    benchmark_scores = {}
    for benchmark, blocks in by_benchmark.items():
        if blocks:
            benchmark_scores[benchmark] = np.nanmean(np.concatenate(blocks, axis=0), axis=0)
        else:
            benchmark_scores[benchmark] = np.full(len(models), np.nan)

    overall = np.nanmean(np.concatenate(all_blocks, axis=0), axis=0)
    return overall, benchmark_scores, by_scenario


def write_question_keys(lb_data, prompt_dir, out_path):
    fieldnames = [
        "col_index",
        "question_id",
        "benchmark",
        "scenario",
        "mmlu_subject",
        "scenario_item_index",
        "item",
        "prompt_file",
        "raw_question",
    ]
    rows = []
    col_index = 0
    prompt_cache = {}

    for scenario, payload in lb_data.items():
        correctness = np.asarray(payload["correctness"])
        benchmark, prompt_file, subject = parse_scenario(scenario)
        if prompt_file not in prompt_cache:
            prompt_cache[prompt_file] = load_prompts(prompt_dir, prompt_file)
        prompts = prompt_cache[prompt_file]

        for item_index in range(correctness.shape[0]):
            item = item_index + 1
            rows.append(
                {
                    "col_index": col_index,
                    "question_id": f"q{col_index:05d}",
                    "benchmark": benchmark,
                    "scenario": scenario,
                    "mmlu_subject": subject,
                    "scenario_item_index": item_index,
                    "item": item,
                    "prompt_file": prompt_file,
                    "raw_question": single_line_text(prompts.get(item, "")),
                }
            )
            col_index += 1

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_model_keys(lb_data, models, out_path):
    overall, benchmark_scores, scenario_scores = scenario_scores_by_model(lb_data, models)
    scenario_names = list(lb_data.keys())
    fieldnames = [
        "row_index",
        "model_name",
        "helm_model_name",
        "ctt_score",
        "helm_score",
        "flop",
        "arc_score",
        "gsm8k_score",
        "hellaswag_score",
        "mmlu_score",
        "truthfulqa_score",
        "winogrande_score",
    ] + [f"scenario_score:{scenario}" for scenario in scenario_names]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row_index, model in enumerate(models):
            row = {
                "row_index": row_index,
                "model_name": model,
                "helm_model_name": helm_model_name(model),
                "ctt_score": fmt_score(overall[row_index]),
                "helm_score": "",
                "flop": "",
                "arc_score": fmt_score(benchmark_scores["arc"][row_index]),
                "gsm8k_score": fmt_score(benchmark_scores["gsm8k"][row_index]),
                "hellaswag_score": fmt_score(benchmark_scores["hellaswag"][row_index]),
                "mmlu_score": fmt_score(benchmark_scores["mmlu"][row_index]),
                "truthfulqa_score": fmt_score(benchmark_scores["truthfulqa"][row_index]),
                "winogrande_score": fmt_score(benchmark_scores["winogrande"][row_index]),
            }
            for scenario in scenario_names:
                row[f"scenario_score:{scenario}"] = fmt_score(
                    scenario_scores[scenario][row_index]
                )
            writer.writerow(row)


def write_response_matrix(lb_data, models, out_path):
    item_by_model = np.concatenate(
        [np.asarray(payload["correctness"], dtype=np.uint8) for payload in lb_data.values()],
        axis=0,
    )
    model_by_item = item_by_model.T
    fieldnames = ["row_index", "model_name"] + [
        f"q{col_index:05d}" for col_index in range(model_by_item.shape[1])
    ]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for row_index, model in enumerate(models):
            writer.writerow([row_index, model] + model_by_item[row_index].astype(str).tolist())
    return model_by_item.shape


def export_lb_keys(lb_path, prompt_dir, out_dir):
    lb_path = Path(lb_path)
    prompt_dir = Path(prompt_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with lb_path.open("rb") as f:
        lb = pickle.load(f)

    lb_data = lb["data"]
    models = lb["models"]
    question_rows = write_question_keys(lb_data, prompt_dir, out_dir / "question_keys.csv")
    write_model_keys(lb_data, models, out_dir / "model_keys.csv")
    matrix_shape = write_response_matrix(lb_data, models, out_dir / "lb_response_matrix.csv")

    summary = {
        "lb_path": str(lb_path),
        "prompt_dir": str(prompt_dir),
        "out_dir": str(out_dir),
        "num_models": len(models),
        "num_questions": len(question_rows),
        "response_matrix_rows": matrix_shape[0],
        "response_matrix_columns": matrix_shape[1],
    }
    with (out_dir / "export_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Export lb.pickle into a model-by-question response matrix and key CSVs."
    )
    parser.add_argument(
        "--lb",
        default="tinyBenchmarks/tutorials/data/lb.pickle",
        help="Path to lb.pickle.",
    )
    parser.add_argument(
        "--prompt-dir",
        default="benchmark-data",
        help="Directory containing *_prompts.csv files.",
    )
    parser.add_argument(
        "--out-dir",
        default="results/lb_export",
        help="Directory for model_keys.csv, question_keys.csv, and lb_response_matrix.csv.",
    )
    args = parser.parse_args()
    summary = export_lb_keys(args.lb, args.prompt_dir, args.out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
