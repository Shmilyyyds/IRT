from pathlib import Path
import argparse
import csv
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

try:
    from scripts.evaluate_residual_prediction_metrics import evaluation_model_indices
    from scripts.tinybench_official_adapter import (
        equal_benchmark_allocations,
        fit_scaler,
        global_balanced_item_weights,
        gpirt_scores,
        item_representation,
        joint_fit_official_representation,
        official_fit_theta,
        official_probabilities,
        pirt_scores,
        score_metrics,
        select_global_balanced_random,
        select_official_anchors,
        select_stratified_random,
        transform_representation,
    )
except ImportError:
    from evaluate_residual_prediction_metrics import evaluation_model_indices
    from tinybench_official_adapter import (
        equal_benchmark_allocations,
        fit_scaler,
        global_balanced_item_weights,
        gpirt_scores,
        item_representation,
        joint_fit_official_representation,
        official_fit_theta,
        official_probabilities,
        pirt_scores,
        score_metrics,
        select_global_balanced_random,
        select_official_anchors,
        select_stratified_random,
        transform_representation,
    )


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE_DIR = ROOT / "tinyBenchmarks/tutorials/data/oracle_2d_global400_filtered"
DEFAULT_RESPONSES = ROOT / "data/global_selected_400_data_wide_filtered.csv"
DEFAULT_PARAMETERS = (
    ROOT
    / "results/residual_model_llama_embedding_fixed_consistent/corrected_irt_parameters"
)
DEFAULT_EXPERIMENT_DIR = ROOT / "results/residual_experiment_no_text_pyirt"
BENCHMARKS = ["arc", "gsm8k", "hellaswag", "mmlu", "truthfulqa", "winogrande"]


def parse_int_spec(text):
    values = []
    for token in str(text).split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            start, stop = (int(value) for value in token.split(":", 1))
            values.extend(range(start, stop + 1))
        else:
            values.append(int(token))
    return values


def official_lambda(bias, variance, budget):
    bias_sq = float(bias) ** 2
    denominator = float(variance) / (4.0 * int(budget)) + bias_sq
    return bias_sq / denominator if denominator else 0.0


def parameter_sets_from_episode(payload):
    return {
        name: (
            np.asarray(payload[f"{name}_disc"], dtype=np.float64),
            np.asarray(payload[f"{name}_diff"], dtype=np.float64),
        )
        for name in ["baseline", "corrected", "oracle"]
    }


def load_joint_fit_representation(payload, expected_item_keys):
    item_keys = np.asarray(payload["item_keys"]).astype(str)
    if not np.array_equal(item_keys, np.asarray(expected_item_keys).astype(str)):
        raise ValueError("Joint-fit item key order does not match corrected episode item key order.")
    return joint_fit_official_representation(
        payload["joint_disc"],
        payload["joint_diff"],
    )


def expected_metric_unit_ids(
    episode,
    mode,
    budget,
    seed,
    evaluation_set,
    layers,
    theta_settings,
    layer_a_sources=None,
):
    valid_theta = [
        setting
        for setting in theta_settings
        if not (setting == "known_oracle" and evaluation_set != "internal")
        and not (setting == "preestimated" and evaluation_set != "external")
    ]
    units = set()
    if "A" in layers:
        sources = layer_a_sources or {"baseline", "corrected", "oracle", "random"}
        for source in sources:
            for estimator in ["unweighted_raw", "cluster_weighted_raw"]:
                units.add(
                    f"{episode}|{mode}|{budget}|{seed}|{evaluation_set}|A|{source}|{estimator}|none"
                )
    if "B" in layers:
        for method in ["baseline", "corrected", "oracle"]:
            for theta_setting in valid_theta:
                for estimator in ["pirt", "gpirt"]:
                    units.add(
                        f"{episode}|{mode}|{budget}|{seed}|{evaluation_set}|B|{method}|{estimator}|{theta_setting}"
                    )
        for parameter_name in ["baseline", "corrected", "oracle"]:
            method = f"random_{parameter_name}"
            for theta_setting in valid_theta:
                for estimator in ["pirt", "gpirt"]:
                    units.add(
                        f"{episode}|{mode}|{budget}|{seed}|{evaluation_set}|B|{method}|{estimator}|{theta_setting}"
                    )
    if "C" in layers:
        for source in ["baseline", "corrected", "oracle", "random"]:
            for theta_setting in valid_theta:
                units.add(
                    f"{episode}|{mode}|{budget}|{seed}|{evaluation_set}|C|{source}|pirt|{theta_setting}"
                )
    return units


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def append_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def benchmark_positions(labels):
    labels = np.asarray(labels).astype(str)
    return {name: np.flatnonzero(labels == name) for name in BENCHMARKS}


def true_scores(responses, positions):
    per_benchmark = {
        name: responses[:, indices].mean(axis=1) for name, indices in positions.items()
    }
    overall = np.mean(np.vstack([per_benchmark[name] for name in BENCHMARKS]), axis=0)
    return per_benchmark, overall


def prepare(args):
    oracle_dir = Path(args.oracle_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_items = np.load(oracle_dir / "train_items.npy")
    heldout_items = np.load(oracle_dir / "heldout_items.npy")
    oracle_models = np.load(oracle_dir / "oracle_model_indices.npy")
    final_models = np.load(oracle_dir / "final_test_model_indices.npy")
    if len(np.intersect1d(oracle_models, final_models)):
        raise ValueError("Oracle and final-test model splits overlap.")
    items = pd.read_csv(oracle_dir / "items_aligned.csv")
    labels_all = items["benchmark"].astype(str).str.lower().to_numpy()
    response_frame = pd.read_csv(args.responses)
    responses = response_frame.iloc[:, 1:].to_numpy(dtype=np.int8)
    with np.load(oracle_dir / "train_fixed_theta_oracle/train_fixed_theta_oracle.npz") as z:
        train_disc = z["disc"].astype(np.float64)
        train_diff = z["diff"].astype(np.float64)
    scaler = fit_scaler(item_representation(train_disc, train_diff))
    np.savez(out_dir / "train_oracle_scaler.npz", **scaler)
    np.savez_compressed(
        out_dir / "prepared_data.npz",
        train_items=train_items,
        heldout_items=heldout_items,
        train_benchmark_labels=labels_all[train_items],
        heldout_benchmark_labels=labels_all[heldout_items],
        oracle_model_indices=oracle_models,
        final_test_model_indices=final_models,
        oracle_train_responses=responses[np.ix_(oracle_models, train_items)],
        final_train_responses=responses[np.ix_(final_models, train_items)],
        oracle_heldout_responses=responses[np.ix_(oracle_models, heldout_items)],
        final_heldout_responses=responses[np.ix_(final_models, heldout_items)],
        shared_oracle_theta=np.load(oracle_dir / "shared_oracle_theta.npy"),
        train_oracle_disc=train_disc,
        train_oracle_diff=train_diff,
    )
    final_preestimated_theta = np.vstack(
        [
            official_fit_theta(
                row,
                np.arange(len(train_items)),
                train_disc,
                train_diff,
            ).reshape(-1)
            for row in responses[np.ix_(final_models, train_items)]
        ]
    )
    np.save(out_dir / "final_test_preestimated_theta.npy", final_preestimated_theta)
    episode_paths = sorted(Path(args.parameters_dir).glob("episode_*.npz"))
    if not episode_paths:
        raise FileNotFoundError("No corrected parameter episodes found.")
    with np.load(episode_paths[0], allow_pickle=True) as first:
        expected_keys = first["item_keys"].astype(str)
        expected_oracle_disc = first["oracle_disc"]
    for path in episode_paths[1:]:
        with np.load(path, allow_pickle=True) as loaded:
            if not np.array_equal(loaded["item_keys"].astype(str), expected_keys):
                raise ValueError(f"Item key order differs in {path}.")
            if not np.allclose(loaded["oracle_disc"], expected_oracle_disc):
                raise ValueError(f"Oracle parameters differ in {path}.")
    write_json(
        out_dir / "config.json",
        {
            "mode": "prepare",
            "oracle_dir": str(oracle_dir.resolve()),
            "responses": str(Path(args.responses).resolve()),
            "parameters_dir": str(Path(args.parameters_dir).resolve()),
            "n_train_items": len(train_items),
            "n_heldout_items": len(heldout_items),
            "n_oracle_models": len(oracle_models),
            "n_final_test_models": len(final_models),
            "n_episodes": len(episode_paths),
            "scaler_scope": "training_questions_300_model_fixed_theta_oracle",
            "outer_heldout_used_for_scaler": False,
        },
    )
    print(json.dumps(json.loads((out_dir / "config.json").read_text()), indent=2))


def tune_lambda(args):
    prepared_dir = Path(args.prepared_dir)
    with np.load(prepared_dir / "prepared_data.npz", allow_pickle=True) as z:
        labels_all = z["train_benchmark_labels"].astype(str)
        responses_all = z["oracle_train_responses"].astype(float)
        disc = z["train_oracle_disc"]
        diff = z["train_oracle_diff"]
        theta = z["shared_oracle_theta"]
    validation_local = np.load(
        Path(args.experiment_dir) / "residual_validation_item_local_indices.npy"
    )
    labels = labels_all[validation_local]
    responses = responses_all[:, validation_local]
    probabilities = official_probabilities(theta, disc, diff)[:, validation_local]
    positions = benchmark_positions(labels)
    rows = []
    for budget in parse_int_spec(args.budgets):
        allocations = equal_benchmark_allocations(BENCHMARKS, budget, rotation=0)
        for mode in ["stratified", "global"]:
            for benchmark in BENCHMARKS:
                indices = positions[benchmark]
                model_errors = np.abs(
                    probabilities[:, indices].mean(axis=1)
                    - responses[:, indices].mean(axis=1)
                )
                bias = float(model_errors.mean())
                variance = float(np.var(responses[:, indices], axis=1).mean())
                local_budget = allocations[benchmark] if mode == "stratified" else budget
                rows.append(
                    {
                        "selection_mode": mode,
                        "budget": budget,
                        "benchmark": benchmark,
                        "bias": bias,
                        "variance": variance,
                        "lambda": official_lambda(bias, variance, max(local_budget, 1)),
                    }
                )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "lambdas.csv", index=False)
    write_json(
        out_dir / "config.json",
        {
            "mode": "tune-lambda",
            "formula": "bias^2 / (variance/(4*K) + bias^2)",
            "item_scope": "residual_validation_questions",
            "model_scope": "oracle_training_models",
            "outer_heldout_used": False,
        },
    )
    print(pd.DataFrame(rows).to_string(index=False))


def _selection_for_source(
    representation, labels, mode, budget, episode_id, seed, source
):
    positions = benchmark_positions(labels)
    if source == "random":
        if mode == "stratified":
            allocations = equal_benchmark_allocations(
                BENCHMARKS, budget, episode_id + seed
            )
            selected = select_stratified_random(labels, allocations, seed)
            weights = {
                name: np.full(allocations[name], 1.0 / allocations[name])
                for name in BENCHMARKS
            }
            selected_by = {
                name: selected[np.isin(selected, positions[name])] for name in BENCHMARKS
            }
            return selected, selected_by, weights, {}
        selected = select_global_balanced_random(labels, budget, seed)
        q = global_balanced_item_weights(labels)
        return selected, {"overall": selected}, {"overall": q[selected] / q[selected].sum()}, {}
    if mode == "stratified":
        allocations = equal_benchmark_allocations(BENCHMARKS, budget, episode_id + seed)
        selected_by, weights_by, diagnostics = {}, {}, {}
        for name in BENCHMARKS:
            indices = positions[name]
            selected, weights, diag = select_official_anchors(
                representation[indices],
                indices,
                np.ones(len(indices)),
                allocations[name],
                seed,
            )
            selected_by[name] = selected
            weights_by[name] = weights
            diagnostics[name] = diag
        return np.hstack([selected_by[name] for name in BENCHMARKS]), selected_by, weights_by, diagnostics
    q = global_balanced_item_weights(labels)
    selected, weights, diagnostics = select_official_anchors(
        representation, np.arange(len(labels)), q, budget, seed
    )
    return selected, {"overall": selected}, {"overall": weights}, diagnostics


def _raw_scores(responses, selected, selected_by, weights_by, mode, labels):
    positions = benchmark_positions(labels)
    if mode == "global":
        selected = selected_by["overall"]
        weighted = responses[:, selected] @ weights_by["overall"]
        unweighted = responses[:, selected].mean(axis=1)
        return unweighted, weighted
    weighted_parts, unweighted_parts = [], []
    for name in BENCHMARKS:
        indices = selected_by[name]
        weighted_parts.append(responses[:, indices] @ weights_by[name])
        unweighted_parts.append(responses[:, indices].mean(axis=1))
    return np.mean(unweighted_parts, axis=0), np.mean(weighted_parts, axis=0)


def _fit_online_thetas(responses, selected, disc, diff, workers=1):
    if workers > 1:
        fitted = Parallel(n_jobs=workers, prefer="processes")(
            delayed(official_fit_theta)(row, selected, disc, diff) for row in responses
        )
        return np.vstack([value.reshape(-1) for value in fitted])
    return np.vstack(
        [official_fit_theta(row, selected, disc, diff).reshape(-1) for row in responses]
    )


def _pirt_overall(responses, probabilities, selected, labels):
    positions = benchmark_positions(labels)
    balance = np.ones(len(labels))
    scores = [
        pirt_scores(responses, probabilities, selected, positions[name], balance)
        for name in BENCHMARKS
    ]
    return np.mean(scores, axis=0)


def _lambda_lookup(frame, mode, budget):
    subset = frame[(frame.selection_mode == mode) & (frame.budget == budget)]
    return float(subset["lambda"].mean())


def _theta_and_probabilities(
    cache,
    cache_key,
    theta_setting,
    eval_set,
    responses,
    selected,
    parameter_name,
    parameter_sets,
    known_theta,
    preestimated_theta,
    theta_workers,
):
    if cache_key in cache:
        return cache[cache_key]
    if theta_setting == "known_oracle":
        theta = known_theta
    elif theta_setting == "preestimated":
        theta = preestimated_theta
    else:
        theta = _fit_online_thetas(
            responses,
            selected,
            *parameter_sets[parameter_name],
            workers=theta_workers,
        )
    result = (theta, official_probabilities(theta, *parameter_sets[parameter_name]))
    cache[cache_key] = result
    return result


def run(args):
    prepared_dir = Path(args.prepared_dir)
    with np.load(prepared_dir / "prepared_data.npz", allow_pickle=True) as z:
        prepared = {key: z[key] for key in z.files}
    with np.load(prepared_dir / "train_oracle_scaler.npz") as z:
        scaler = {key: z[key] for key in z.files}
    labels = prepared["heldout_benchmark_labels"].astype(str)
    lambda_frame = pd.read_csv(args.lambdas)
    episodes = parse_int_spec(args.episodes)
    budgets = parse_int_spec(args.budgets)
    seeds = parse_int_spec(args.selection_seeds)
    modes = args.selection_modes.split(",")
    eval_sets = args.evaluation_sets.split(",")
    layers = set(args.layers.split(","))
    theta_settings = set(args.theta_settings.split(","))
    preestimated_theta = np.load(prepared_dir / "final_test_preestimated_theta.npy")
    out_dir = Path(args.out_dir)
    metrics_path = out_dir / "metrics.csv"
    selections_path = out_dir / "selections.csv"
    completed = set()
    selection_completed = set()
    if args.resume and metrics_path.exists():
        old = pd.read_csv(metrics_path)
        completed = set(old["unit_id"].astype(str))
    if args.resume and selections_path.exists():
        selection_completed = set(pd.read_csv(selections_path)["unit_id"].astype(str))
    total_combinations = len(episodes) * len(modes) * len(budgets) * len(seeds)
    combination_number = 0
    run_start = time.perf_counter()
    shared_selection_cache = {}
    for episode_id in episodes:
        episode_start = time.perf_counter()
        path = Path(args.parameters_dir) / f"episode_{episode_id:06d}.npz"
        with np.load(path, allow_pickle=True) as loaded:
            payload = {key: loaded[key] for key in loaded.files}
        parameter_sets = parameter_sets_from_episode(payload)
        representations = {
            name: transform_representation(item_representation(*values), scaler)
            for name, values in parameter_sets.items()
        }
        layer_a_sources = ["baseline", "corrected", "oracle", "random"]
        if args.joint_fit_parameters_dir:
            joint_path = Path(args.joint_fit_parameters_dir) / f"episode_{episode_id:06d}.npz"
            if not joint_path.exists():
                raise FileNotFoundError(f"Missing joint-fit episode: {joint_path}")
            with np.load(joint_path, allow_pickle=True) as loaded:
                joint_payload = {key: loaded[key] for key in loaded.files}
            representations["joint_fit_official"] = load_joint_fit_representation(
                joint_payload, payload["item_keys"]
            )
            layer_a_sources.append("joint_fit_official")
        for mode in modes:
            for budget in budgets:
                for seed in seeds:
                    combination_number += 1
                    combo_start = time.perf_counter()
                    expected_all = set()
                    for eval_set in eval_sets:
                        expected_all.update(
                            expected_metric_unit_ids(
                                episode_id,
                                mode,
                                budget,
                                seed,
                                eval_set,
                                layers,
                                theta_settings,
                                layer_a_sources,
                            )
                        )
                    if expected_all and expected_all.issubset(completed):
                        print(
                            f"[{combination_number}/{total_combinations}] skip complete "
                            f"episode={episode_id} mode={mode} budget={budget} seed={seed}",
                            flush=True,
                        )
                        continue
                    selections = {}
                    selection_rows = []
                    for source in layer_a_sources:
                        rotation = (episode_id + seed) % len(BENCHMARKS)
                        shared_key = (
                            source,
                            mode,
                            budget,
                            seed,
                            rotation if mode == "stratified" else 0,
                        )
                        if source in {"oracle", "random"} and shared_key in shared_selection_cache:
                            selected, selected_by, weights_by, diagnostics = shared_selection_cache[
                                shared_key
                            ]
                        else:
                            representation = (
                                representations[source] if source != "random" else None
                            )
                            selected, selected_by, weights_by, diagnostics = _selection_for_source(
                                representation, labels, mode, budget, episode_id, seed, source
                            )
                            if source in {"oracle", "random"}:
                                shared_selection_cache[shared_key] = (
                                    selected,
                                    selected_by,
                                    weights_by,
                                    diagnostics,
                                )
                        selections[source] = (selected, selected_by, weights_by)
                        selection_unit = f"{episode_id}|{mode}|{budget}|{seed}|{source}"
                        if selection_unit not in selection_completed:
                            stored_weights = np.hstack(
                                [weights_by[key] for key in weights_by]
                            )
                            if mode == "stratified":
                                stored_weights = stored_weights / len(BENCHMARKS)
                            selection_rows.append(
                                {
                                "unit_id": selection_unit,
                                "episode": episode_id,
                                "selection_mode": mode,
                                "budget": budget,
                                "selection_seed": seed,
                                "anchor_source": source,
                                "selected_items": " ".join(map(str, selected)),
                                "weights": " ".join(
                                    map(str, stored_weights)
                                ),
                                }
                            )
                    append_csv(selections_path, selection_rows)
                    for eval_set in eval_sets:
                        expected_eval = expected_metric_unit_ids(
                            episode_id,
                            mode,
                            budget,
                            seed,
                            eval_set,
                            layers,
                            theta_settings,
                            layer_a_sources,
                        )
                        if expected_eval and expected_eval.issubset(completed):
                            continue
                        if eval_set == "internal":
                            local = evaluation_model_indices(
                                300, payload["oracle_local_model_indices"]
                            )
                            responses = prepared["oracle_heldout_responses"][local]
                            known_theta = prepared["shared_oracle_theta"][local]
                        else:
                            responses = prepared["final_heldout_responses"]
                            known_theta = None
                        _, true_overall = true_scores(
                            responses, benchmark_positions(labels)
                        )
                        rows = []
                        probability_cache = {}
                        for source, (selected, selected_by, weights_by) in selections.items():
                            raw_unweighted, raw_weighted = _raw_scores(
                                responses, selected, selected_by, weights_by, mode, labels
                            )
                            if "A" in layers:
                                for estimator, predictions in [
                                    ("unweighted_raw", raw_unweighted),
                                    ("cluster_weighted_raw", raw_weighted),
                                ]:
                                    unit = f"{episode_id}|{mode}|{budget}|{seed}|{eval_set}|A|{source}|{estimator}|none"
                                    if unit not in completed:
                                        rows.append(
                                            _metric_row(unit, episode_id, mode, budget, seed, eval_set, "A", source, estimator, "none", true_overall, predictions)
                                        )
                            if source == "joint_fit_official":
                                continue
                            if "B" in layers:
                                parameter_names = (
                                    ["baseline", "corrected", "oracle"]
                                    if source == "random"
                                    else [source]
                                )
                                for parameter_name in parameter_names:
                                    for theta_setting in theta_settings:
                                        if theta_setting == "known_oracle" and eval_set != "internal":
                                            continue
                                        if theta_setting == "preestimated":
                                            if eval_set != "external":
                                                continue
                                        elif theta_setting == "known_oracle":
                                            if eval_set != "internal":
                                                continue
                                        target_units = {
                                            f"{episode_id}|{mode}|{budget}|{seed}|{eval_set}|B|{source if source != 'random' else f'random_{parameter_name}'}|{estimator}|{theta_setting}"
                                            for estimator in ["pirt", "gpirt"]
                                        }
                                        if target_units.issubset(completed):
                                            continue
                                        cache_key = (
                                            parameter_name,
                                            theta_setting,
                                            source if theta_setting == "online" else "shared",
                                        )
                                        _, probs = _theta_and_probabilities(
                                            probability_cache,
                                            cache_key,
                                            theta_setting,
                                            eval_set,
                                            responses,
                                            selected,
                                            parameter_name,
                                            parameter_sets,
                                            known_theta,
                                            preestimated_theta,
                                            args.theta_workers,
                                        )
                                        pirt = _pirt_overall(responses, probs, selected, labels)
                                        gpirt = gpirt_scores(
                                            raw_weighted,
                                            pirt,
                                            _lambda_lookup(lambda_frame, mode, budget),
                                        )
                                        method = source if source != "random" else f"random_{parameter_name}"
                                        for estimator, predictions in [("pirt", pirt), ("gpirt", gpirt)]:
                                            unit = f"{episode_id}|{mode}|{budget}|{seed}|{eval_set}|B|{method}|{estimator}|{theta_setting}"
                                            if unit not in completed:
                                                rows.append(
                                                    _metric_row(unit, episode_id, mode, budget, seed, eval_set, "B", method, estimator, theta_setting, true_overall, predictions)
                                                )
                            if "C" in layers:
                                for theta_setting in theta_settings:
                                    if theta_setting == "known_oracle" and eval_set != "internal":
                                        continue
                                    if theta_setting == "preestimated" and eval_set != "external":
                                        continue
                                    unit = f"{episode_id}|{mode}|{budget}|{seed}|{eval_set}|C|{source}|pirt|{theta_setting}"
                                    if unit in completed:
                                        continue
                                    cache_key = (
                                        "oracle",
                                        theta_setting,
                                        source if theta_setting == "online" else "shared",
                                    )
                                    _, probs = _theta_and_probabilities(
                                        probability_cache,
                                        cache_key,
                                        theta_setting,
                                        eval_set,
                                        responses,
                                        selected,
                                        "oracle",
                                        parameter_sets,
                                        known_theta,
                                        preestimated_theta,
                                        args.theta_workers,
                                    )
                                    pirt = _pirt_overall(responses, probs, selected, labels)
                                    rows.append(
                                        _metric_row(unit, episode_id, mode, budget, seed, eval_set, "C", source, "pirt", theta_setting, true_overall, pirt)
                                    )
                        append_csv(metrics_path, rows)
                        completed.update(row["unit_id"] for row in rows)
                    elapsed = time.perf_counter() - combo_start
                    total_elapsed = time.perf_counter() - run_start
                    average_combo = total_elapsed / combination_number
                    eta_seconds = average_combo * (total_combinations - combination_number)
                    print(
                        f"[{combination_number}/{total_combinations}] completed "
                        f"episode={episode_id} mode={mode} budget={budget} seed={seed} "
                        f"in {elapsed:.1f}s metrics={len(expected_all & completed)}/{len(expected_all)} "
                        f"eta={eta_seconds / 60:.1f}min",
                        flush=True,
                    )
        episode_elapsed = time.perf_counter() - episode_start
        total_elapsed = time.perf_counter() - run_start
        print(
            f"completed episode {episode_id} in {episode_elapsed / 60:.1f} min "
            f"(total {total_elapsed / 60:.1f} min)",
            flush=True,
        )
    prepared_config = json.loads((prepared_dir / "config.json").read_text(encoding="utf-8"))
    lambda_config_path = Path(args.lambdas).parent / "config.json"
    lambda_config = json.loads(lambda_config_path.read_text(encoding="utf-8"))
    write_json(
        out_dir / "run_config.json",
        {
            **vars(args),
            "prepared_config": prepared_config,
            "lambda_config": lambda_config,
        },
    )


def _metric_row(unit, episode, mode, budget, seed, eval_set, layer, method, estimator, theta_setting, true_values, predictions):
    return {
        "unit_id": unit,
        "episode": episode,
        "selection_mode": mode,
        "budget": budget,
        "selection_seed": seed,
        "evaluation_set": eval_set,
        "layer": layer,
        "method": method,
        "estimator": estimator,
        "theta_setting": theta_setting,
        **score_metrics(true_values, predictions),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare and run TinyBench anchor comparisons.")
    parser.add_argument("--mode", choices=["prepare", "tune-lambda", "run"], required=True)
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--responses", default=str(DEFAULT_RESPONSES))
    parser.add_argument("--parameters-dir", default=str(DEFAULT_PARAMETERS))
    parser.add_argument(
        "--joint-fit-parameters-dir",
        help=(
            "Optional directory of native py-irt joint-fit episodes. When supplied, "
            "joint_fit_official is evaluated in Layer A only."
        ),
    )
    parser.add_argument("--experiment-dir", default=str(DEFAULT_EXPERIMENT_DIR))
    parser.add_argument("--prepared-dir")
    parser.add_argument("--lambdas")
    parser.add_argument("--episodes", default="0:99")
    parser.add_argument("--budgets", default="15,30,45,60,75")
    parser.add_argument("--selection-seeds", default="0:19")
    parser.add_argument("--selection-modes", default="stratified,global")
    parser.add_argument("--evaluation-sets", default="internal,external")
    parser.add_argument("--layers", default="A,B,C")
    parser.add_argument("--theta-settings", default="online,preestimated,known_oracle")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--theta-workers",
        type=int,
        default=1,
        help="Parallel CPU processes for independent official BFGS theta fits.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "tune-lambda":
        tune_lambda(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
