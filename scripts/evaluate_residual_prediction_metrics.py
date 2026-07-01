from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

try:
    from scripts.train_residual_network import ResidualNetwork, get_episode_params
except ImportError:
    from train_residual_network import ResidualNetwork, get_episode_params


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE_DIR = (
    ROOT
    / "tinyBenchmarks"
    / "tutorials"
    / "data"
    / "oracle_2d_global400_filtered"
)
DEFAULT_RESPONSES = ROOT / "data" / "global_selected_400_data_wide_filtered.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate baseline, residual-corrected, and fixed-theta Oracle item "
            "parameters on models excluded from each held-out 5-model episode."
        )
    )
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--responses", default=str(DEFAULT_RESPONSES))
    parser.add_argument("--experiment-dir")
    parser.add_argument("--model-dir")
    parser.add_argument("--heldout-dir")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-episodes", type=int)
    return parser.parse_args()


def irt_probabilities(theta, disc, diff):
    theta = np.asarray(theta, dtype=np.float64)
    disc = np.asarray(disc, dtype=np.float64)
    diff = np.asarray(diff, dtype=np.float64)
    logits = (disc[None, :, :] * (theta[:, None, :] - diff[None, :, :])).sum(axis=-1)
    positive = logits >= 0
    probabilities = np.empty_like(logits)
    probabilities[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_logits = np.exp(logits[~positive])
    probabilities[~positive] = exp_logits / (1.0 + exp_logits)
    return probabilities


def evaluation_model_indices(n_models, episode_local_indices):
    mask = np.ones(n_models, dtype=bool)
    mask[np.asarray(episode_local_indices, dtype=np.int64)] = False
    return np.flatnonzero(mask)


def auc_or_nan(labels, probabilities):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return np.nan
    return float(roc_auc_score(labels, probabilities))


def prediction_metrics(responses, probabilities):
    responses = np.asarray(responses, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    model_aucs = [
        auc_or_nan(responses[index], probabilities[index])
        for index in range(responses.shape[0])
    ]
    item_aucs = [
        auc_or_nan(responses[:, index], probabilities[:, index])
        for index in range(responses.shape[1])
    ]
    valid_model_aucs = np.asarray([value for value in model_aucs if np.isfinite(value)])
    valid_item_aucs = np.asarray([value for value in item_aucs if np.isfinite(value)])
    return {
        "bce": float(
            -np.mean(responses * np.log(clipped) + (1.0 - responses) * np.log(1.0 - clipped))
        ),
        "brier": float(np.mean((probabilities - responses) ** 2)),
        "accuracy": float(np.mean((probabilities >= 0.5) == responses)),
        "pooled_auc": auc_or_nan(responses.ravel(), probabilities.ravel()),
        "macro_model_auc": (
            float(valid_model_aucs.mean()) if len(valid_model_aucs) else np.nan
        ),
        "macro_item_auc": (
            float(valid_item_aucs.mean()) if len(valid_item_aucs) else np.nan
        ),
        "valid_model_auc_count": int(len(valid_model_aucs)),
        "valid_item_auc_count": int(len(valid_item_aucs)),
    }


def predict_residuals(
    model,
    episode,
    normalization,
    domain_ids,
    text_features,
    batch_size,
    device,
):
    n_items = len(episode["diff"])
    predictions = []
    for start in range(0, n_items, batch_size):
        stop = min(start + batch_size, n_items)
        item_indices = np.arange(start, stop)
        size = stop - start
        responses = torch.from_numpy(
            episode["responses"][:, start:stop].T.astype(np.float32)
        ).to(device)
        theta = torch.from_numpy(
            np.broadcast_to(
                episode["theta"][None, :, :], (size,) + episode["theta"].shape
            ).copy()
        ).to(device)
        episode_params = get_episode_params(episode, item_indices)
        episode_params = (
            episode_params - normalization["episode_mean"]
        ) / normalization["episode_std"]
        flags = torch.from_numpy(
            np.column_stack(
                [
                    episode["all_correct"][start:stop],
                    episode["all_incorrect"][start:stop],
                ]
            ).astype(np.float32)
        ).to(device)
        text = (
            torch.from_numpy(np.asarray(text_features[start:stop], dtype=np.float32)).to(
                device
            )
            if text_features is not None
            else None
        )
        with torch.no_grad():
            standardized = model(
                responses,
                theta,
                torch.from_numpy(episode_params).to(device),
                flags,
                torch.from_numpy(domain_ids[start:stop].astype(np.int64)).to(device),
                text,
            )
        predictions.append(standardized.cpu().numpy())
    standardized = np.vstack(predictions)
    return standardized * normalization["target_std"] + normalization["target_mean"]


def add_metric_columns(row, prefix, metrics):
    for name, value in metrics.items():
        row[f"{prefix}_{name}"] = value


def summarize_results(results):
    metric_names = [
        "bce",
        "brier",
        "accuracy",
        "pooled_auc",
        "macro_model_auc",
        "macro_item_auc",
        "intercept_mae",
    ]
    rows = []
    for metric in metric_names:
        baseline = results[f"baseline_{metric}"]
        corrected = results[f"corrected_{metric}"]
        oracle = results[f"oracle_{metric}"]
        lower_is_better = metric in {"bce", "brier", "intercept_mae"}
        improvement = baseline - corrected if lower_is_better else corrected - baseline
        rows.append(
            {
                "metric": metric,
                "direction": "lower" if lower_is_better else "higher",
                "baseline_mean": float(baseline.mean()),
                "corrected_mean": float(corrected.mean()),
                "oracle_mean": float(oracle.mean()),
                "mean_improvement": float(improvement.mean()),
                "median_improvement": float(improvement.median()),
                "improved_episodes": int((improvement > 0).sum()),
                "n_episodes": int(len(results)),
            }
        )
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    oracle_dir = Path(args.oracle_dir)
    experiment_dir = (
        Path(args.experiment_dir)
        if args.experiment_dir
        else oracle_dir / "residual_experiment"
    )
    model_dir = Path(args.model_dir) if args.model_dir else experiment_dir / "residual_model"
    heldout_dir = (
        Path(args.heldout_dir)
        if args.heldout_dir
        else oracle_dir / "heldout_fixed_theta_pyirt"
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(args.device)

    with (model_dir / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    with np.load(model_dir / "normalization.npz") as loaded:
        normalization = {key: loaded[key] for key in loaded.files}
    checkpoint = torch.load(
        model_dir / args.checkpoint, map_location=device, weights_only=False
    )
    domain_ids_all = np.load(experiment_dir / "domain_ids_all_items.npy")
    heldout_items = np.load(oracle_dir / "heldout_items.npy")
    domain_ids = domain_ids_all[heldout_items]
    oracle_model_indices = np.load(oracle_dir / "oracle_model_indices.npy")
    all_theta = np.load(oracle_dir / "shared_oracle_theta.npy").astype(np.float32)

    response_frame = pd.read_csv(args.responses)
    all_responses = response_frame.iloc[:, 1:].to_numpy(dtype=np.int8)
    heldout_responses = all_responses[np.ix_(oracle_model_indices, heldout_items)]

    with np.load(heldout_dir / "heldout_fixed_theta_pyirt_oracle.npz") as oracle:
        oracle_disc = oracle["disc"].astype(np.float32)
        oracle_diff = oracle["diff"].astype(np.float32)

    text_features = None
    if config["text_embeddings"]:
        text_features = np.load(config["text_embeddings"], mmap_mode="r")[heldout_items]
    model = ResidualNetwork(
        theta_dim=all_theta.shape[1],
        n_domains=int(domain_ids_all.max()) + 1,
        text_dim=config["text_dim"],
        param_dim=config["param_dim"],
        hidden_dim=config["hidden_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    episode_paths = sorted((heldout_dir / "episodes").glob("episode_*.npz"))
    if args.max_episodes is not None:
        episode_paths = episode_paths[: args.max_episodes]
    rows = []
    for episode_number, path in enumerate(episode_paths, start=1):
        with np.load(path, allow_pickle=True) as loaded:
            episode = {key: loaded[key] for key in loaded.files}
        predicted_delta = predict_residuals(
            model,
            episode,
            normalization,
            domain_ids,
            text_features,
            args.batch_size,
            device,
        )
        corrected_disc = episode["disc"] + predicted_delta[:, :2]
        corrected_diff = episode["diff"] + predicted_delta[:, 2:4]
        evaluation_indices = evaluation_model_indices(
            len(all_theta), episode["oracle_local_model_indices"]
        )
        theta = all_theta[evaluation_indices]
        responses = heldout_responses[evaluation_indices]

        parameter_sets = {
            "baseline": (episode["disc"], episode["diff"]),
            "corrected": (corrected_disc, corrected_diff),
            "oracle": (oracle_disc, oracle_diff),
        }
        row = {
            "episode": path.stem,
            "n_evaluation_models": int(len(evaluation_indices)),
            "n_items": int(responses.shape[1]),
            "n_responses": int(responses.size),
        }
        oracle_intercept = np.sum(oracle_disc * oracle_diff, axis=1)
        for prefix, (disc, diff) in parameter_sets.items():
            probabilities = irt_probabilities(theta, disc, diff)
            metrics = prediction_metrics(responses, probabilities)
            metrics["intercept_mae"] = float(
                np.abs(np.sum(disc * diff, axis=1) - oracle_intercept).mean()
            )
            add_metric_columns(row, prefix, metrics)
        rows.append(row)
        print(f"evaluated {episode_number}/{len(episode_paths)}: {path.stem}")

    results = pd.DataFrame(rows)
    summary = summarize_results(results)
    results.to_csv(model_dir / "prediction_metrics_by_episode.csv", index=False)
    summary.to_csv(model_dir / "prediction_metrics_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
