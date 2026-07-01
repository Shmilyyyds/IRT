from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch

from train_residual_network import ResidualNetwork, get_episode_params, get_target_delta


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE_DIR = (
    ROOT
    / "tinyBenchmarks"
    / "tutorials"
    / "data"
    / "oracle_2d_global400_filtered"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate residual correction on outer held-out questions.")
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--experiment-dir")
    parser.add_argument("--model-dir")
    parser.add_argument("--heldout-dir")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    oracle_dir = Path(args.oracle_dir)
    experiment_dir = Path(args.experiment_dir) if args.experiment_dir else oracle_dir / "residual_experiment"
    model_dir = Path(args.model_dir) if args.model_dir else experiment_dir / "residual_model"
    heldout_dir = (
        Path(args.heldout_dir)
        if args.heldout_dir
        else oracle_dir / "heldout_fixed_theta_pyirt"
    )
    device = torch.device(args.device)

    config = json.load(open(model_dir / "config.json", encoding="utf-8"))
    normalization_file = np.load(model_dir / "normalization.npz")
    normalization = {key: normalization_file[key] for key in normalization_file.files}
    checkpoint = torch.load(model_dir / args.checkpoint, map_location=device)
    domain_ids_all = np.load(experiment_dir / "domain_ids_all_items.npy")
    heldout_items = np.load(oracle_dir / "heldout_items.npy")
    domain_ids = domain_ids_all[heldout_items]

    text_features = None
    if config["text_embeddings"]:
        text_features = np.load(config["text_embeddings"], mmap_mode="r")[heldout_items]
    model = ResidualNetwork(
        theta_dim=2,
        n_domains=int(domain_ids_all.max()) + 1,
        text_dim=config["text_dim"],
        param_dim=config["param_dim"],
        hidden_dim=config["hidden_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    rows = []
    for path in sorted((heldout_dir / "episodes").glob("episode_*.npz")):
        if path.stem.endswith("diagnostics"):
            continue
        with np.load(path, allow_pickle=True) as episode:
            n_items = len(episode["diff"]) if "diff" in episode else len(episode["effective_diff"])
            predictions = []
            for start in range(0, n_items, args.batch_size):
                stop = min(start + args.batch_size, n_items)
                sl = slice(start, stop)
                item_indices = np.arange(start, stop)
                size = stop - start
                responses = torch.from_numpy(episode["responses"][:, sl].T.astype(np.float32)).to(device)
                theta = torch.from_numpy(
                    np.broadcast_to(episode["theta"][None, :, :], (size,) + episode["theta"].shape).copy()
                ).to(device)
                episode_params_np = get_episode_params(episode, item_indices)
                episode_params_np = (
                    episode_params_np - normalization["episode_mean"]
                ) / normalization["episode_std"]
                flags = torch.from_numpy(
                    np.column_stack([episode["all_correct"][sl], episode["all_incorrect"][sl]]).astype(np.float32)
                ).to(device)
                text = (
                    torch.from_numpy(np.asarray(text_features[sl], dtype=np.float32)).to(device)
                    if text_features is not None
                    else None
                )
                with torch.no_grad():
                    pred_std = model(
                        responses,
                        theta,
                        torch.from_numpy(episode_params_np).to(device),
                        flags,
                        torch.from_numpy(domain_ids[sl].astype(np.int64)).to(device),
                        text,
                    )
                predictions.append(pred_std.cpu().numpy())
            pred_std = np.vstack(predictions)
            pred_delta = (
                pred_std * normalization["target_std"] + normalization["target_mean"]
            )
            true_delta = get_target_delta(episode, np.arange(n_items))
            baseline_mae = np.abs(true_delta).mean(axis=0)
            corrected_mae = np.abs(true_delta - pred_delta).mean(axis=0)
            row = {
                "episode": path.stem,
                "baseline_overall_mae": float(np.abs(true_delta).mean()),
                "corrected_overall_mae": float(np.abs(true_delta - pred_delta).mean()),
            }
            for name, baseline, corrected in zip(
                config["target_names"], baseline_mae, corrected_mae
            ):
                row[f"baseline_{name}_mae"] = baseline
                row[f"corrected_{name}_mae"] = corrected
            rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(model_dir / "heldout_results.csv", index=False)
    print(results.mean(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
