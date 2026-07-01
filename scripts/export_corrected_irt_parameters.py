from pathlib import Path
import argparse
import csv
import json

import numpy as np
import torch

try:
    from scripts.evaluate_residual_prediction_metrics import predict_residuals
    from scripts.train_residual_network import ResidualNetwork
except ImportError:
    from evaluate_residual_prediction_metrics import predict_residuals
    from train_residual_network import ResidualNetwork


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE_DIR = (
    ROOT
    / "tinyBenchmarks"
    / "tutorials"
    / "data"
    / "oracle_2d_global400_filtered"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export baseline, residual-corrected, and Oracle IRT item parameters."
    )
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--experiment-dir")
    parser.add_argument("--model-dir")
    parser.add_argument("--heldout-dir")
    parser.add_argument("--out-dir")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def build_export_payload(episode, predicted_delta, oracle_disc, oracle_diff, item_keys):
    predicted_delta = np.asarray(predicted_delta, dtype=np.float32)
    baseline_disc = np.asarray(episode["disc"], dtype=np.float32)
    baseline_diff = np.asarray(episode["diff"], dtype=np.float32)
    if predicted_delta.shape != (len(baseline_disc), 4):
        raise ValueError("Predicted residuals must have shape (n_items, 4).")
    if oracle_disc.shape != baseline_disc.shape or oracle_diff.shape != baseline_diff.shape:
        raise ValueError("Oracle and baseline item parameter shapes must match.")
    if len(item_keys) != len(baseline_disc):
        raise ValueError("Item key count must match item parameter rows.")
    return {
        "item_keys": np.asarray(item_keys).astype(str),
        "baseline_disc": baseline_disc,
        "baseline_diff": baseline_diff,
        "predicted_disc_delta": predicted_delta[:, :2],
        "predicted_diff_delta": predicted_delta[:, 2:],
        "corrected_disc": baseline_disc + predicted_delta[:, :2],
        "corrected_diff": baseline_diff + predicted_delta[:, 2:],
        "oracle_disc": np.asarray(oracle_disc, dtype=np.float32),
        "oracle_diff": np.asarray(oracle_diff, dtype=np.float32),
        "oracle_local_model_indices": np.asarray(
            episode["oracle_local_model_indices"], dtype=np.int32
        ),
        "global_model_indices": np.asarray(episode["global_model_indices"], dtype=np.int32),
        "model_names": np.asarray(episode["model_names"]).astype(str),
    }


def write_manifest(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else model_dir / "corrected_irt_parameters"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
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
    heldout_items = np.load(oracle_dir / "heldout_items.npy")
    all_item_keys = np.load(oracle_dir / "item_keys.npy", allow_pickle=True).astype(str)
    heldout_item_keys = all_item_keys[heldout_items]
    domain_ids_all = np.load(experiment_dir / "domain_ids_all_items.npy")
    domain_ids = domain_ids_all[heldout_items]
    theta = np.load(oracle_dir / "shared_oracle_theta.npy")

    with np.load(heldout_dir / "heldout_fixed_theta_pyirt_oracle.npz") as oracle:
        oracle_disc = oracle["disc"].astype(np.float32)
        oracle_diff = oracle["diff"].astype(np.float32)

    text_features = None
    if config["text_embeddings"]:
        text_features = np.load(config["text_embeddings"], mmap_mode="r")[heldout_items]
    model = ResidualNetwork(
        theta_dim=theta.shape[1],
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
    for index, episode_path in enumerate(episode_paths, start=1):
        destination = out_dir / episode_path.name
        if destination.exists() and not args.force:
            raise FileExistsError(f"{destination} exists; use --force to replace it.")
        with np.load(episode_path, allow_pickle=True) as loaded:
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
        payload = build_export_payload(
            episode,
            predicted_delta,
            oracle_disc,
            oracle_diff,
            heldout_item_keys,
        )
        np.savez_compressed(destination, **payload)
        corrected_disc_mae = float(np.abs(payload["corrected_disc"] - oracle_disc).mean())
        corrected_diff_mae = float(np.abs(payload["corrected_diff"] - oracle_diff).mean())
        rows.append(
            {
                "episode": episode_path.stem,
                "n_items": len(heldout_item_keys),
                "corrected_disc_mae": corrected_disc_mae,
                "corrected_diff_mae": corrected_diff_mae,
                "path": str(destination.resolve()),
            }
        )
        print(f"exported {index}/{len(episode_paths)}: {episode_path.stem}")

    write_manifest(out_dir / "manifest.csv", rows)
    export_config = {
        "oracle_dir": str(oracle_dir.resolve()),
        "experiment_dir": str(experiment_dir.resolve()),
        "model_dir": str(model_dir.resolve()),
        "heldout_dir": str(heldout_dir.resolve()),
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "out_dir": str(out_dir.resolve()),
        "n_episodes": len(rows),
        "n_items_per_episode": len(heldout_item_keys),
        "fields": list(payload),
        "formula": "corrected = baseline + predicted residual",
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(export_config, handle, indent=2)
    print(json.dumps(export_config, indent=2))


if __name__ == "__main__":
    main()
