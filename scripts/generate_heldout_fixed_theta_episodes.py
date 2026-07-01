from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch

from generate_fixed_theta_episodes import (
    fit_episode,
    sample_unique_combinations,
)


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
        description="Generate fixed-theta oracle labels and 5-model episodes for outer held-out questions."
    )
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--responses", default=str(DEFAULT_RESPONSES))
    parser.add_argument("--out-dir")
    parser.add_argument("--n-episodes", type=int, default=100)
    parser.add_argument("--models-per-episode", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3030)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--prior-strength", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    oracle_dir = Path(args.oracle_dir)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else oracle_dir / "heldout_fixed_theta_pyirt"
    )
    episodes_dir = out_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(args.device)

    oracle_model_indices = np.load(oracle_dir / "oracle_model_indices.npy")
    heldout_items = np.load(oracle_dir / "heldout_items.npy")
    model_names = np.load(oracle_dir / "model_names.npy", allow_pickle=True).astype(str)
    theta = np.load(oracle_dir / "shared_oracle_theta.npy").astype(np.float32)
    train_disc = np.load(oracle_dir / "oracle_train_disc.npy").astype(np.float32)
    train_diff = np.load(oracle_dir / "oracle_train_diff.npy").astype(np.float32)

    response_df = pd.read_csv(args.responses)
    responses = response_df.iloc[:, 1:].to_numpy(dtype=np.int8)
    heldout_responses = responses[np.ix_(oracle_model_indices, heldout_items)]
    prior = {
        "disc_mean": torch.from_numpy(train_disc.mean(axis=0)),
        "disc_std": torch.from_numpy(train_disc.std(axis=0).clip(min=0.1)),
        "diff_mean": torch.from_numpy(train_diff.mean(axis=0)),
        "diff_std": torch.from_numpy(train_diff.std(axis=0).clip(min=0.1)),
    }

    oracle_path = out_dir / "heldout_fixed_theta_pyirt_oracle.npz"
    if oracle_path.exists() and not args.force:
        with np.load(oracle_path) as loaded:
            heldout_oracle_disc = loaded["disc"]
            heldout_oracle_diff = loaded["diff"]
        print(f"Using existing held-out oracle: {oracle_path}")
    else:
        heldout_oracle_disc, heldout_oracle_diff, probabilities, bce, diagnostics = fit_episode(
            torch.from_numpy(theta).to(device),
            torch.from_numpy(heldout_responses.astype(np.float32)).to(device),
            prior,
            args.steps,
            args.lr,
            args.prior_strength,
            args.grad_clip,
            args.log_every,
        )
        np.savez_compressed(
            oracle_path,
            disc=heldout_oracle_disc,
            diff=heldout_oracle_diff,
            fitted_probabilities=probabilities,
            responses=heldout_responses,
            bce=np.float32(bce),
        )
        with (out_dir / "heldout_oracle_diagnostics.json").open("w", encoding="utf-8") as handle:
            json.dump(diagnostics, handle, indent=2)
        print(f"Wrote held-out fixed-theta oracle: {oracle_path}, bce={bce:.4f}")

    combinations, total = sample_unique_combinations(
        len(oracle_model_indices),
        args.models_per_episode,
        args.n_episodes,
        args.seed,
    )
    rows = []
    for episode_id, combination in enumerate(combinations):
        path = episodes_dir / f"episode_{episode_id:06d}.npz"
        local_indices = np.asarray(combination, dtype=np.int32)
        global_indices = oracle_model_indices[local_indices].astype(np.int32)
        if path.exists() and not args.force:
            print(f"skip episode {episode_id}: exists")
            continue
        episode_disc, episode_diff, probabilities, bce, diagnostics = fit_episode(
            torch.from_numpy(theta[local_indices]).to(device),
            torch.from_numpy(heldout_responses[local_indices].astype(np.float32)).to(device),
            prior,
            args.steps,
            args.lr,
            args.prior_strength,
            args.grad_clip,
            args.log_every,
        )
        np.savez_compressed(
            path,
            oracle_local_model_indices=local_indices,
            global_model_indices=global_indices,
            model_names=model_names[global_indices],
            theta=theta[local_indices],
            responses=heldout_responses[local_indices],
            disc=episode_disc,
            diff=episode_diff,
            disc_delta=(heldout_oracle_disc - episode_disc).astype(np.float32),
            diff_delta=(heldout_oracle_diff - episode_diff).astype(np.float32),
            fitted_probabilities=probabilities,
            all_correct=(heldout_responses[local_indices].sum(axis=0) == args.models_per_episode),
            all_incorrect=(heldout_responses[local_indices].sum(axis=0) == 0),
        )
        with (episodes_dir / f"episode_{episode_id:06d}_diagnostics.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(diagnostics, handle, indent=2)
        rows.append(
            {
                "episode_id": episode_id,
                "oracle_local_model_indices": " ".join(map(str, local_indices.tolist())),
                "global_model_indices": " ".join(map(str, global_indices.tolist())),
                "bce": bce,
                "mean_abs_disc_delta": float(np.abs(heldout_oracle_disc - episode_disc).mean()),
                "mean_abs_diff_delta": float(np.abs(heldout_oracle_diff - episode_diff).mean()),
                "path": str(path),
            }
        )
        print(f"episode={episode_id} bce={bce:.4f}")

    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "manifest.csv", index=False)
    config = {
        **vars(args),
        "total_possible_combinations": total,
        "parameterization": "py-irt multidim_2pl: sum(disc * (theta - diff))",
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)


if __name__ == "__main__":
    main()
