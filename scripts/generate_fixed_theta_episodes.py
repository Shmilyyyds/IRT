from pathlib import Path
import argparse
import csv
import hashlib
import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE_DIR = (
    ROOT
    / "tinyBenchmarks"
    / "tutorials"
    / "data"
    / "oracle_2d_global400_filtered"
)
DEFAULT_RESPONSES = ROOT / "data" / "global_selected_400_data_wide_filtered.csv"


def inverse_softplus(value):
    value = torch.as_tensor(value)
    return value + torch.log(-torch.expm1(-value))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate fixed-theta 5-model IRT episodes. Each episode freezes five "
            "oracle ability vectors and fits only per-item discrimination and "
            "per-dimension difficulty parameters using the py-irt multidim_2pl formula."
        )
    )
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--responses", default=str(DEFAULT_RESPONSES))
    parser.add_argument("--out-dir")
    parser.add_argument("--n-episodes", type=int, default=100)
    parser.add_argument("--models-per-episode", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument(
        "--prior-strength",
        type=float,
        default=0.1,
        help="Strength of global Gaussian priors learned from oracle training items.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=10.0,
        help="Clip the global gradient norm; set <=0 to disable.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_inputs(oracle_dir, response_path):
    oracle_model_indices = np.load(oracle_dir / "oracle_model_indices.npy")
    train_items = np.load(oracle_dir / "train_items.npy")
    model_names = np.load(oracle_dir / "model_names.npy", allow_pickle=True)
    item_keys = np.load(oracle_dir / "item_keys.npy", allow_pickle=True)
    theta = np.load(oracle_dir / "shared_oracle_theta.npy").astype(np.float32)
    oracle_disc = np.load(oracle_dir / "oracle_train_disc.npy").astype(np.float32)
    oracle_diff = np.load(oracle_dir / "oracle_train_diff.npy").astype(np.float32)

    response_df = pd.read_csv(response_path)
    response_names = response_df["source"].astype(str).to_numpy()
    response_item_keys = response_df.columns[1:].astype(str).to_numpy()
    responses = response_df.iloc[:, 1:].to_numpy(dtype=np.int8)
    oracle_responses = responses[np.ix_(oracle_model_indices, train_items)]

    if not np.array_equal(response_names, model_names.astype(str)):
        raise ValueError("Response matrix model order does not match saved model_names.npy.")
    if not np.array_equal(response_item_keys, item_keys.astype(str)):
        raise ValueError("Response matrix item order does not match saved item_keys.npy.")
    if theta.shape[0] != len(oracle_model_indices):
        raise ValueError("Theta rows do not match oracle_model_indices.npy.")
    if oracle_disc.shape != (len(train_items), theta.shape[1]):
        raise ValueError("Oracle disc shape does not match training items and theta dimension.")
    if oracle_diff.shape != (len(train_items), theta.shape[1]):
        raise ValueError("Oracle diff shape does not match training items and theta dimension.")
    if oracle_responses.shape != (len(oracle_model_indices), len(train_items)):
        raise ValueError("Oracle response matrix shape is inconsistent.")
    if not set(np.unique(oracle_responses)).issubset({0, 1}):
        raise ValueError("Responses must be binary.")

    return {
        "oracle_model_indices": oracle_model_indices.astype(np.int32),
        "train_items": train_items.astype(np.int32),
        "model_names": model_names.astype(str),
        "item_keys": item_keys.astype(str),
        "theta": theta,
        "oracle_disc": oracle_disc,
        "oracle_diff": oracle_diff,
        "oracle_responses": oracle_responses,
    }


def sample_unique_combinations(n_models, k, n_episodes, seed):
    total = math.comb(n_models, k)
    if n_episodes > total:
        raise ValueError(f"Requested {n_episodes} episodes, but only {total} combinations exist.")
    rng = np.random.default_rng(seed)
    combinations = []
    seen = set()
    while len(combinations) < n_episodes:
        combination = tuple(sorted(rng.choice(n_models, size=k, replace=False).tolist()))
        if combination not in seen:
            seen.add(combination)
            combinations.append(combination)
    return combinations, total


def fit_episode(theta, responses, prior, steps, lr, prior_strength, grad_clip, log_every):
    n_items = responses.shape[1]
    dim = theta.shape[1]
    dtype = theta.dtype
    device = theta.device

    disc_mean = prior["disc_mean"].to(device=device, dtype=dtype)
    disc_std = prior["disc_std"].to(device=device, dtype=dtype)
    diff_mean = prior["diff_mean"].to(device=device, dtype=dtype)
    diff_std = prior["diff_std"].to(device=device, dtype=dtype)

    raw_disc = torch.nn.Parameter(
        inverse_softplus(disc_mean.clamp_min(1e-4)).expand(n_items, dim).clone()
    )
    diff = torch.nn.Parameter(diff_mean.expand(n_items, dim).clone())
    optimizer = torch.optim.Adam([raw_disc, diff], lr=lr)

    diagnostics = []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        disc = F.softplus(raw_disc)
        logits = (disc[None, :, :] * (theta[:, None, :] - diff[None, :, :])).sum(dim=-1)
        bce = F.binary_cross_entropy_with_logits(logits, responses)
        disc_penalty = (((disc - disc_mean) / disc_std) ** 2).mean()
        diff_penalty = (((diff - diff_mean) / diff_std) ** 2).mean()
        loss = bce + prior_strength * 0.5 * (disc_penalty + diff_penalty)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_([raw_disc, diff], grad_clip)
        optimizer.step()

        if step == 1 or step == steps or (log_every > 0 and step % log_every == 0):
            diagnostics.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "bce": float(bce.detach().cpu()),
                    "disc_penalty": float(disc_penalty.detach().cpu()),
                    "diff_penalty": float(diff_penalty.detach().cpu()),
                }
            )

    with torch.no_grad():
        disc = F.softplus(raw_disc)
        logits = (disc[None, :, :] * (theta[:, None, :] - diff[None, :, :])).sum(dim=-1)
        probabilities = torch.sigmoid(logits)
        final_bce = F.binary_cross_entropy_with_logits(logits, responses)

    return (
        disc.detach().cpu().numpy().astype(np.float32),
        diff.detach().cpu().numpy().astype(np.float32),
        probabilities.detach().cpu().numpy().astype(np.float32),
        float(final_bce.detach().cpu()),
        diagnostics,
    )


def append_manifest(path, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    oracle_dir = Path(args.oracle_dir)
    response_path = Path(args.responses)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else oracle_dir / f"fixed_theta_pyirt_k{args.models_per_episode}_episodes"
    )
    episodes_dir = out_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    device = torch.device(args.device)
    inputs = load_inputs(oracle_dir, response_path)
    combinations, total_combinations = sample_unique_combinations(
        len(inputs["oracle_model_indices"]),
        args.models_per_episode,
        args.n_episodes,
        args.seed,
    )

    oracle_disc = inputs["oracle_disc"]
    oracle_diff = inputs["oracle_diff"]
    prior = {
        "disc_mean": torch.from_numpy(oracle_disc.mean(axis=0)),
        "disc_std": torch.from_numpy(oracle_disc.std(axis=0).clip(min=0.1)),
        "diff_mean": torch.from_numpy(oracle_diff.mean(axis=0)),
        "diff_std": torch.from_numpy(oracle_diff.std(axis=0).clip(min=0.1)),
    }
    config = {
        "oracle_dir": str(oracle_dir.resolve()),
        "responses": str(response_path.resolve()),
        "n_oracle_models": int(len(inputs["oracle_model_indices"])),
        "n_train_items": int(len(inputs["train_items"])),
        "models_per_episode": args.models_per_episode,
        "n_episodes_requested": args.n_episodes,
        "total_possible_combinations": total_combinations,
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
        "prior_strength": args.prior_strength,
        "grad_clip": args.grad_clip,
        "device": str(device),
        "disc_prior_mean": prior["disc_mean"].tolist(),
        "disc_prior_std": prior["disc_std"].tolist(),
        "diff_prior_mean": prior["diff_mean"].tolist(),
        "diff_prior_std": prior["diff_std"].tolist(),
        "parameterization": "py-irt multidim_2pl: sum(disc * (theta - diff))",
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    print(json.dumps(config, indent=2))
    for episode_id, local_indices_tuple in enumerate(combinations):
        episode_path = episodes_dir / f"episode_{episode_id:06d}.npz"
        if episode_path.exists() and not args.force:
            print(f"skip episode {episode_id}: {episode_path} exists")
            continue

        local_indices = np.asarray(local_indices_tuple, dtype=np.int32)
        global_indices = inputs["oracle_model_indices"][local_indices]
        episode_theta_np = inputs["theta"][local_indices]
        episode_responses_np = inputs["oracle_responses"][local_indices]

        episode_theta = torch.from_numpy(episode_theta_np).to(device)
        episode_responses = torch.from_numpy(episode_responses_np.astype(np.float32)).to(device)
        disc, diff, probabilities, final_bce, diagnostics = fit_episode(
            episode_theta,
            episode_responses,
            prior,
            args.steps,
            args.lr,
            args.prior_strength,
            args.grad_clip,
            args.log_every,
        )
        disc_delta = oracle_disc - disc
        diff_delta = oracle_diff - diff
        combination_hash = hashlib.sha256(local_indices.tobytes()).hexdigest()[:16]

        np.savez_compressed(
            episode_path,
            episode_id=np.int32(episode_id),
            combination_hash=np.asarray(combination_hash),
            oracle_local_model_indices=local_indices,
            global_model_indices=global_indices,
            model_names=inputs["model_names"][global_indices],
            theta=episode_theta_np.astype(np.float32),
            responses=episode_responses_np.astype(np.int8),
            disc=disc,
            diff=diff,
            disc_delta=disc_delta.astype(np.float32),
            diff_delta=diff_delta.astype(np.float32),
            fitted_probabilities=probabilities,
            all_correct=(episode_responses_np.sum(axis=0) == args.models_per_episode),
            all_incorrect=(episode_responses_np.sum(axis=0) == 0),
        )
        row = {
            "episode_id": episode_id,
            "combination_hash": combination_hash,
            "oracle_local_model_indices": " ".join(map(str, local_indices.tolist())),
            "global_model_indices": " ".join(map(str, global_indices.tolist())),
            "final_bce": final_bce,
            "mean_abs_disc_delta": float(np.abs(disc_delta).mean()),
            "mean_abs_diff_delta": float(np.abs(diff_delta).mean()),
            "all_correct_items": int((episode_responses_np.sum(axis=0) == args.models_per_episode).sum()),
            "all_incorrect_items": int((episode_responses_np.sum(axis=0) == 0).sum()),
            "path": str(episode_path),
        }
        append_manifest(manifest_path, row)
        with (episodes_dir / f"episode_{episode_id:06d}_diagnostics.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(diagnostics, handle, indent=2)
        print(
            f"episode={episode_id} models={local_indices.tolist()} bce={final_bce:.4f} "
            f"mean_abs_disc_delta={row['mean_abs_disc_delta']:.4f} "
            f"mean_abs_diff_delta={row['mean_abs_diff_delta']:.4f}"
        )


if __name__ == "__main__":
    main()
