from pathlib import Path
import argparse
import json

import numpy as np
import torch

try:
    from scripts.generate_fixed_theta_episodes import fit_episode, load_inputs
except ImportError:
    from generate_fixed_theta_episodes import fit_episode, load_inputs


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
            "Fit a 300-model fixed-theta Oracle for the original Oracle-training "
            "questions without modifying the original py-irt Oracle."
        )
    )
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--responses", default=str(DEFAULT_RESPONSES))
    parser.add_argument("--out-dir")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--prior-strength", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def make_prior(oracle_disc, oracle_diff):
    return {
        "disc_mean": torch.from_numpy(oracle_disc.mean(axis=0)),
        "disc_std": torch.from_numpy(oracle_disc.std(axis=0).clip(min=0.1)),
        "diff_mean": torch.from_numpy(oracle_diff.mean(axis=0)),
        "diff_std": torch.from_numpy(oracle_diff.std(axis=0).clip(min=0.1)),
    }


def fit_train_fixed_theta_oracle(
    theta,
    responses,
    prior,
    steps,
    lr,
    prior_strength,
    grad_clip,
    log_every,
    device,
):
    disc, diff, probabilities, bce, diagnostics = fit_episode(
        torch.from_numpy(np.asarray(theta, dtype=np.float32)).to(device),
        torch.from_numpy(np.asarray(responses, dtype=np.float32)).to(device),
        prior,
        steps,
        lr,
        prior_strength,
        grad_clip,
        log_every,
    )
    return {
        "disc": disc,
        "diff": diff,
        "fitted_probabilities": probabilities,
        "bce": bce,
        "diagnostics": diagnostics,
    }


def main():
    args = parse_args()
    oracle_dir = Path(args.oracle_dir)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else oracle_dir / "train_fixed_theta_oracle"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "train_fixed_theta_oracle.npz"
    if output_path.exists() and not args.force:
        raise FileExistsError(f"{output_path} already exists; use --force to replace it.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(args.device)

    inputs = load_inputs(oracle_dir, Path(args.responses))
    prior = make_prior(inputs["oracle_disc"], inputs["oracle_diff"])
    result = fit_train_fixed_theta_oracle(
        inputs["theta"],
        inputs["oracle_responses"],
        prior,
        args.steps,
        args.lr,
        args.prior_strength,
        args.grad_clip,
        args.log_every,
        device,
    )
    np.savez_compressed(
        output_path,
        disc=result["disc"],
        diff=result["diff"],
        fitted_probabilities=result["fitted_probabilities"],
        responses=inputs["oracle_responses"],
        train_items=inputs["train_items"],
        oracle_model_indices=inputs["oracle_model_indices"],
        bce=np.float32(result["bce"]),
    )
    with (out_dir / "diagnostics.json").open("w", encoding="utf-8") as handle:
        json.dump(result["diagnostics"], handle, indent=2)
    config = {
        **vars(args),
        "oracle_dir": str(oracle_dir.resolve()),
        "responses": str(Path(args.responses).resolve()),
        "output": str(output_path.resolve()),
        "n_models": int(inputs["theta"].shape[0]),
        "n_items": int(inputs["oracle_responses"].shape[1]),
        "theta_dim": int(inputs["theta"].shape[1]),
        "bce": result["bce"],
        "parameterization": "py-irt multidim_2pl: sum(disc * (theta - diff))",
        "label_role": "300-model fixed-theta training Oracle",
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
