from pathlib import Path
import argparse
import csv
import json
import shutil

import numpy as np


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
        description=(
            "Copy existing 5-model fixed-theta episodes and relabel their residuals "
            "against the 300-model fixed-theta training Oracle."
        )
    )
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--source-dir")
    parser.add_argument("--fixed-theta-oracle")
    parser.add_argument("--out-dir")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def relabel_episode(source_path, destination_path, oracle_disc, oracle_diff):
    with np.load(source_path, allow_pickle=True) as loaded:
        episode = {key: loaded[key] for key in loaded.files}
    if episode["disc"].shape != oracle_disc.shape:
        raise ValueError(f"{source_path}: disc shape does not match fixed-theta Oracle.")
    if episode["diff"].shape != oracle_diff.shape:
        raise ValueError(f"{source_path}: diff shape does not match fixed-theta Oracle.")

    disc_delta = np.asarray(oracle_disc - episode["disc"], dtype=np.float32)
    diff_delta = np.asarray(oracle_diff - episode["diff"], dtype=np.float32)
    episode["disc_delta"] = disc_delta
    episode["diff_delta"] = diff_delta
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination_path, **episode)
    return {
        "mean_abs_disc_delta": float(np.abs(disc_delta).mean()),
        "mean_abs_diff_delta": float(np.abs(diff_delta).mean()),
    }


def write_manifest(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    oracle_dir = Path(args.oracle_dir)
    source_dir = (
        Path(args.source_dir)
        if args.source_dir
        else oracle_dir / "fixed_theta_pyirt_k5_episodes"
    )
    oracle_path = (
        Path(args.fixed_theta_oracle)
        if args.fixed_theta_oracle
        else oracle_dir / "train_fixed_theta_oracle" / "train_fixed_theta_oracle.npz"
    )
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else oracle_dir / "fixed_theta_consistent_k5_episodes"
    )
    episodes_dir = out_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    with np.load(oracle_path) as loaded:
        oracle_disc = loaded["disc"].astype(np.float32)
        oracle_diff = loaded["diff"].astype(np.float32)

    source_paths = sorted((source_dir / "episodes").glob("episode_*.npz"))
    if not source_paths:
        raise FileNotFoundError(f"No episode npz files found in {source_dir / 'episodes'}")

    rows = []
    for index, source_path in enumerate(source_paths):
        destination_path = episodes_dir / source_path.name
        if destination_path.exists() and not args.force:
            raise FileExistsError(
                f"{destination_path} already exists; use --force to replace outputs."
            )
        summary = relabel_episode(
            source_path, destination_path, oracle_disc, oracle_diff
        )
        with np.load(destination_path, allow_pickle=True) as episode:
            episode_id = (
                int(episode["episode_id"])
                if "episode_id" in episode
                else int(source_path.stem.split("_")[-1])
            )
            row = {
                "episode_id": episode_id,
                "mean_abs_disc_delta": summary["mean_abs_disc_delta"],
                "mean_abs_diff_delta": summary["mean_abs_diff_delta"],
                "source_path": str(source_path.resolve()),
                "path": str(destination_path.resolve()),
            }
        rows.append(row)
        diagnostic_source = source_path.with_name(f"{source_path.stem}_diagnostics.json")
        if diagnostic_source.exists():
            shutil.copy2(diagnostic_source, episodes_dir / diagnostic_source.name)
        if (index + 1) % 100 == 0 or index + 1 == len(source_paths):
            print(f"relabeled {index + 1}/{len(source_paths)} episodes")

    write_manifest(out_dir / "manifest.csv", rows)
    config = {
        "source_dir": str(source_dir.resolve()),
        "fixed_theta_oracle": str(oracle_path.resolve()),
        "out_dir": str(out_dir.resolve()),
        "n_episodes": len(rows),
        "label_definition": "300-model fixed-theta Oracle minus 5-model fixed-theta episode",
        "episode_parameters_reused": True,
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
