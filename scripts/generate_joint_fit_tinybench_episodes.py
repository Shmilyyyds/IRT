from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import time

import jsonlines
import numpy as np
import pandas as pd

try:
    from scripts.run_tinybench_anchor_comparison import parse_int_spec, write_json
except ImportError:
    from run_tinybench_anchor_comparison import parse_int_spec, write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE_DIR = ROOT / "tinyBenchmarks/tutorials/data/oracle_2d_global400_filtered"
DEFAULT_RESPONSES = ROOT / "data/global_selected_400_data_wide_filtered.csv"
DEFAULT_EPISODES = (
    ROOT / "results/residual_model_llama_embedding_fixed_consistent/corrected_irt_parameters"
)
DEFAULT_OUT = ROOT / "results/tinybench_joint_fit_official/parameters"
DEFAULT_WORK = ROOT / "results/tinybench_joint_fit_official/work"


def create_irt_dataset(responses, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(path, mode="w") as writer:
        for subject_id, row in enumerate(np.asarray(responses)):
            writer.write(
                {
                    "subject_id": str(subject_id),
                    "responses": {
                        f"q{item_id}": int(value) for item_id, value in enumerate(row)
                    },
                }
            )


def load_native_parameters(path, expected_items):
    parameters = json.loads(Path(path).read_text(encoding="utf-8"))
    disc_native = np.asarray(parameters["disc"], dtype=np.float32)
    diff_native = np.asarray(parameters["diff"], dtype=np.float32)
    ability = np.asarray(parameters["ability"], dtype=np.float32)
    if diff_native.ndim == 1:
        diff_native = diff_native[:, None]
    if disc_native.shape != diff_native.shape:
        raise ValueError("Native py-irt disc and diff shapes differ.")
    item_ids = parameters.get("item_ids", {})
    ordered_names = [item_ids[str(index)] for index in range(len(disc_native))]
    local_indices = np.asarray(
        [int(name[1:]) if name.startswith("q") else -1 for name in ordered_names],
        dtype=np.int64,
    )
    if sorted(local_indices.tolist()) != list(range(expected_items)):
        raise ValueError("py-irt item_ids do not cover q0 through qN exactly once.")
    order = np.argsort(local_indices)
    disc = disc_native[order]
    diff = diff_native[order]
    if not np.all(np.isfinite(disc)) or not np.all(np.isfinite(diff)):
        raise ValueError("Joint-fit item parameters contain nonfinite values.")
    return disc, diff, ability


def build_export_payload(episode, disc, diff, ability):
    if disc.shape != diff.shape or len(disc) != len(episode["item_keys"]):
        raise ValueError("Joint-fit parameters do not align with episode items.")
    return {
        "item_keys": np.asarray(episode["item_keys"]).astype(str),
        "joint_disc": np.asarray(disc, dtype=np.float32),
        "joint_diff": np.asarray(diff, dtype=np.float32),
        "joint_theta": np.asarray(ability, dtype=np.float32),
        "oracle_local_model_indices": np.asarray(
            episode["oracle_local_model_indices"], dtype=np.int32
        ),
        "global_model_indices": np.asarray(episode["global_model_indices"], dtype=np.int32),
        "model_names": np.asarray(episode["model_names"]).astype(str),
    }


def py_irt_command(dataset, output_dir, args, learning_rate):
    executable = Path(sys.executable).parent / "Scripts" / "py-irt.exe"
    py_irt = str(executable) if executable.exists() else "py-irt"
    return [
        py_irt,
        "train",
        "multidim_2pl",
        str(dataset),
        str(output_dir),
        "--dims",
        str(args.dims),
        "--lr",
        str(learning_rate),
        "--epochs",
        str(args.epochs),
        "--device",
        args.device,
        "--priors",
        "hierarchical",
        "--seed",
        str(args.training_seed),
        "--deterministic",
        "--log-every",
        str(max(args.log_every, 1)),
    ]


def train_episode(dataset, episode_work_dir, args):
    learning_rates = [args.lr] + [
        float(value) for value in args.retry_lrs.split(",") if value.strip()
    ]
    failures = []
    for attempt, learning_rate in enumerate(dict.fromkeys(learning_rates)):
        attempt_dir = episode_work_dir / f"attempt_{attempt}_lr_{str(learning_rate).replace('.', 'p')}"
        parameters_path = attempt_dir / "best_parameters.json"
        if parameters_path.exists():
            return parameters_path, learning_rate
        if attempt_dir.exists():
            shutil.rmtree(attempt_dir)
        attempt_dir.mkdir(parents=True)
        log_path = attempt_dir / "train.log"
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            result = subprocess.run(
                py_irt_command(dataset, attempt_dir, args, learning_rate),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode == 0 and parameters_path.exists():
            return parameters_path, learning_rate
        failures.append(f"lr={learning_rate}, exit={result.returncode}, log={log_path}")
    raise RuntimeError("py-irt training failed:\n" + "\n".join(failures))


def main():
    parser = argparse.ArgumentParser(
        description="Jointly fit theta and item parameters for the existing 5-model episodes."
    )
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--responses", default=str(DEFAULT_RESPONSES))
    parser.add_argument("--episodes-dir", default=str(DEFAULT_EPISODES))
    parser.add_argument("--episodes", default="0:99")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK))
    parser.add_argument("--dims", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--retry-lrs", default="0.03,0.01,0.003")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    oracle_dir = Path(args.oracle_dir)
    heldout_items = np.load(oracle_dir / "heldout_items.npy")
    responses = pd.read_csv(args.responses).iloc[:, 1:].to_numpy(dtype=np.int8)
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for episode_id in parse_int_spec(args.episodes):
        source = Path(args.episodes_dir) / f"episode_{episode_id:06d}.npz"
        destination = out_dir / f"episode_{episode_id:06d}.npz"
        if destination.exists() and not args.force:
            print(f"skip existing episode {episode_id}: {destination}", flush=True)
            continue
        with np.load(source, allow_pickle=True) as loaded:
            episode = {key: loaded[key] for key in loaded.files}
        episode_responses = responses[
            np.ix_(episode["global_model_indices"].astype(int), heldout_items)
        ]
        if episode_responses.shape != (len(episode["global_model_indices"]), len(episode["item_keys"])):
            raise ValueError(f"Response shape mismatch for episode {episode_id}.")
        episode_work = work_dir / f"episode_{episode_id:06d}"
        dataset = episode_work / "irt_dataset.jsonlines"
        if args.force or not dataset.exists():
            create_irt_dataset(episode_responses, dataset)
        started = time.perf_counter()
        parameters_path, successful_lr = train_episode(dataset, episode_work, args)
        disc, diff, ability = load_native_parameters(parameters_path, len(episode["item_keys"]))
        np.savez_compressed(destination, **build_export_payload(episode, disc, diff, ability))
        elapsed = time.perf_counter() - started
        rows.append(
            {
                "episode": episode_id,
                "successful_lr": successful_lr,
                "seconds": elapsed,
                "n_items": len(disc),
                "n_models": len(ability),
            }
        )
        print(f"completed joint-fit episode {episode_id} in {elapsed / 60:.1f} min", flush=True)
    write_json(
        out_dir / "config.json",
        {
            **vars(args),
            "parameterization": "native_py_irt_multidim_2pl",
            "selection_representation": "[disc_dimensions, diff_dimensions]",
            "oracle_scaler_applied": False,
            "layer_scope": "A_only",
            "completed_this_invocation": rows,
        },
    )


if __name__ == "__main__":
    main()
