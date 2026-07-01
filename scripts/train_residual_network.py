from pathlib import Path
from collections import OrderedDict
import argparse
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE_DIR = (
    ROOT
    / "tinyBenchmarks"
    / "tutorials"
    / "data"
    / "oracle_2d_global400_filtered"
)


class EpisodeCache:
    def __init__(self, episodes_dir, max_size=32):
        self.episodes_dir = Path(episodes_dir)
        self.max_size = max_size
        self.cache = OrderedDict()

    def get(self, episode_id):
        episode_id = int(episode_id)
        if episode_id in self.cache:
            self.cache.move_to_end(episode_id)
            return self.cache[episode_id]
        path = self.episodes_dir / f"episode_{episode_id:06d}.npz"
        with np.load(path, allow_pickle=True) as loaded:
            episode = {key: loaded[key] for key in loaded.files}
        self.cache[episode_id] = episode
        if len(self.cache) > self.max_size:
            self.cache.popitem(last=False)
        return episode


class ResidualNetwork(nn.Module):
    def __init__(
        self,
        theta_dim,
        n_domains,
        text_dim,
        param_dim,
        hidden_dim=128,
        domain_dim=16,
    ):
        super().__init__()
        self.model_encoder = nn.Sequential(
            nn.Linear(theta_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.domain_embedding = nn.Embedding(n_domains, domain_dim)
        self.text_encoder = (
            nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
            )
            if text_dim > 0
            else None
        )
        self.param_dim = param_dim
        item_dim = param_dim + 2 + domain_dim + hidden_dim
        if self.text_encoder is not None:
            item_dim += hidden_dim
        self.head = nn.Sequential(
            nn.Linear(item_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, param_dim),
        )

    def forward(
        self,
        responses,
        theta,
        episode_params,
        flags,
        domain_ids,
        text_features=None,
    ):
        model_features = torch.cat([responses.unsqueeze(-1), theta], dim=-1)
        episode_context = self.model_encoder(model_features).mean(dim=1)
        pieces = [
            episode_context,
            episode_params,
            flags,
            self.domain_embedding(domain_ids),
        ]
        if self.text_encoder is not None:
            pieces.append(self.text_encoder(text_features))
        return self.head(torch.cat(pieces, dim=-1))


def parse_args():
    parser = argparse.ArgumentParser(description="Train a DeepSets residual network.")
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--experiment-dir")
    parser.add_argument("--episodes-dir")
    parser.add_argument("--out-dir")
    parser.add_argument("--text-embeddings")
    parser.add_argument("--train-episode-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--validation-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0, help="Reserved; sampling is in-process.")
    return parser.parse_args()


def split_episodes(episode_ids, train_fraction, seed):
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(episode_ids)
    n_train = int(round(len(shuffled) * train_fraction))
    return np.sort(shuffled[:n_train]), np.sort(shuffled[n_train:])


def get_episode_params(episode, items):
    if "diff" in episode:
        return np.column_stack([episode["disc"][items], episode["diff"][items]]).astype(
            np.float32
        )
    return np.column_stack(
        [episode["disc"][items], episode["effective_diff"][items]]
    ).astype(np.float32)


def get_target_delta(episode, items):
    if "diff_delta" in episode:
        return np.column_stack(
            [episode["disc_delta"][items], episode["diff_delta"][items]]
        ).astype(np.float32)
    return np.column_stack(
        [episode["disc_delta"][items], episode["effective_diff_delta"][items]]
    ).astype(np.float32)


def target_names(param_dim):
    if param_dim == 4:
        return ["disc1", "disc2", "diff1", "diff2"]
    if param_dim == 3:
        return ["disc1", "disc2", "effective_diff"]
    return [f"target{i + 1}" for i in range(param_dim)]


def estimate_normalization(cache, episode_ids, item_indices, seed, n_episodes=50, n_items=2048):
    rng = np.random.default_rng(seed)
    selected_episodes = rng.choice(
        episode_ids, size=min(n_episodes, len(episode_ids)), replace=False
    )
    episode_values = []
    target_values = []
    for episode_id in selected_episodes:
        episode = cache.get(episode_id)
        selected_items = rng.choice(
            item_indices, size=min(n_items, len(item_indices)), replace=False
        )
        episode_values.append(get_episode_params(episode, selected_items))
        target_values.append(get_target_delta(episode, selected_items))
    episode_values = np.vstack(episode_values).astype(np.float32)
    target_values = np.vstack(target_values).astype(np.float32)
    return {
        "episode_mean": episode_values.mean(axis=0),
        "episode_std": episode_values.std(axis=0).clip(min=1e-3),
        "target_mean": target_values.mean(axis=0),
        "target_std": target_values.std(axis=0).clip(min=1e-3),
    }


def sample_batch(
    cache,
    episode_ids,
    item_indices,
    domain_ids_train_items,
    text_embeddings_train_items,
    normalization,
    batch_size,
    rng,
    device,
):
    episode_id = int(rng.choice(episode_ids))
    episode = cache.get(episode_id)
    items = rng.choice(item_indices, size=batch_size, replace=True)
    responses = np.asarray(episode["responses"][:, items].T, dtype=np.float32)
    theta = np.broadcast_to(
        np.asarray(episode["theta"], dtype=np.float32)[None, :, :],
        (batch_size,) + episode["theta"].shape,
    ).copy()
    episode_params = get_episode_params(episode, items)
    targets = get_target_delta(episode, items)
    flags = np.column_stack(
        [episode["all_correct"][items], episode["all_incorrect"][items]]
    ).astype(np.float32)

    episode_params = (
        episode_params - normalization["episode_mean"]
    ) / normalization["episode_std"]
    targets = (targets - normalization["target_mean"]) / normalization["target_std"]
    text = (
        np.asarray(text_embeddings_train_items[items], dtype=np.float32)
        if text_embeddings_train_items is not None
        else None
    )
    return {
        "responses": torch.from_numpy(responses).to(device),
        "theta": torch.from_numpy(theta).to(device),
        "episode_params": torch.from_numpy(episode_params).to(device),
        "targets": torch.from_numpy(targets).to(device),
        "flags": torch.from_numpy(flags).to(device),
        "domain_ids": torch.from_numpy(domain_ids_train_items[items]).to(device),
        "text": torch.from_numpy(text).to(device) if text is not None else None,
    }


def run_steps(
    model,
    optimizer,
    cache,
    episode_ids,
    item_indices,
    domain_ids_train_items,
    text_embeddings_train_items,
    normalization,
    steps,
    batch_size,
    rng,
    device,
):
    training = optimizer is not None
    model.train(training)
    losses = []
    component_abs = []
    for _ in range(steps):
        batch = sample_batch(
            cache,
            episode_ids,
            item_indices,
            domain_ids_train_items,
            text_embeddings_train_items,
            normalization,
            batch_size,
            rng,
            device,
        )
        with torch.set_grad_enabled(training):
            predictions = model(
                batch["responses"],
                batch["theta"],
                batch["episode_params"],
                batch["flags"],
                batch["domain_ids"],
                batch["text"],
            )
            loss = F.smooth_l1_loss(predictions, batch["targets"])
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        component_abs.append(
            torch.abs(predictions.detach() - batch["targets"]).mean(dim=0).cpu().numpy()
        )
    return float(np.mean(losses)), np.mean(component_abs, axis=0).tolist()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    oracle_dir = Path(args.oracle_dir)
    experiment_dir = (
        Path(args.experiment_dir)
        if args.experiment_dir
        else oracle_dir / "residual_experiment"
    )
    episodes_dir = (
        Path(args.episodes_dir)
        if args.episodes_dir
        else oracle_dir / "fixed_theta_pyirt_k5_episodes" / "episodes"
    )
    out_dir = (
        Path(args.out_dir) if args.out_dir else experiment_dir / "residual_model"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(args.device)

    manifest = pd.read_csv(episodes_dir.parent / "manifest.csv")
    episode_ids = np.sort(manifest["episode_id"].unique())
    train_episode_ids, validation_episode_ids = split_episodes(
        episode_ids, args.train_episode_fraction, args.seed
    )
    train_item_indices = np.load(
        experiment_dir / "residual_train_item_local_indices.npy"
    )
    validation_item_indices = np.load(
        experiment_dir / "residual_validation_item_local_indices.npy"
    )
    train_items = np.load(oracle_dir / "train_items.npy")
    domain_ids_all = np.load(experiment_dir / "domain_ids_all_items.npy")
    domain_ids_train_items = domain_ids_all[train_items].astype(np.int64)

    text_path = Path(args.text_embeddings) if args.text_embeddings else None
    if text_path is None:
        metadata = json.load(open(experiment_dir / "metadata.json", encoding="utf-8"))
        if metadata["text_embedding_path"]:
            text_path = Path(metadata["text_embedding_path"])
    text_embeddings_train_items = None
    text_dim = 0
    if text_path:
        all_text = np.load(text_path, mmap_mode="r")
        text_embeddings_train_items = all_text[train_items]
        text_dim = int(all_text.shape[1])

    cache = EpisodeCache(episodes_dir, args.cache_size)
    normalization = estimate_normalization(
        cache, train_episode_ids, train_item_indices, args.seed
    )
    np.savez(out_dir / "normalization.npz", **normalization)

    sample_episode = cache.get(train_episode_ids[0])
    param_dim = get_episode_params(
        sample_episode, np.asarray([0], dtype=np.int64)
    ).shape[1]
    names = target_names(param_dim)
    n_domains = int(domain_ids_all.max()) + 1
    model = ResidualNetwork(
        theta_dim=sample_episode["theta"].shape[1],
        n_domains=n_domains,
        text_dim=text_dim,
        param_dim=param_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_rng = np.random.default_rng(args.seed)
    validation_rng = np.random.default_rng(args.seed + 1)

    config = {
        **vars(args),
        "oracle_dir": str(oracle_dir.resolve()),
        "experiment_dir": str(experiment_dir.resolve()),
        "episodes_dir": str(episodes_dir.resolve()),
        "out_dir": str(out_dir.resolve()),
        "text_embeddings": str(text_path.resolve()) if text_path else None,
        "text_dim": text_dim,
        "param_dim": param_dim,
        "target_names": names,
        "n_train_episodes": int(len(train_episode_ids)),
        "n_validation_episodes": int(len(validation_episode_ids)),
        "n_train_items": int(len(train_item_indices)),
        "n_validation_items": int(len(validation_item_indices)),
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    np.save(out_dir / "train_episode_ids.npy", train_episode_ids)
    np.save(out_dir / "validation_episode_ids.npy", validation_episode_ids)

    history = []
    best_validation = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_abs = run_steps(
            model,
            optimizer,
            cache,
            train_episode_ids,
            train_item_indices,
            domain_ids_train_items,
            text_embeddings_train_items,
            normalization,
            args.steps_per_epoch,
            args.batch_size,
            train_rng,
            device,
        )
        validation_loss, validation_abs = run_steps(
            model,
            None,
            cache,
            validation_episode_ids,
            validation_item_indices,
            domain_ids_train_items,
            text_embeddings_train_items,
            normalization,
            args.validation_steps,
            args.batch_size,
            validation_rng,
            device,
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        }
        for name, value in zip(names, train_abs):
            row[f"train_abs_{name}_std"] = value
        for name, value in zip(names, validation_abs):
            row[f"validation_abs_{name}_std"] = value
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        torch.save(
            {"model_state": model.state_dict(), "epoch": epoch, "config": config},
            out_dir / "last.pt",
        )
        if validation_loss < best_validation:
            best_validation = validation_loss
            torch.save(
                {"model_state": model.state_dict(), "epoch": epoch, "config": config},
                out_dir / "best.pt",
            )
        print(json.dumps(row))


if __name__ == "__main__":
    main()
