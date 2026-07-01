from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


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
        description="Prepare item splits, domain ids, and optional text features for residual learning."
    )
    parser.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR))
    parser.add_argument("--out-dir")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--text-features",
        choices=["none", "tfidf-svd"],
        default="tfidf-svd",
    )
    parser.add_argument("--text-dim", type=int, default=128)
    parser.add_argument("--tfidf-max-features", type=int, default=30000)
    return parser.parse_args()


def stratified_item_split(benchmarks, validation_fraction, seed):
    rng = np.random.default_rng(seed)
    train = []
    validation = []
    for benchmark in sorted(pd.unique(benchmarks)):
        indices = np.flatnonzero(benchmarks == benchmark)
        shuffled = rng.permutation(indices)
        n_validation = max(1, int(round(len(indices) * validation_fraction)))
        validation.extend(shuffled[:n_validation].tolist())
        train.extend(shuffled[n_validation:].tolist())
    return np.asarray(sorted(train), dtype=np.int32), np.asarray(
        sorted(validation), dtype=np.int32
    )


def main():
    args = parse_args()
    oracle_dir = Path(args.oracle_dir)
    out_dir = (
        Path(args.out_dir) if args.out_dir else oracle_dir / "residual_experiment"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    items = pd.read_csv(oracle_dir / "items_aligned.csv")
    train_items = np.load(oracle_dir / "train_items.npy")
    heldout_items = np.load(oracle_dir / "heldout_items.npy")
    item_keys = np.load(oracle_dir / "item_keys.npy", allow_pickle=True).astype(str)
    if len(items) != len(item_keys):
        raise ValueError("items_aligned.csv does not match item_keys.npy.")

    all_benchmarks = items["benchmark"].astype(str).to_numpy()
    train_benchmarks = all_benchmarks[train_items]
    residual_train_local, residual_validation_local = stratified_item_split(
        train_benchmarks, args.validation_fraction, args.seed
    )
    if len(np.intersect1d(residual_train_local, residual_validation_local)):
        raise ValueError("Residual train and validation item splits overlap.")
    if not np.array_equal(
        np.sort(np.concatenate([residual_train_local, residual_validation_local])),
        np.arange(len(train_items)),
    ):
        raise ValueError("Residual item splits do not cover all oracle-training items.")

    benchmark_names = sorted(pd.unique(all_benchmarks).tolist())
    benchmark_to_id = {name: index for index, name in enumerate(benchmark_names)}
    domain_ids_all = np.asarray(
        [benchmark_to_id[name] for name in all_benchmarks], dtype=np.int64
    )

    np.save(out_dir / "residual_train_item_local_indices.npy", residual_train_local)
    np.save(
        out_dir / "residual_validation_item_local_indices.npy",
        residual_validation_local,
    )
    np.save(out_dir / "domain_ids_all_items.npy", domain_ids_all)

    text_path = None
    if args.text_features == "tfidf-svd":
        prompts = items["prompt"].fillna("").astype(str).to_numpy()
        fit_global_indices = train_items[residual_train_local]
        vectorizer = TfidfVectorizer(
            max_features=args.tfidf_max_features,
            min_df=2,
            max_df=0.995,
            ngram_range=(1, 2),
            sublinear_tf=True,
            dtype=np.float32,
        )
        train_tfidf = vectorizer.fit_transform(prompts[fit_global_indices])
        effective_dim = min(args.text_dim, train_tfidf.shape[0] - 1, train_tfidf.shape[1] - 1)
        if effective_dim < 1:
            raise ValueError("Not enough TF-IDF features to compute SVD embeddings.")
        svd = TruncatedSVD(n_components=effective_dim, random_state=args.seed)
        svd.fit(train_tfidf)

        chunks = []
        chunk_size = 1000
        for start in range(0, len(prompts), chunk_size):
            chunk_tfidf = vectorizer.transform(prompts[start : start + chunk_size])
            chunks.append(svd.transform(chunk_tfidf).astype(np.float32))
        text_embeddings = np.vstack(chunks)
        text_path = out_dir / "text_embeddings_all_items_tfidf_svd.npy"
        np.save(text_path, text_embeddings)
        with (out_dir / "tfidf_vocabulary.json").open("w", encoding="utf-8") as handle:
            json.dump(vectorizer.vocabulary_, handle)

    counts = {}
    for split_name, local_indices in [
        ("residual_train", residual_train_local),
        ("residual_validation", residual_validation_local),
    ]:
        values, value_counts = np.unique(train_benchmarks[local_indices], return_counts=True)
        counts[split_name] = {
            str(value): int(count) for value, count in zip(values, value_counts)
        }
    metadata = {
        "oracle_dir": str(oracle_dir.resolve()),
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "n_oracle_training_items": int(len(train_items)),
        "n_outer_heldout_items": int(len(heldout_items)),
        "n_residual_train_items": int(len(residual_train_local)),
        "n_residual_validation_items": int(len(residual_validation_local)),
        "benchmark_names": benchmark_names,
        "benchmark_to_id": benchmark_to_id,
        "split_counts": counts,
        "text_features": args.text_features,
        "text_embedding_path": str(text_path.resolve()) if text_path else None,
        "text_dim": int(np.load(text_path, mmap_mode="r").shape[1]) if text_path else 0,
        "text_fit_scope": "residual-training questions only",
    }
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
