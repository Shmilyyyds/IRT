from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import pairwise_distances


ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "tinyBenchmarks" / "tutorials"
if str(TUTORIALS) not in sys.path:
    sys.path.insert(0, str(TUTORIALS))

from irt import estimate_ability_parameters  # noqa: E402
from utils import item_curve  # noqa: E402


def item_representation(disc, diff):
    disc = np.asarray(disc, dtype=np.float64)
    diff = np.asarray(diff, dtype=np.float64)
    if disc.shape != diff.shape or disc.ndim != 2:
        raise ValueError("disc and diff must have identical (items, dimensions) shapes.")
    result = np.column_stack([disc, np.sum(disc * diff, axis=1)])
    if not np.all(np.isfinite(result)):
        raise ValueError("Item representations must be finite.")
    return result


def joint_fit_official_representation(disc, diff):
    disc = np.asarray(disc, dtype=np.float64)
    diff = np.asarray(diff, dtype=np.float64)
    if disc.shape != diff.shape or disc.ndim != 2:
        raise ValueError("disc and diff must have identical (items, dimensions) shapes.")
    result = np.hstack([disc, diff])
    if not np.all(np.isfinite(result)):
        raise ValueError("Joint-fit item representations must be finite.")
    return result


def to_official_irt_parameters(disc, diff):
    representation = item_representation(disc, diff)
    a = np.asarray(disc, dtype=np.float64).T[None, :, :]
    # The tutorial item_curve sums over dimensions after broadcasting B.
    b = (representation[:, -1] / disc.shape[1])[None, None, :]
    return a, b


def official_probabilities(theta, disc, diff):
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim == 1:
        theta = theta[None, :]
    a, b = to_official_irt_parameters(disc, diff)
    return np.vstack(
        [item_curve(row.reshape(1, theta.shape[1], 1), a, b).reshape(-1) for row in theta]
    )


def official_fit_theta(responses, selected, disc, diff):
    selected = np.asarray(selected, dtype=np.int64)
    a, b = to_official_irt_parameters(disc, diff)
    return estimate_ability_parameters(
        np.asarray(responses)[selected], a[:, :, selected], b[:, :, selected]
    )


def fit_scaler(representations, eps=1e-8):
    representations = np.asarray(representations, dtype=np.float64)
    mean = representations.mean(axis=0)
    std = representations.std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return {"mean": mean, "std": std}


def transform_representation(representations, scaler):
    values = (
        np.asarray(representations, dtype=np.float64) - np.asarray(scaler["mean"])
    ) / np.asarray(scaler["std"])
    if not np.all(np.isfinite(values)):
        raise ValueError("Scaled representations must be finite.")
    return values


def equal_benchmark_allocations(benchmark_names, total_budget, rotation=0):
    names = list(benchmark_names)
    if total_budget < 0 or not names:
        raise ValueError("A nonnegative budget and benchmark names are required.")
    base, remainder = divmod(int(total_budget), len(names))
    result = {name: base for name in names}
    for offset in range(remainder):
        result[names[(rotation + offset) % len(names)]] += 1
    return result


def global_balanced_item_weights(benchmark_labels):
    labels = np.asarray(benchmark_labels).astype(str)
    names, counts = np.unique(labels, return_counts=True)
    count_by_name = dict(zip(names, counts))
    return np.asarray(
        [1.0 / (len(names) * count_by_name[label]) for label in labels],
        dtype=np.float64,
    )


def _nearest_unique(centers, representations):
    distances = pairwise_distances(centers, representations, metric="euclidean")
    original = distances.argmin(axis=1)
    selected = []
    used = set()
    for row in distances:
        for local_index in np.argsort(row, kind="stable"):
            candidate = int(local_index)
            if candidate not in used:
                selected.append(candidate)
                used.add(candidate)
                break
    return np.asarray(selected, dtype=np.int64), original.astype(np.int64)


def select_official_anchors(
    representations,
    item_indices,
    item_balance_weights,
    n_anchors,
    seed,
):
    item_indices = np.asarray(item_indices, dtype=np.int64)
    x = np.asarray(representations, dtype=np.float64)
    weights = np.asarray(item_balance_weights, dtype=np.float64)
    if len(x) != len(item_indices) or len(weights) != len(item_indices):
        raise ValueError("Representations, item indices, and weights must align.")
    if n_anchors < 1 or n_anchors > len(item_indices):
        raise ValueError("n_anchors must be between 1 and the number of items.")
    normalized = weights / weights.sum()
    kmeans = KMeans(n_clusters=n_anchors, n_init="auto", random_state=int(seed))
    kmeans.fit(x, sample_weight=normalized)
    selected_local, original_local = _nearest_unique(kmeans.cluster_centers_, x)
    anchor_weights = np.asarray(
        [normalized[kmeans.labels_ == cluster].sum() for cluster in range(n_anchors)]
    )
    anchor_weights /= anchor_weights.sum()
    return (
        item_indices[selected_local],
        anchor_weights,
        {
            "original_nearest": item_indices[original_local],
            "labels": kmeans.labels_.astype(np.int32),
            "selected_local": selected_local,
        },
    )


def select_stratified_random(benchmark_labels, allocations, seed):
    labels = np.asarray(benchmark_labels).astype(str)
    rng = np.random.default_rng(seed)
    selected = []
    for benchmark, count in allocations.items():
        candidates = np.flatnonzero(labels == benchmark)
        selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
    return np.asarray(selected, dtype=np.int64)


def select_global_balanced_random(benchmark_labels, budget, seed):
    labels = np.asarray(benchmark_labels).astype(str)
    names = np.unique(labels)
    rng = np.random.default_rng(seed)
    remaining = {name: list(np.flatnonzero(labels == name)) for name in names}
    selected = []
    while len(selected) < budget:
        available = [name for name in names if remaining[name]]
        name = str(rng.choice(available))
        position = int(rng.integers(len(remaining[name])))
        selected.append(remaining[name].pop(position))
    return np.asarray(selected, dtype=np.int64)


def pirt_scores(responses, probabilities, selected, scenario_items, balance_weights):
    responses = np.asarray(responses, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    selected = np.intersect1d(selected, scenario_items)
    scenario_items = np.asarray(scenario_items, dtype=np.int64)
    unseen = np.setdiff1d(scenario_items, selected)
    weights = np.asarray(balance_weights, dtype=np.float64)
    if len(selected):
        data_part = (responses[:, selected] * weights[selected]).mean(axis=1)
    else:
        data_part = np.zeros(responses.shape[0])
    if len(unseen):
        irt_part = (probabilities[:, unseen] * weights[unseen]).mean(axis=1)
    else:
        irt_part = np.zeros(responses.shape[0])
    observed_fraction = len(selected) / len(scenario_items)
    return observed_fraction * data_part + (1.0 - observed_fraction) * irt_part


def gpirt_scores(raw_scores, pirt_values, gpirt_lambda):
    return gpirt_lambda * np.asarray(raw_scores) + (1.0 - gpirt_lambda) * np.asarray(
        pirt_values
    )


def pairwise_acc_delta(true_scores, predicted_scores, delta=0.02):
    true_scores = np.asarray(true_scores)
    predicted_scores = np.asarray(predicted_scores)
    total = correct = ties = 0
    for index in range(len(true_scores)):
        true_diff = true_scores[index + 1 :] - true_scores[index]
        pred_diff = predicted_scores[index + 1 :] - predicted_scores[index]
        mask = (np.abs(true_diff) > 0) & (np.abs(true_diff) < delta)
        total += int(mask.sum())
        correct += int(np.sum(np.sign(true_diff[mask]) == np.sign(pred_diff[mask])))
        ties += int(np.sum(pred_diff[mask] == 0))
    return correct / total if total else np.nan, correct, total, ties


def score_metrics(true_scores, predicted_scores):
    pairwise, _, n_pairs, ties = pairwise_acc_delta(true_scores, predicted_scores)
    return {
        "mae": float(np.mean(np.abs(np.asarray(predicted_scores) - true_scores))),
        "rmse": float(
            np.sqrt(np.mean((np.asarray(predicted_scores) - np.asarray(true_scores)) ** 2))
        ),
        "spearman": float(spearmanr(true_scores, predicted_scores).statistic),
        "pairwise_delta2": pairwise,
        "n_pairs_delta2": n_pairs,
        "pairwise_ties": ties,
    }
