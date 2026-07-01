from pathlib import Path
import argparse
import pickle
import sys

import numpy as np
from scipy.stats import spearmanr
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "tinyBenchmarks" / "tutorials"
sys.path.insert(0, str(TUTORIALS))

from irt import estimate_ability_parameters, item_curve, load_irt_parameters  # noqa: E402
from utils import create_responses, prepare_data, scenarios  # noqa: E402


DELTA = 0.02


def mmlu_balance_weights(y, scenarios_position, subscenarios_position):
    weights = np.ones(y.shape[1])
    n_items = len(scenarios_position["mmlu"])
    n_subscenarios = len(scenarios["mmlu"])
    for subscenario in scenarios["mmlu"]:
        item_positions = subscenarios_position["mmlu"][subscenario]
        weights[item_positions] = n_items / (n_subscenarios * len(item_positions))
    return weights


def weighted_subset_scores(y_test, item_indices, balance_weights):
    weights = balance_weights[item_indices].astype(float)
    weights = weights / weights.sum()
    return y_test[:, item_indices] @ weights


def pairwise_acc_delta(true_scores, predicted_scores, delta=DELTA):
    total = 0
    correct = 0
    for i in range(len(true_scores)):
        true_diff = true_scores[i + 1 :] - true_scores[i]
        pred_diff = predicted_scores[i + 1 :] - predicted_scores[i]
        mask = (np.abs(true_diff) > 0) & (np.abs(true_diff) < delta)
        if not np.any(mask):
            continue
        total += int(mask.sum())
        correct += int(np.sum(np.sign(true_diff[mask]) == np.sign(pred_diff[mask])))
    return correct / total if total else np.nan, correct, total


def metrics_for_predictions(true_by_scenario, pred_by_scenario):
    rows = {}
    pooled_correct = 0
    pooled_total = 0
    for scenario in scenarios:
        true = true_by_scenario[scenario]
        pred = pred_by_scenario[scenario]
        pair_acc, correct, total = pairwise_acc_delta(true, pred)
        rows[scenario] = {
            "spearman": spearmanr(true, pred).statistic,
            "pairwise": pair_acc,
            "pair_correct": correct,
            "pair_total": total,
        }
        pooled_correct += correct
        pooled_total += total
    rows["macro_average"] = {
        "spearman": float(np.nanmean([rows[s]["spearman"] for s in scenarios])),
        "pairwise": float(np.nanmean([rows[s]["pairwise"] for s in scenarios])),
        "pair_correct": np.nan,
        "pair_total": np.nan,
    }
    rows["pooled"] = {
        "spearman": np.nan,
        "pairwise": pooled_correct / pooled_total,
        "pair_correct": pooled_correct,
        "pair_total": pooled_total,
    }
    return rows


def gpirt_predictions(
    y_test,
    selected_by_scenario,
    scenarios_position,
    balance_weights,
    a,
    b,
    lambds,
    raw_weights_by_scenario=None,
):
    seen_items = np.hstack([selected_by_scenario[scenario] for scenario in scenarios]).tolist()
    unseen_items = [i for i in range(y_test.shape[1]) if i not in seen_items]
    thetas = [
        estimate_ability_parameters(
            y_test[j][seen_items], a[:, :, seen_items], b[:, :, seen_items]
        )
        for j in range(y_test.shape[0])
    ]

    preds = {}
    for scenario in scenarios:
        scenario_items = scenarios_position[scenario]
        selected = selected_by_scenario[scenario]
        if raw_weights_by_scenario and scenario in raw_weights_by_scenario:
            raw_pred = y_test[:, selected] @ raw_weights_by_scenario[scenario]
        else:
            raw_pred = weighted_subset_scores(y_test, selected, balance_weights)
        ind_seen = [u for u in seen_items if u in scenario_items]
        ind_unseen = [u for u in unseen_items if u in scenario_items]
        pirt_lambda = len(selected) / len(scenario_items)
        pirt_pred = []
        for j in range(y_test.shape[0]):
            data_part = (balance_weights * y_test)[j, ind_seen].mean()
            irt_part = (balance_weights * item_curve(thetas[j], a, b))[0, ind_unseen].mean()
            pirt_pred.append(pirt_lambda * data_part + (1 - pirt_lambda) * irt_part)
        preds[scenario] = lambds[scenario] * raw_pred + (1 - lambds[scenario]) * np.array(pirt_pred)
    return preds


def summarize(values):
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)), float(np.nanstd(values, ddof=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--subset-size", type=int, default=100)
    args = parser.parse_args()

    with (TUTORIALS / "data" / "lb.pickle").open("rb") as handle:
        data = pickle.load(handle)
    with (TUTORIALS / "data" / "anchor.pickle").open("rb") as handle:
        anchor = pickle.load(handle)
    with (TUTORIALS / "data" / "lambds.pickle").open("rb") as handle:
        lambds = pickle.load(handle)

    scenarios_position, subscenarios_position = prepare_data(scenarios, data)
    y = create_responses(scenarios, data)
    y_test = y[:100]
    balance_weights = mmlu_balance_weights(y, scenarios_position, subscenarios_position)
    a, b, _ = load_irt_parameters(str(TUTORIALS / "data" / "irt_model") + "/")

    true_by_scenario = {
        scenario: (balance_weights * y_test)[:, scenarios_position[scenario]].mean(axis=1)
        for scenario in scenarios
    }

    anchor_selected = {
        scenario: np.array(scenarios_position[scenario])[anchor["anchor_points"][scenario]]
        for scenario in scenarios
    }
    anchor_gpirt = gpirt_predictions(
        y_test,
        anchor_selected,
        scenarios_position,
        balance_weights,
        a,
        b,
        lambds,
        raw_weights_by_scenario=anchor["anchor_weights"],
    )
    anchor_metrics = metrics_for_predictions(true_by_scenario, anchor_gpirt)

    random_metrics = {
        name: {"spearman": [], "pairwise": []}
        for name in list(scenarios) + ["macro_average", "pooled"]
    }
    for seed in tqdm(range(args.seeds), desc="random gp-IRT seeds"):
        rng = np.random.default_rng(seed)
        selected = {
            scenario: rng.choice(
                np.array(scenarios_position[scenario]),
                size=args.subset_size,
                replace=False,
            )
            for scenario in scenarios
        }
        random_gpirt = gpirt_predictions(
            y_test, selected, scenarios_position, balance_weights, a, b, lambds
        )
        rows = metrics_for_predictions(true_by_scenario, random_gpirt)
        for name, row in rows.items():
            random_metrics[name]["spearman"].append(row["spearman"])
            random_metrics[name]["pairwise"].append(row["pairwise"])

    print(f"method=gpirt, subset_size={args.subset_size}, random_seeds={args.seeds}, n_test_models={len(y_test)}")
    print("scenario,author_gpirt_spearman,random_gpirt_spearman_mean,random_gpirt_spearman_std,author_gpirt_pairwise_delta2,random_gpirt_pairwise_delta2_mean,random_gpirt_pairwise_delta2_std,n_pairs")
    for name in list(scenarios) + ["macro_average", "pooled"]:
        sp_mean, sp_std = summarize(random_metrics[name]["spearman"])
        pw_mean, pw_std = summarize(random_metrics[name]["pairwise"])
        anchor_row = anchor_metrics[name]
        n_pairs = "" if np.isnan(anchor_row["pair_total"]) else int(anchor_row["pair_total"])
        anchor_spearman = "" if np.isnan(anchor_row["spearman"]) else f"{anchor_row['spearman']:.4f}"
        print(
            f"{name},{anchor_spearman},{sp_mean:.4f},{sp_std:.4f},"
            f"{anchor_row['pairwise']:.4f},{pw_mean:.4f},{pw_std:.4f},{n_pairs}"
        )


if __name__ == "__main__":
    main()
