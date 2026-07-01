from pathlib import Path
import pickle
import sys

import numpy as np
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


def pairwise_acc_delta(true_scores, predicted_scores, delta=DELTA):
    true_scores = np.asarray(true_scores)
    predicted_scores = np.asarray(predicted_scores)
    n = len(true_scores)
    total = 0
    correct = 0
    ties = 0

    for i in range(n):
        true_diff = true_scores[i + 1 :] - true_scores[i]
        pred_diff = predicted_scores[i + 1 :] - predicted_scores[i]
        mask = (np.abs(true_diff) > 0) & (np.abs(true_diff) < delta)
        if not np.any(mask):
            continue
        selected_true = true_diff[mask]
        selected_pred = pred_diff[mask]
        total += selected_true.size
        correct += int(np.sum(np.sign(selected_true) == np.sign(selected_pred)))
        ties += int(np.sum(selected_pred == 0))

    return correct / total if total else np.nan, correct, total, ties


def main():
    with (TUTORIALS / "data" / "lb.pickle").open("rb") as handle:
        data = pickle.load(handle)
    with (TUTORIALS / "data" / "anchor.pickle").open("rb") as handle:
        anchor = pickle.load(handle)
    with (TUTORIALS / "data" / "lambds.pickle").open("rb") as handle:
        lambds = pickle.load(handle)

    scenarios_position, subscenarios_position = prepare_data(scenarios, data)
    y = create_responses(scenarios, data)
    y_test = y[:100]
    y_train = y[100:]
    balance_weights = mmlu_balance_weights(y, scenarios_position, subscenarios_position)

    anchor_points = anchor["anchor_points"]
    anchor_weights = anchor["anchor_weights"]

    anchor_preds = {}
    true_scores = {}
    for scenario in scenarios:
        scenario_items = scenarios_position[scenario]
        y_anchor = y_test[:, scenario_items][:, anchor_points[scenario]]
        anchor_preds[scenario] = (y_anchor * anchor_weights[scenario]).sum(axis=1)
        true_scores[scenario] = (balance_weights * y_test)[:, scenario_items].mean(axis=1)

    a, b, _ = load_irt_parameters(str(TUTORIALS / "data" / "irt_model") + "/")
    seen_items = np.hstack(
        [
            np.array(scenarios_position[scenario])[anchor_points[scenario]]
            for scenario in scenarios
        ]
    ).tolist()
    unseen_items = [i for i in range(y_train.shape[1]) if i not in seen_items]

    thetas = [
        estimate_ability_parameters(
            y_test[j][seen_items], a[:, :, seen_items], b[:, :, seen_items]
        )
        for j in tqdm(range(y_test.shape[0]), desc="fit theta")
    ]

    pirt_preds = {}
    gpirt_preds = {}
    for scenario in scenarios:
        scenario_items = scenarios_position[scenario]
        ind_seen = [u for u in seen_items if u in scenario_items]
        ind_unseen = [u for u in unseen_items if u in scenario_items]
        pirt_lambda = len(anchor_points[scenario]) / len(scenario_items)
        pirt_pred = []
        for j in range(y_test.shape[0]):
            data_part = (balance_weights * y_test)[j, ind_seen].mean()
            irt_part = (balance_weights * item_curve(thetas[j], a, b))[0, ind_unseen].mean()
            pirt_pred.append(pirt_lambda * data_part + (1 - pirt_lambda) * irt_part)
        pirt_preds[scenario] = np.array(pirt_pred)
        gpirt_preds[scenario] = (
            lambds[scenario] * anchor_preds[scenario]
            + (1 - lambds[scenario]) * pirt_preds[scenario]
        )

    print("scenario,n_pairs,anchor_acc,pirt_acc,gpirt_acc,anchor_ties,pirt_ties,gpirt_ties")
    macro = {"anchor": [], "pirt": [], "gpirt": []}
    pooled = {
        "anchor_correct": 0,
        "pirt_correct": 0,
        "gpirt_correct": 0,
        "pairs": 0,
    }

    for scenario in scenarios:
        true = true_scores[scenario]
        anchor_acc, anchor_correct, total, anchor_ties = pairwise_acc_delta(
            true, anchor_preds[scenario]
        )
        pirt_acc, pirt_correct, _, pirt_ties = pairwise_acc_delta(
            true, pirt_preds[scenario]
        )
        gpirt_acc, gpirt_correct, _, gpirt_ties = pairwise_acc_delta(
            true, gpirt_preds[scenario]
        )
        macro["anchor"].append(anchor_acc)
        macro["pirt"].append(pirt_acc)
        macro["gpirt"].append(gpirt_acc)
        pooled["anchor_correct"] += anchor_correct
        pooled["pirt_correct"] += pirt_correct
        pooled["gpirt_correct"] += gpirt_correct
        pooled["pairs"] += total

        print(
            f"{scenario},{total},{anchor_acc:.4f},{pirt_acc:.4f},"
            f"{gpirt_acc:.4f},{anchor_ties},{pirt_ties},{gpirt_ties}"
        )

    print(
        "macro_average,,"
        f"{np.nanmean(macro['anchor']):.4f},"
        f"{np.nanmean(macro['pirt']):.4f},"
        f"{np.nanmean(macro['gpirt']):.4f},,,"
    )
    print(
        "pooled,"
        f"{pooled['pairs']},"
        f"{pooled['anchor_correct'] / pooled['pairs']:.4f},"
        f"{pooled['pirt_correct'] / pooled['pairs']:.4f},"
        f"{pooled['gpirt_correct'] / pooled['pairs']:.4f},,,"
    )


if __name__ == "__main__":
    main()
