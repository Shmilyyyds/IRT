from pathlib import Path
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


def mmlu_balance_weights(y, scenarios_position, subscenarios_position):
    weights = np.ones(y.shape[1])
    n_items = len(scenarios_position["mmlu"])
    n_subscenarios = len(scenarios["mmlu"])
    for subscenario in scenarios["mmlu"]:
        item_positions = subscenarios_position["mmlu"][subscenario]
        weights[item_positions] = n_items / (n_subscenarios * len(item_positions))
    return weights


def fmt(value):
    return "nan" if np.isnan(value) else f"{value:.4f}"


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

    print("scenario,n_test,anchor_spearman,pirt_spearman,gpirt_spearman")
    macro = {"anchor": [], "pirt": [], "gpirt": []}
    for scenario in scenarios:
        true = true_scores[scenario]
        anchor_r = spearmanr(true, anchor_preds[scenario]).statistic
        pirt_r = spearmanr(true, pirt_preds[scenario]).statistic
        gpirt_r = spearmanr(true, gpirt_preds[scenario]).statistic
        macro["anchor"].append(anchor_r)
        macro["pirt"].append(pirt_r)
        macro["gpirt"].append(gpirt_r)
        print(
            f"{scenario},{len(true)},{fmt(anchor_r)},{fmt(pirt_r)},{fmt(gpirt_r)}"
        )

    print(
        "macro_average,"
        f"{len(y_test)},"
        f"{fmt(float(np.nanmean(macro['anchor'])))},"
        f"{fmt(float(np.nanmean(macro['pirt'])))},"
        f"{fmt(float(np.nanmean(macro['gpirt'])))}"
    )


if __name__ == "__main__":
    main()
