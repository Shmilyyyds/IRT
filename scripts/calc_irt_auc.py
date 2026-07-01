from pathlib import Path
import argparse
import pickle
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "tinyBenchmarks" / "tutorials"
sys.path.insert(0, str(TUTORIALS))

from irt import estimate_ability_parameters, item_curve, load_irt_parameters  # noqa: E402
from utils import create_responses, prepare_data, scenarios  # noqa: E402


def binarize_like_tutorial(y, y_train, scenarios_position):
    y_bin = np.zeros(y.shape)
    thresholds = {}
    grid = np.linspace(0.01, 0.99, 100)
    for scenario in scenarios:
        ind = scenarios_position[scenario]
        errors = [
            np.mean(np.abs((y_train[:, ind] > c).mean(axis=1) - y_train[:, ind].mean(axis=1)))
            for c in grid
        ]
        c = grid[int(np.argmin(errors))]
        thresholds[scenario] = c
        y_bin[:, ind] = (y[:, ind] > c).astype(int)
    return y_bin, thresholds


def auc_or_nan(y_true, y_score):
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_score))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=int, default=100, help="Number of tutorial test models to evaluate.")
    parser.add_argument(
        "--split",
        choices=["even-odd", "anchor-rest"],
        default="even-odd",
        help="Items used to fit theta vs items used for AUC evaluation.",
    )
    args = parser.parse_args()

    with (TUTORIALS / "data" / "lb.pickle").open("rb") as handle:
        data = pickle.load(handle)
    with (TUTORIALS / "data" / "anchor.pickle").open("rb") as handle:
        anchor = pickle.load(handle)

    scenarios_position, _ = prepare_data(scenarios, data)
    y = create_responses(scenarios, data)
    y_test = y[: args.models]
    y_train = y[100:]
    y_bin, thresholds = binarize_like_tutorial(y, y_train, scenarios_position)
    y_bin_test = y_bin[: args.models]

    a, b, _ = load_irt_parameters(str(TUTORIALS / "data" / "irt_model") + "/")

    if args.split == "even-odd":
        seen_items = list(range(0, y.shape[1], 2))
        eval_items = list(range(1, y.shape[1], 2))
    else:
        seen_items = np.hstack(
            [
                np.array(scenarios_position[scenario])[anchor["anchor_points"][scenario]]
                for scenario in scenarios
            ]
        ).tolist()
        eval_items = [i for i in range(y.shape[1]) if i not in seen_items]

    thetas = [
        estimate_ability_parameters(
            y_bin_test[j][seen_items], a[:, :, seen_items], b[:, :, seen_items]
        )
        for j in tqdm(range(y_bin_test.shape[0]), desc="fit theta")
    ]

    probs = np.vstack([item_curve(theta, a, b).squeeze() for theta in thetas])

    print(f"models={args.models}, split={args.split}, seen_items={len(seen_items)}, eval_items={len(eval_items)}")
    print("thresholds," + ",".join(f"{scenario}:{thresholds[scenario]:.2f}" for scenario in scenarios))
    print("scenario,n_labels,positive_rate,auc")

    pooled_true = []
    pooled_prob = []
    for scenario in scenarios:
        scenario_eval_items = [i for i in eval_items if i in scenarios_position[scenario]]
        y_true = y_bin_test[:, scenario_eval_items].ravel()
        y_score = probs[:, scenario_eval_items].ravel()
        pooled_true.append(y_true)
        pooled_prob.append(y_score)
        print(
            f"{scenario},{len(y_true)},{float(np.mean(y_true)):.4f},{auc_or_nan(y_true, y_score):.4f}"
        )

    pooled_true = np.concatenate(pooled_true)
    pooled_prob = np.concatenate(pooled_prob)
    print(
        f"pooled,{len(pooled_true)},{float(np.mean(pooled_true)):.4f},{auc_or_nan(pooled_true, pooled_prob):.4f}"
    )


if __name__ == "__main__":
    main()
