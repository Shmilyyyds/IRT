import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_residual_prediction_metrics import (
    evaluation_model_indices,
    irt_probabilities,
    prediction_metrics,
)


class ResidualPredictionMetricsTest(unittest.TestCase):
    def test_irt_probabilities_use_pyirt_multidim_2pl_formula(self):
        theta = np.asarray([[1.0, 2.0], [-1.0, 0.0]])
        disc = np.asarray([[2.0, 0.5]])
        diff = np.asarray([[0.5, -2.0]])

        probabilities = irt_probabilities(theta, disc, diff)
        logits = np.asarray([[2.0 * 0.5 + 0.5 * 4.0], [2.0 * -1.5 + 0.5 * 2.0]])
        expected = 1.0 / (1.0 + np.exp(-logits))

        np.testing.assert_allclose(probabilities, expected)

    def test_evaluation_indices_exclude_episode_models(self):
        result = evaluation_model_indices(7, np.asarray([1, 3, 6]))

        np.testing.assert_array_equal(result, np.asarray([0, 2, 4, 5]))

    def test_better_probabilities_improve_all_core_metrics(self):
        responses = np.asarray([[0, 1, 1, 0], [1, 0, 1, 0]])
        good = np.asarray([[0.1, 0.9, 0.8, 0.2], [0.8, 0.1, 0.9, 0.2]])
        bad = 1.0 - good

        good_metrics = prediction_metrics(responses, good)
        bad_metrics = prediction_metrics(responses, bad)

        self.assertLess(good_metrics["bce"], bad_metrics["bce"])
        self.assertLess(good_metrics["brier"], bad_metrics["brier"])
        self.assertGreater(good_metrics["accuracy"], bad_metrics["accuracy"])
        self.assertGreater(good_metrics["pooled_auc"], bad_metrics["pooled_auc"])
        self.assertGreater(good_metrics["macro_model_auc"], bad_metrics["macro_model_auc"])
        self.assertGreater(good_metrics["macro_item_auc"], bad_metrics["macro_item_auc"])


if __name__ == "__main__":
    unittest.main()
