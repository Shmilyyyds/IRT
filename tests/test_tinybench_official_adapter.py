import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.tinybench_official_adapter import (
    equal_benchmark_allocations,
    fit_scaler,
    gpirt_scores,
    item_representation,
    official_probabilities,
    pirt_scores,
    select_official_anchors,
    to_official_irt_parameters,
    transform_representation,
)


class TinyBenchOfficialAdapterTest(unittest.TestCase):
    def test_parameter_conversion_preserves_probabilities(self):
        rng = np.random.default_rng(7)
        theta = rng.normal(size=(4, 2))
        disc = rng.normal(size=(9, 2))
        diff = rng.normal(size=(9, 2))
        logits = (
            disc[None, :, :] * (theta[:, None, :] - diff[None, :, :])
        ).sum(axis=-1)
        expected = 1.0 / (1.0 + np.exp(-logits))

        actual = official_probabilities(theta, disc, diff)

        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        a, b = to_official_irt_parameters(disc, diff)
        self.assertEqual(a.shape, (1, 2, 9))
        self.assertEqual(b.shape, (1, 1, 9))

    def test_representation_and_scaler(self):
        disc = np.array([[2.0, 3.0], [1.0, -1.0]])
        diff = np.array([[4.0, 5.0], [2.0, 3.0]])
        representation = item_representation(disc, diff)
        np.testing.assert_allclose(
            representation, np.array([[2.0, 3.0, 23.0], [1.0, -1.0, -1.0]])
        )
        scaler = fit_scaler(representation)
        transformed = transform_representation(representation, scaler)
        np.testing.assert_allclose(transformed.mean(axis=0), 0.0, atol=1e-12)

    def test_equal_allocations_rotate_remainder(self):
        names = ["a", "b", "c", "d", "e", "f"]
        first = equal_benchmark_allocations(names, 15, rotation=0)
        second = equal_benchmark_allocations(names, 15, rotation=1)
        self.assertEqual(sum(first.values()), 15)
        self.assertLessEqual(max(first.values()) - min(first.values()), 1)
        self.assertNotEqual(first, second)

    def test_official_anchor_selection_returns_unique_items_and_weights(self):
        representation = np.array(
            [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.1, 1.1], [5.0, 5.0]]
        )
        selected, weights, diagnostics = select_official_anchors(
            representation,
            np.arange(5),
            np.ones(5),
            n_anchors=3,
            seed=3,
        )
        self.assertEqual(len(selected), 3)
        self.assertEqual(len(np.unique(selected)), 3)
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertEqual(len(diagnostics["original_nearest"]), 3)

    def test_pirt_and_gpirt(self):
        responses = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=float)
        probabilities = np.full((2, 4), 0.25)
        selected = np.array([0, 1])
        balance = np.ones(4)
        actual = pirt_scores(responses, probabilities, selected, np.arange(4), balance)
        np.testing.assert_allclose(actual, np.array([0.375, 0.375]))
        np.testing.assert_allclose(
            gpirt_scores(np.array([0.5, 0.25]), actual, 0.4),
            np.array([0.425, 0.325]),
        )


if __name__ == "__main__":
    unittest.main()
