import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.holdout_response_auc import make_response_holdout


class HoldoutResponseAucTest(unittest.TestCase):
    def test_holdout_preserves_at_least_one_training_response_per_item(self):
        responses = np.array(
            [
                [0, 1, 0, 1, 0, 1],
                [1, 0, 1, 0, 1, 0],
                [0, 0, 1, 1, 0, 0],
            ]
        )

        train_mask, holdout_mask = make_response_holdout(
            responses.shape, holdout_fraction=0.5, seed=7
        )

        self.assertTrue(np.all(train_mask.sum(axis=0) >= 1))
        self.assertTrue(np.all(train_mask.sum(axis=1) >= 1))
        self.assertTrue(np.all(holdout_mask.sum(axis=1) >= 1))
        self.assertFalse(np.any(train_mask & holdout_mask))
        self.assertTrue(np.all(train_mask | holdout_mask))


if __name__ == "__main__":
    unittest.main()
