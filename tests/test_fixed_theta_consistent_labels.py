import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_train_fixed_theta_oracle import fit_train_fixed_theta_oracle
from scripts.relabel_fixed_theta_episodes import relabel_episode


class FixedThetaConsistentLabelsTest(unittest.TestCase):
    def test_train_fixed_theta_oracle_returns_item_parameter_matrices(self):
        theta = np.asarray([[-1.0, 0.5], [0.0, -0.5], [1.0, 1.0]], dtype=np.float32)
        responses = np.asarray([[0, 1], [0, 0], [1, 1]], dtype=np.float32)
        prior = {
            "disc_mean": torch.tensor([1.0, 0.5]),
            "disc_std": torch.tensor([1.0, 1.0]),
            "diff_mean": torch.tensor([0.0, 0.0]),
            "diff_std": torch.tensor([1.0, 1.0]),
        }

        result = fit_train_fixed_theta_oracle(
            theta,
            responses,
            prior,
            steps=2,
            lr=0.03,
            prior_strength=0.1,
            grad_clip=10.0,
            log_every=0,
            device=torch.device("cpu"),
        )

        self.assertEqual(result["disc"].shape, (2, 2))
        self.assertEqual(result["diff"].shape, (2, 2))
        self.assertEqual(result["fitted_probabilities"].shape, (3, 2))
        self.assertTrue(np.isfinite(result["bce"]))

    def test_relabel_preserves_episode_and_replaces_only_deltas(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "source.npz"
            destination = tmp_path / "destination.npz"
            disc = np.asarray([[0.5, 0.2], [1.0, 0.4]], dtype=np.float32)
            diff = np.asarray([[0.1, -0.2], [0.3, 0.5]], dtype=np.float32)
            responses = np.asarray([[0, 1], [1, 1]], dtype=np.int8)
            np.savez_compressed(
                source,
                disc=disc,
                diff=diff,
                disc_delta=np.zeros_like(disc),
                diff_delta=np.zeros_like(diff),
                responses=responses,
                theta=np.ones((2, 2), dtype=np.float32),
            )
            oracle_disc = disc + 2.0
            oracle_diff = diff - 3.0

            summary = relabel_episode(source, destination, oracle_disc, oracle_diff)

            with np.load(destination) as relabeled:
                np.testing.assert_array_equal(relabeled["disc"], disc)
                np.testing.assert_array_equal(relabeled["diff"], diff)
                np.testing.assert_array_equal(relabeled["responses"], responses)
                np.testing.assert_allclose(relabeled["disc_delta"], 2.0)
                np.testing.assert_allclose(relabeled["diff_delta"], -3.0)
            self.assertAlmostEqual(summary["mean_abs_disc_delta"], 2.0)
            self.assertAlmostEqual(summary["mean_abs_diff_delta"], 3.0)


if __name__ == "__main__":
    unittest.main()
