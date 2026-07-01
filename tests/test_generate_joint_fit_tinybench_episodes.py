import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_joint_fit_tinybench_episodes import (
    build_export_payload,
    load_native_parameters,
)


class GenerateJointFitTinyBenchEpisodesTest(unittest.TestCase):
    def test_load_native_parameters_restores_q_item_order(self):
        parameters = {
            "disc": [[30.0, 31.0], [10.0, 11.0], [20.0, 21.0]],
            "diff": [[3.0, 3.1], [1.0, 1.1], [2.0, 2.1]],
            "ability": [[0.1, 0.2], [0.3, 0.4]],
            "item_ids": {"0": "q2", "1": "q0", "2": "q1"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best_parameters.json"
            path.write_text(json.dumps(parameters), encoding="utf-8")
            disc, diff, ability = load_native_parameters(path, expected_items=3)
        np.testing.assert_array_equal(disc[:, 0], [10.0, 20.0, 30.0])
        np.testing.assert_array_equal(diff[:, 0], [1.0, 2.0, 3.0])
        self.assertEqual(ability.shape, (2, 2))

    def test_build_export_payload_preserves_episode_identity(self):
        episode = {
            "item_keys": np.asarray(["a", "b"]),
            "oracle_local_model_indices": np.asarray([3, 4]),
            "global_model_indices": np.asarray([8, 9]),
            "model_names": np.asarray(["m1", "m2"]),
        }
        payload = build_export_payload(
            episode,
            disc=np.ones((2, 2)),
            diff=np.ones((2, 2)) * 2,
            ability=np.ones((2, 2)) * 3,
        )
        np.testing.assert_array_equal(payload["item_keys"], episode["item_keys"])
        np.testing.assert_array_equal(
            payload["global_model_indices"], episode["global_model_indices"]
        )
        self.assertEqual(payload["joint_disc"].shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
