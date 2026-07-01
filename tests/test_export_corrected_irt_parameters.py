import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_corrected_irt_parameters import build_export_payload


class ExportCorrectedIrtParametersTest(unittest.TestCase):
    def test_build_export_payload_adds_predicted_residuals_to_baseline(self):
        episode = {
            "disc": np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "diff": np.asarray([[0.5, 0.2], [0.1, -0.2]], dtype=np.float32),
            "oracle_local_model_indices": np.asarray([1, 4], dtype=np.int32),
            "global_model_indices": np.asarray([2, 8], dtype=np.int32),
            "model_names": np.asarray(["a", "b"]),
        }
        predicted_delta = np.asarray(
            [[0.1, -0.2, 0.3, -0.4], [-0.5, 0.6, -0.7, 0.8]], dtype=np.float32
        )
        oracle_disc = np.asarray([[1.2, 1.9], [2.4, 4.8]], dtype=np.float32)
        oracle_diff = np.asarray([[0.9, -0.1], [-0.5, 0.7]], dtype=np.float32)
        item_keys = np.asarray(["item-a", "item-b"])

        payload = build_export_payload(
            episode, predicted_delta, oracle_disc, oracle_diff, item_keys
        )

        np.testing.assert_allclose(
            payload["corrected_disc"], episode["disc"] + predicted_delta[:, :2]
        )
        np.testing.assert_allclose(
            payload["corrected_diff"], episode["diff"] + predicted_delta[:, 2:]
        )
        np.testing.assert_array_equal(payload["item_keys"], item_keys)
        np.testing.assert_array_equal(payload["oracle_disc"], oracle_disc)
        np.testing.assert_array_equal(payload["oracle_diff"], oracle_diff)


if __name__ == "__main__":
    unittest.main()
