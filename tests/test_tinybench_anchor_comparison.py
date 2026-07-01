import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_tinybench_anchor_comparison import (
    expected_metric_unit_ids,
    load_joint_fit_representation,
    official_lambda,
    parse_int_spec,
    parameter_sets_from_episode,
    write_json,
)
from scripts.summarize_tinybench_anchor_comparison import holm_adjust
from scripts.validate_tinybench_anchor_comparison import audit_selection_frame


class TinyBenchAnchorComparisonTest(unittest.TestCase):
    def test_parse_int_spec_supports_ranges_and_lists(self):
        self.assertEqual(parse_int_spec("0:3"), [0, 1, 2, 3])
        self.assertEqual(parse_int_spec("15,30,75"), [15, 30, 75])

    def test_official_lambda_matches_tutorial_formula(self):
        self.assertAlmostEqual(official_lambda(bias=0.1, variance=0.04, budget=4), 0.8)

    def test_parameter_sets_load_baseline_corrected_and_oracle(self):
        payload = {
            "baseline_disc": np.ones((3, 2)),
            "baseline_diff": np.ones((3, 2)) * 2,
            "corrected_disc": np.ones((3, 2)) * 3,
            "corrected_diff": np.ones((3, 2)) * 4,
            "oracle_disc": np.ones((3, 2)) * 5,
            "oracle_diff": np.ones((3, 2)) * 6,
        }
        result = parameter_sets_from_episode(payload)
        self.assertEqual(set(result), {"baseline", "corrected", "oracle"})
        np.testing.assert_array_equal(result["corrected"][0], payload["corrected_disc"])

    def test_write_json_serializes_numpy_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            write_json(path, {"count": np.int64(3), "score": np.float64(0.5)})
            self.assertEqual(json.loads(path.read_text())["count"], 3)

    def test_selection_audit_detects_duplicates_and_bad_weights(self):
        frame = pd.DataFrame(
            [
                {
                    "unit_id": "a",
                    "selected_items": "1 1 2",
                    "weights": "0.2 0.2 0.2",
                    "budget": 3,
                }
            ]
        )
        result = audit_selection_frame(frame)
        self.assertEqual(result["duplicate_anchor_units"], 1)
        self.assertEqual(result["bad_weight_sum_units"], 1)

    def test_holm_adjust(self):
        adjusted = holm_adjust(np.array([0.01, 0.04, 0.03]))
        self.assertTrue(np.all((adjusted >= 0) & (adjusted <= 1)))
        self.assertAlmostEqual(adjusted[0], 0.03)

    def test_expected_units_allow_resume_to_skip_complete_evaluation_set(self):
        units = expected_metric_unit_ids(
            episode=2,
            mode="stratified",
            budget=30,
            seed=4,
            evaluation_set="internal",
            layers={"A", "B", "C"},
            theta_settings={"online", "known_oracle", "preestimated"},
        )
        self.assertEqual(len(units), 40)
        self.assertFalse(any("|preestimated" in unit for unit in units))
        self.assertTrue(all(unit.startswith("2|stratified|30|4|internal|") for unit in units))

    def test_expected_units_add_joint_fit_only_to_layer_a(self):
        units = expected_metric_unit_ids(
            episode=0,
            mode="global",
            budget=15,
            seed=0,
            evaluation_set="external",
            layers={"A", "B", "C"},
            theta_settings={"online"},
            layer_a_sources={"baseline", "corrected", "oracle", "random", "joint_fit_official"},
        )
        joint_units = [unit for unit in units if "|joint_fit_official|" in unit]
        self.assertEqual(len(joint_units), 2)
        self.assertTrue(all("|A|joint_fit_official|" in unit for unit in joint_units))

    def test_load_joint_fit_representation_checks_item_order(self):
        payload = {
            "item_keys": np.asarray(["a", "b"]),
            "joint_disc": np.asarray([[1.0, 2.0], [3.0, 4.0]]),
            "joint_diff": np.asarray([[5.0, 6.0], [7.0, 8.0]]),
        }
        representation = load_joint_fit_representation(payload, np.asarray(["a", "b"]))
        np.testing.assert_array_equal(
            representation,
            np.asarray([[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]]),
        )
        with self.assertRaisesRegex(ValueError, "item key order"):
            load_joint_fit_representation(payload, np.asarray(["b", "a"]))


if __name__ == "__main__":
    unittest.main()
