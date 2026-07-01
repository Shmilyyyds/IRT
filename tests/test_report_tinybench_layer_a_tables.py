import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.report_tinybench_layer_a_tables import build_metric_table, markdown_table


class ReportTinyBenchLayerATablesTest(unittest.TestCase):
    def test_build_metric_table_averages_only_requested_primary_slice(self):
        rows = []
        for episode, value in [(0, 0.1), (1, 0.3)]:
            rows.append(
                {
                    "episode": episode,
                    "evaluation_set": "external",
                    "selection_mode": "global",
                    "budget": 15,
                    "layer": "A",
                    "method": "corrected",
                    "estimator": "cluster_weighted_raw",
                    "mae": value,
                }
            )
        rows.append(
            {
                "episode": 0,
                "evaluation_set": "external",
                "selection_mode": "global",
                "budget": 15,
                "layer": "A",
                "method": "corrected",
                "estimator": "unweighted_raw",
                "mae": 9.0,
            }
        )
        table = build_metric_table(pd.DataFrame(rows), "global", "mae")
        self.assertAlmostEqual(table.loc[15, "Corrected"], 0.2)

    def test_markdown_table_does_not_require_optional_tabulate_package(self):
        table = pd.DataFrame({"Corrected": [0.12345]}, index=pd.Index([15], name="budget"))
        rendered = markdown_table(table, digits=4)
        self.assertIn("| 题量 | Corrected |", rendered)
        self.assertIn("| 15 | 0.1235 |", rendered)


if __name__ == "__main__":
    unittest.main()
