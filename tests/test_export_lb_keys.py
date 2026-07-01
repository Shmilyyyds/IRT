import csv
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_lb_keys import export_lb_keys


def write_prompt(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["item", "prompt"])
        writer.writeheader()
        writer.writerows(rows)


class ExportLbKeysTest(unittest.TestCase):
    def test_writes_model_rows_question_columns_and_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lb_path = tmp_path / "lb.pickle"
            prompt_dir = tmp_path / "prompts"
            out_dir = tmp_path / "out"
            prompt_dir.mkdir()

            data = {
                "harness_arc_challenge_25": {
                    "correctness": np.array([[1, 0], [0, 1]], dtype=int)
                },
                "harness_hendrycksTest_abstract_algebra_5": {
                    "correctness": np.array([[1, 1]], dtype=int)
                },
            }
            with lb_path.open("wb") as f:
                pickle.dump({"data": data, "models": ["details_org__model-a", "model-b"]}, f)

            write_prompt(
                prompt_dir / "arc_prompts.csv",
                [
                    {"item": 1, "prompt": "ARC question 1\nChoice A\nChoice B"},
                    {"item": 2, "prompt": "ARC question 2"},
                ],
            )
            write_prompt(
                prompt_dir / "mmlu_abstract_algebra_prompts.csv",
                [{"item": 1, "prompt": "MMLU abstract algebra question 1"}],
            )

            export_lb_keys(lb_path, prompt_dir, out_dir)

            with (out_dir / "lb_response_matrix.csv").open(
                newline="", encoding="utf-8"
            ) as f:
                rows = list(csv.reader(f))
            self.assertEqual(
                rows[0], ["row_index", "model_name", "q00000", "q00001", "q00002"]
            )
            self.assertEqual(rows[1], ["0", "details_org__model-a", "1", "0", "1"])
            self.assertEqual(rows[2], ["1", "model-b", "0", "1", "1"])

            with (out_dir / "question_keys.csv").open(newline="", encoding="utf-8") as f:
                question_rows = list(csv.DictReader(f))
            self.assertEqual(question_rows[0]["col_index"], "0")
            self.assertEqual(question_rows[0]["question_id"], "q00000")
            self.assertEqual(question_rows[0]["benchmark"], "arc")
            self.assertEqual(
                question_rows[0]["raw_question"], r"ARC question 1\nChoice A\nChoice B"
            )
            self.assertEqual(question_rows[2]["benchmark"], "mmlu")
            self.assertEqual(question_rows[2]["mmlu_subject"], "abstract_algebra")

            with (out_dir / "question_keys.csv").open(encoding="utf-8", newline="") as f:
                self.assertEqual(sum(1 for _ in f), 4)

            with (out_dir / "model_keys.csv").open(newline="", encoding="utf-8") as f:
                model_rows = list(csv.DictReader(f))
            self.assertEqual(model_rows[0]["row_index"], "0")
            self.assertEqual(model_rows[0]["model_name"], "details_org__model-a")
            self.assertEqual(model_rows[0]["helm_model_name"], "org/model-a")
            self.assertEqual(model_rows[0]["ctt_score"], "0.666667")


if __name__ == "__main__":
    unittest.main()
