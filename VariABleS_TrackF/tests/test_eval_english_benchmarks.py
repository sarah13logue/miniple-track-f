import unittest
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from eval_english_benchmarks import DEFAULT_TASKS, TASK_FAMILIES, per_question_row


class TestEnglishBenchmarkPlan(unittest.TestCase):
    def test_wraps_the_four_course_english_tasks(self):
        self.assertEqual(DEFAULT_TASKS, ["hellaswag", "piqa", "arc_easy", "arc_challenge"])
        self.assertEqual(TASK_FAMILIES["hellaswag"], "hellaswag")
        self.assertEqual(TASK_FAMILIES["piqa"], "piqa")

    def test_per_question_row_preserves_course_metrics_without_recomputing(self):
        sample = {
            "doc_id": 3,
            "doc": {"id": "row-3", "question": "Question"},
            "target": 1,
            "filtered_resps": [(-2.1, False), (-0.2, True)],
            "metrics": ["acc", "acc_norm"],
            "acc": 1.0,
            "acc_norm": 0.0,
        }
        row = per_question_row("hellaswag", sample)
        self.assertEqual(row["example_id"], "row-3")
        self.assertEqual(row["language"], "en")
        self.assertEqual(row["acc"], 1.0)
        self.assertEqual(row["acc_norm"], 0.0)
        self.assertEqual(row["filtered_resps"], [[-2.1, False], [-0.2, True]])

    def test_arc_tasks_are_included_for_course_baseline_compatibility(self):
        self.assertIn("arc_easy", DEFAULT_TASKS)
        self.assertIn("arc_challenge", DEFAULT_TASKS)
        self.assertEqual(TASK_FAMILIES["arc_easy"], "arc")
        self.assertEqual(TASK_FAMILIES["arc_challenge"], "arc")


if __name__ == "__main__":
    unittest.main()
