import json
import tempfile
import unittest
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from eval_italian_benchmarks import (
    BENCHMARK_FAMILIES,
    FAQ_PROMPT_TASKS,
    TASK_ORDER,
    add_prediction_fields,
    choice_scores,
    faq_prompt_macro_average,
    jsonable,
    metric_value,
    resolve_dataset_revisions,
    target_index,
    write_jsonl,
)


class TestJsonable(unittest.TestCase):
    def test_nested_values_and_scalar_objects(self):
        class Scalar:
            def item(self):
                return 3.5

        self.assertEqual(jsonable({"x": (1, Scalar())}), {"x": [1, 3.5]})

    def test_path_becomes_posix_string_on_every_platform(self):
        self.assertEqual(jsonable(Path("a/b")), "a/b")


class TestChoiceParsing(unittest.TestCase):
    def test_target_index_accepts_integer_numeric_string_and_letter(self):
        self.assertEqual(target_index(2), 2)
        self.assertEqual(target_index("3"), 3)
        self.assertEqual(target_index("B"), 1)
        self.assertEqual(target_index("d"), 3)
        self.assertEqual(target_index("answer B", ["answer A", "answer B", "answer C", "answer D"]), 1)
        self.assertIsNone(target_index("answer"))

    def test_extracts_loglikelihood_from_harness_tuples(self):
        self.assertEqual(choice_scores([(-2.0, False), (-1.0, True)]), [-2.0, -1.0])
        self.assertIsNone(choice_scores([(-1.0, True)]))
        self.assertIsNone(choice_scores([("not-a-score", False), (0.0, True)]))

    def test_multiblimp_adds_minimal_pair_text(self):
        sample = {
            "doc_id": 4,
            "target": 0,
            "filtered_resps": [(-0.2, True), (-1.5, False)],
            "doc": {"sen": "La ragazza canta.", "wrong_sen": "La ragazza cantano."},
            "acc": 1.0,
            "acc_norm": 1.0,
        }
        row = add_prediction_fields("multiblimp_ita", sample)
        self.assertEqual(row["language"], "it")
        self.assertEqual(row["predicted_choice_raw_loglikelihood_index"], 0)
        self.assertEqual(row["gold_choice_text"], "La ragazza canta.")
        self.assertEqual(row["acc_norm"], 1.0)

    def test_italian_hellaswag_sample_adds_id_and_choices(self):
        sample = {
            "doc_id": 7,
            "target": 2,
            "filtered_resps": [(-2.0, False), (-3.0, False), (-0.5, True), (-4.0, False)],
            "doc": {"id": "wikihow_7", "choices": ["a", "b", "c", "d"], "gold": 2},
            "acc": 1.0,
            "acc_norm": 1.0,
        }
        row = add_prediction_fields("itabench_hellaswag_it-it", sample)
        self.assertEqual(row["example_id"], "wikihow_7")
        self.assertEqual(row["language"], "it")
        self.assertEqual(row["predicted_choice_text_raw_loglikelihood"], "c")

    def test_official_faq_task_maps_target_answer_text_to_choice_index(self):
        sample = {
            "doc_id": 12,
            "target": "second answer",
            "filtered_resps": [(-2.0, False), (-0.5, True), (-1.0, False), (-3.0, False)],
            "doc": {"id": "q12", "A": "first answer", "B": "second answer", "C": "third", "D": "fourth"},
            "acc": 1.0,
        }
        for prompt in (1, 2, 5, 6):
            with self.subTest(prompt=prompt):
                row = add_prediction_fields(f"evalita-mp_faq_prompt-{prompt}", sample)
                self.assertEqual(row["prompt_variant"], prompt)
                self.assertEqual(row["predicted_choice_raw_loglikelihood_index"], 1)
                self.assertEqual(row["gold_choice_index"], 1)
                self.assertEqual(row["predicted_choice_text_raw_loglikelihood"], "second answer")
                self.assertEqual(row["gold_choice_text"], "second answer")
                self.assertEqual(row["acc"], 1.0)


class TestBenchmarkPlan(unittest.TestCase):
    def test_exactly_four_italian_benchmark_families_are_selected(self):
        self.assertEqual(list(BENCHMARK_FAMILIES), ["multiblimp", "hellaswag", "piqa", "evalita_faq"])
        self.assertEqual(len(TASK_ORDER), 7)
        self.assertEqual(TASK_ORDER[:3], [
            "multiblimp_ita",
            "itabench_hellaswag_it-it",
            "itabench_piqa_it-it",
        ])
        self.assertTrue(all(BENCHMARK_FAMILIES[family]["languages"][task] == "it"
                            for family in BENCHMARK_FAMILIES
                            for task in BENCHMARK_FAMILIES[family]["tasks"]))
        self.assertNotIn("multiblimp_eng", TASK_ORDER)
        self.assertNotIn("itabench_hellaswag_en-en", TASK_ORDER)
        self.assertNotIn("itabench_piqa_en-en", TASK_ORDER)
        self.assertEqual(FAQ_PROMPT_TASKS, [
            "evalita-mp_faq_prompt-1",
            "evalita-mp_faq_prompt-2",
            "evalita-mp_faq_prompt-5",
            "evalita-mp_faq_prompt-6",
        ])

    def test_expected_sample_counts_and_chance_levels_are_recorded(self):
        self.assertEqual(BENCHMARK_FAMILIES["multiblimp"]["expected_n"]["multiblimp_ita"], 2999)
        self.assertEqual(BENCHMARK_FAMILIES["hellaswag"]["chance"], 0.25)
        self.assertEqual(BENCHMARK_FAMILIES["piqa"]["chance"], 0.50)
        self.assertEqual(BENCHMARK_FAMILIES["evalita_faq"]["expected_n"][FAQ_PROMPT_TASKS[0]], 401)

    def test_faq_macro_average_is_unweighted_and_not_pooled(self):
        summaries = {
            task: {"metrics": {"acc,none": 0.5 + i * 0.1, "acc_norm,none": 0.4 + i * 0.1}}
            for i, task in enumerate(FAQ_PROMPT_TASKS)
        }
        result = faq_prompt_macro_average(summaries)
        self.assertEqual(result["prompt_count"], 4)
        self.assertEqual(result["unique_questions_per_prompt"], 401)
        self.assertEqual(result["prompt_evaluations"], 1604)
        self.assertAlmostEqual(result["macro_average_acc"], 0.65)
        self.assertNotIn("macro_average_acc_norm", result)
        self.assertIn("not independent samples", result["uncertainty_note"])

    def test_revision_resolution_only_touches_selected_italian_families(self):
        from unittest.mock import patch

        with patch("eval_italian_benchmarks.resolve_dataset_revision", side_effect=lambda repo, prefix: repo) as resolve:
            revisions = resolve_dataset_revisions(["multiblimp_ita", "evalita-mp_faq_prompt-1"])
        self.assertEqual(set(revisions), {"multiblimp", "evalita_faq"})
        self.assertEqual(resolve.call_count, 2)

    def test_metric_value_accepts_filter_suffix(self):
        self.assertEqual(metric_value({"acc,none": 0.42}, "acc"), 0.42)
        self.assertEqual(metric_value({"acc_norm,none": 0.33}, "acc_norm"), 0.33)


class TestJsonl(unittest.TestCase):
    def test_writes_one_unicode_json_object_per_line(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "samples.jsonl"
            write_jsonl(path, [{"text": "è italiano"}, {"text": "second row"}])
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["text"], "è italiano")


if __name__ == "__main__":
    unittest.main()
