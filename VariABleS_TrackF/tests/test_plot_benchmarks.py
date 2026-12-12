"CPU tests for plot_benchmarks.py (task 51): small made-up benchmark JSON files"
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import plot_benchmarks  # noqa: E402


def english_file(path: Path, hellaswag_norm: float) -> Path:
    """The fields eval_english_benchmarks.py writes, for two tasks."""
    tasks = {
        "hellaswag": {"metrics": {"sample_len": 100, "acc,none": 0.30, "acc_stderr,none": 0.04,
                                  "acc_norm,none": hellaswag_norm, "acc_norm_stderr,none": 0.05}},
        "piqa": {"metrics": {"sample_len": 50, "acc,none": 0.60, "acc_stderr,none": 0.07,
                             "acc_norm,none": 0.58, "acc_norm_stderr,none": 0.07}},
    }
    path.write_text(json.dumps({"tasks": tasks}))
    return path


def italian_file(path: Path, multiblimp: float) -> Path:
    """The fields eval_italian_benchmarks.py writes, for two tasks (primary metric and chance in the file)."""
    tasks = {
        "multiblimp_ita": {"chance": 0.5, "primary_metric": "acc_norm",
                           "metrics": {"sample_len": 200, "acc,none": 0.5, "acc_stderr,none": 0.03,
                                       "acc_norm,none": multiblimp, "acc_norm_stderr,none": 0.02}},
        "evalita-mp_faq_prompt-1": {"chance": 0.25, "primary_metric": "acc",
                                    "metrics": {"sample_len": 40, "acc,none": 0.25, "acc_stderr,none": 0.06}},
    }
    path.write_text(json.dumps({"tasks": tasks}))
    return path


class PlotBenchmarksTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.en = [f"M0={english_file(d / 'en_m0.json', 0.40)}"] + [
            f"M1={english_file(d / f'en_m1_{i}.json', v)}" for i, v in enumerate((0.30, 0.32, 0.34))]
        self.it = [f"M0={italian_file(d / 'it_m0.json', 0.55)}"] + [
            f"M1={italian_file(d / f'it_m1_{i}.json', v)}" for i, v in enumerate((0.89, 0.90, 0.91))]
        self.out = d / "figs"

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, extra=()):
        args = [a for spec in self.en for a in ("--english", spec)] + [a for spec in self.it for a in ("--italian", spec)]
        return plot_benchmarks.main(args + ["--out-dir", str(self.out), *extra])

    def test_writes_the_figure_with_its_data_and_hashes(self):
        names = {p.name for p in self.run_main()}
        self.assertEqual(names, {"F4_benchmarks.png", "F4_benchmarks.svg", "benchmark_points.csv",
                                 "benchmark_means.csv", "figures_benchmarks.json"})
        manifest = json.loads((self.out / "figures_benchmarks.json").read_text())
        self.assertEqual(len(manifest["inputs"]), 8)  # 4 English + 4 Italian files, each with its SHA256
        self.assertTrue(all(len(i["sha256"]) == 64 for i in manifest["inputs"]))
        with (self.out / "benchmark_points.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 16)  # 8 files x 2 tasks

    def test_arm_mean_and_standard_error(self):
        means = plot_benchmarks.arm_means(plot_benchmarks.parse_specs(self.en, "english"))
        m1 = means["M1"]["hellaswag"]
        self.assertAlmostEqual(m1["value"], 0.32)  # mean of 0.30, 0.32, 0.34
        self.assertAlmostEqual(m1["se"], 0.05)  # mean of the three seeds' SEs
        self.assertEqual(m1["n_runs"], 3)
        self.assertEqual(means["M0"]["hellaswag"]["n_runs"], 1)

    def test_english_uses_the_course_metric_and_chance(self):
        scores = plot_benchmarks.task_scores(Path(self.en[0].split("=", 1)[1]), "english")
        self.assertEqual((scores["hellaswag"]["metric"], scores["hellaswag"]["value"]), ("acc_norm", 0.40))
        self.assertEqual((scores["piqa"]["metric"], scores["piqa"]["value"], scores["piqa"]["chance"]), ("acc", 0.60, 0.5))

    def test_italian_reads_metric_and_chance_from_the_file(self):
        scores = plot_benchmarks.task_scores(Path(self.it[0].split("=", 1)[1]), "italian")
        self.assertEqual((scores["multiblimp_ita"]["metric"], scores["multiblimp_ita"]["chance"]), ("acc_norm", 0.5))
        self.assertEqual((scores["evalita-mp_faq_prompt-1"]["name"], scores["evalita-mp_faq_prompt-1"]["chance"]),
                         ("FAQ P1", 0.25))

    def test_m0_is_neutral_and_the_arms_keep_their_colours(self):
        col = plot_benchmarks.colours(["M0", "M1", "M2"])
        self.assertEqual(col["M0"], plot_benchmarks.M0_COLOUR)
        self.assertEqual((col["M1"], col["M2"]), tuple(plot_benchmarks.SERIES[:2]))  # same as F1-F3

    def test_bad_inputs_are_refused(self):
        with self.assertRaises(SystemExit):
            plot_benchmarks.parse_specs(["no-equals-sign"], "english")
        with self.assertRaises(SystemExit):
            plot_benchmarks.main(["--out-dir", str(self.out)])  # no files at all
        odd = Path(self.tmp.name) / "odd.json"
        odd.write_text(json.dumps({"tasks": {"mmlu": {"metrics": {}}}}))
        with self.assertRaises(SystemExit):
            plot_benchmarks.task_scores(odd, "english")  # not one of the course's English tasks


if __name__ == "__main__":
    unittest.main()