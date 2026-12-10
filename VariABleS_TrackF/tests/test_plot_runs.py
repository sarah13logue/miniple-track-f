"""CPU tests for plot_runs.py (task 50): synthetic metrics.jsonl files, no GPU or course code needed."""
import csv
from pathlib import Path 
import json
import tempfile
import sys
import unittest


SRC = Path(__file__).resolve().parents[1] /"src"
sys.path.insert(0,str(SRC))
import plot_runs # noqa: E402


FINAL_ARGS = {"micro_batch": 20, "grad_accum": 4, "seq_len": 2048, "total_tokens": 499_875_840,
              "warmup_tokens": 25_000_000, "decay_tokens": 125_000_000, "eval_sequences": 128}
TPU = 20 * 4 * 2048  # 163,840 tokens per update

def write_metrics(path: Path, english_share: float, it_ce: list[float], en_ce: list[float]) -> Path:
    """A miniature run in the format continue_pretraining.py writes, with the final runs' schedule arguments."""
    steps = [0, 50, 150, 300]
    rows = [{"event": "start", "args": {**FINAL_ARGS, "english_share": english_share}}]
    for i, step in enumerate(steps):
        tokens = step * TPU
        rows.append({"event": "eval", "step": step, "tokens": tokens,
                     "italian_tokens": int(tokens * (1 - english_share)), "english_tokens": int(tokens * english_share),
                     "italian_dev": {"ce": it_ce[i], "bits_per_byte": it_ce[i] / 2},
                     "english_val": {"ce": en_ce[i], "bits_per_byte": en_ce[i] / 3}})
        if step:
            rows.append({"event": "train", "step": step, "tokens": tokens, "loss_italian": it_ce[i] + 0.1,
                         "loss_english": en_ce[i] + 0.1 if english_share else None})
    rows.append({"event": "complete", "tokens": steps[-1] * TPU})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path

class PlotRunsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        start_it, start_en = 4.16, 2.80
        self.m1 = [write_metrics(d / f"m1_{s}.jsonl", 0.0, [start_it, 3.5 + k, 3.0 + k, 2.6 + k],
                                 [start_en, 2.9 + k, 3.1 + k, 3.3 + k]) for s, k in ((1, 0.0), (2, 0.1), (3, 0.2))]
        self.m2 = [write_metrics(d / f"m2_{s}.jsonl", 0.2, [start_it, 3.7 + k, 3.2 + k, 2.8 + k],
                                 [start_en, 2.82 + k, 2.85 + k, 2.9 + k]) for s, k in ((1, 0.0), (2, 0.1), (3, 0.2))]
        self.dir = d

    def tearDown(self):
        self.tmp.cleanup()

    def run_args(self):
        return [a for p in self.m1 for a in ("--run", f"M1={p}")] + [a for p in self.m2 for a in ("--run", f"M2={p}")]

    def test_writes_every_figure_with_its_data(self):
        out = self.dir / "figs"
        written = {p.name for p in plot_runs.main(self.run_args() + ["--out-dir", str(out)])}
        for stem in ("F1_P3_tradeoff", "F2_P1_P2_learning_curves", "F3_P4_training_loss_by_language"):
            self.assertIn(f"{stem}.png", written)
            self.assertIn(f"{stem}.svg", written)
        for data in ("eval_points.csv", "arm_means.csv", "train_points.csv", "figures.json"):
            self.assertIn(data, written)
        manifest = json.loads((out / "figures.json").read_text())
        self.assertEqual(len(manifest["inputs"]), 6)
        self.assertEqual(manifest["figures"]["F2_P1_P2_learning_curves"]["data"], ["eval_points.csv", "arm_means.csv"])
        self.assertEqual(len(manifest["inputs"][0]["sha256"]), 64)
        with (out / "eval_points.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 24)  # 6 runs x 4 evaluations

    def test_arm_mean_is_the_mean_over_seeds_at_each_evaluation(self):
        out = self.dir / "means"
        plot_runs.main(self.run_args() + ["--out-dir", str(out)])
        with (out / "arm_means.csv").open() as stream:
            rows = {(r["label"], int(r["tokens"])): r for r in csv.DictReader(stream)}
        m1_last = rows[("M1", 300 * TPU)]
        self.assertEqual(m1_last["n_runs"], "3")
        self.assertAlmostEqual(float(m1_last["italian_dev_ce_mean"]), 2.7)   # mean of 2.6, 2.7, 2.8
        self.assertAlmostEqual(float(m1_last["english_val_ce_mean"]), 3.4)   # mean of 3.3, 3.4, 3.5

    def test_schedule_markers_match_the_trainer(self):
        run = plot_runs.load_run("M1", self.m1[0])
        self.assertEqual(run.tokens_per_update, 163_840)
        self.assertEqual(run.schedule_updates(), (153, 2_289))  # the proposal's end of warmup and start of cooldown

    def test_m0_value_is_the_shared_step_zero(self):
        runs = plot_runs.parse_run_args([f"M1={self.m1[0]}", f"M2={self.m2[0]}"])
        self.assertAlmostEqual(plot_runs.m0_value(runs, "english_val", "ce"), 2.80)
        self.assertEqual(plot_runs.protocol(runs), "first 128 sequences")

    def test_same_label_same_colour_in_first_appearance_order(self):
        runs = plot_runs.parse_run_args([f"M1={self.m1[0]}", f"M2={self.m2[0]}", f"M1={self.m1[1]}"])
        self.assertEqual(plot_runs.colours(runs), {"M1": plot_runs.SERIES[0], "M2": plot_runs.SERIES[1]})

    def test_single_runs_and_bits_per_byte(self):
        out = self.dir / "single"
        plot_runs.main(["--run", f"pilot={self.m1[0]}", "--out-dir", str(out), "--metric", "bpb"])
        self.assertTrue((out / "F1_P3_tradeoff.png").exists())

    def test_bad_inputs_are_refused(self):
        with self.assertRaises(SystemExit):
            plot_runs.parse_run_args([str(self.m1[0])])  # no LABEL=
        empty = self.dir / "empty.jsonl"
        empty.write_text(json.dumps({"event": "start", "args": {}}) + "\n")
        with self.assertRaises(ValueError):
            plot_runs.load_run("x", empty)


if __name__ == "__main__":
    unittest.main()