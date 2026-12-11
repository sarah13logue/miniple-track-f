"""CPU check for stats_ce.py (task 67) on synthetic eval_ce outputs with known effects; numpy only."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stats_ce  # noqa: E402

N = 400
SEEDS = (1337, 1338, 1339)


class StatsCeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.rng = np.random.default_rng(0)
        self.base_it = self.rng.normal(4.2, 0.3, N)
        self.base_en = self.rng.normal(2.8, 0.4, N)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, run, it, en, sha_it="it", course=3.0):
        for key, ce, sha in (("italian_test", it, sha_it), ("english_all", en, "en")):
            (self.dir / f"{run}_{key}.json").write_text(json.dumps({
                "per_sequence_ce": list(map(float, ce)), "per_sequence_bytes": [6000] * N,
                "tokens_scored": N * 2048, "data_sha256": sha}))
        (self.dir / f"{run}_english_128_course.json").write_text(json.dumps({"loss": course}))

    def make(self, m1_en=1.0, m2_en=0.2, m1_it=-2.0, m2_it=-1.95, m2_seed_en=None, noise=0.05):
        self.write("m0", self.base_it, self.base_en)
        for k, s in enumerate(SEEDS):
            e = lambda: self.rng.normal(0, noise, N)  # noqa: E731
            self.write(f"m1_s{s}", self.base_it + m1_it + e(), self.base_en + m1_en + e())
            shift = m2_en if m2_seed_en is None else m2_seed_en[k]
            self.write(f"m2_s{s}", self.base_it + m2_it + e(), self.base_en + shift + e())

    def run_stats(self):
        out = self.dir / "out"
        stats_ce.main(["--ce-dir", str(self.dir), "--out-dir", str(out), "--bootstrap", "2000"])
        return json.loads((out / "ce_stats.json").read_text())

    def test_supported_case_and_paired_se(self):
        self.make()
        r = self.run_stats()
        self.assertTrue(r["overall_hypothesis"]["supported"])
        rep = r["replay_hypothesis"]
        self.assertTrue(rep["supported"])
        self.assertAlmostEqual(rep["english_rise_kept"]["value"], 0.2, delta=0.02)
        self.assertAlmostEqual(rep["italian_gain_kept"]["value"], 1.95 / 2.0, delta=0.01)
        lo, hi = rep["english_rise_kept"]["ci95"]
        self.assertLess(lo, rep["english_rise_kept"]["value"])
        self.assertGreater(hi, rep["english_rise_kept"]["value"])
        # paired SE = SE of the per-sequence differences of the seed-averaged CEs
        avg = lambda a: np.mean([json.loads((self.dir / f"{a}_s{s}_english_all.json").read_text())["per_sequence_ce"]  # noqa: E731
                                 for s in SEEDS], axis=0)
        d = avg("m2") - avg("m1")
        c = r["differences"]["english_all"]["M2-M1"]
        self.assertAlmostEqual(c["mean"], d.mean(), places=10)
        self.assertAlmostEqual(c["se"], d.std(ddof=1) / math.sqrt(N), places=10)
        self.assertAlmostEqual(c["mean_bpb"], d.mean() * 2048 / (6000 * math.log(2)), places=10)
        self.assertEqual(r["sequences"]["english_robustness"], N - 128)

    def test_ratio_above_threshold_fails(self):
        self.make(m2_en=0.85)
        rep = self.run_stats()["replay_hypothesis"]
        self.assertFalse(rep["english_rise_kept"]["pass"])
        self.assertFalse(rep["supported"])

    def test_ratio_not_computed_when_m1_change_is_noise(self):
        self.make(m1_en=0.0, m2_en=0.0, noise=0.3)
        rep = self.run_stats()["replay_hypothesis"]
        self.assertIsNone(rep["english_rise_kept"]["value"])
        self.assertFalse(rep["english_rise_kept"]["pass"])

    def test_every_seed_pair_must_pass(self):
        self.make(m2_seed_en=(0.2, 0.2, 1.1))  # third M2 seed worse than its M1 partner
        rep = self.run_stats()["replay_hypothesis"]
        self.assertEqual(rep["english_m2_below_m1"]["per_seed_pass"], [True, True, False])
        self.assertFalse(rep["supported"])

    def test_different_evaluation_data_is_refused(self):
        self.make()
        self.write("m1_s1338", self.base_it, self.base_en, sha_it="other")
        with self.assertRaises(SystemExit):
            self.run_stats()


if __name__ == "__main__":
    unittest.main()
