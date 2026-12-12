"""Checks for make_result_json.py (task 55): one complete template object per final run, values that match the result
files, nulls only where a template field does not apply to Track F, and the committed submission/result.json up to date."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_result_json as mrj  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT.parent / "miniple-challenge_original"


def nulls(obj, prefix=""):
    """Paths of every null value, e.g. 'evaluation.preceding_evaluation'."""
    if obj is None:
        return [prefix.rstrip(".")]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in nulls(v, f"{prefix}{k}.")]
    return []


@unittest.skipUnless((COURSE / "templates/result.json").exists(), "course submodule not checked out")
class ResultJsonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "result.json"
        mrj.main(["--out", str(cls.out)])
        cls.runs = json.loads(cls.out.read_text())
        cls.template = json.loads((COURSE / "templates/result.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_one_complete_object_per_final_run(self):
        self.assertEqual([r["run_name"] for r in self.runs],
                         [f"{arm}_s{seed}" for arm in ("m1", "m2") for seed in (1337, 1338, 1339)])
        for r in self.runs:
            self.assertEqual(mrj.missing_keys(self.template, r), [])
            self.assertEqual(sorted(nulls(r)), sorted(mrj.NOT_APPLICABLE))

    def test_values_match_the_result_files(self):
        saved = {}
        for line in (ROOT / "results/checkpoints_sha256.txt").read_text().splitlines():
            if line.strip().endswith("/final.pt"):
                digest, path = line.split()
                saved[path.split("/")[-2]] = digest
        target = self.template["evaluation"]["target_ce"]
        for r in self.runs:
            run = r["run_name"]
            course = json.loads((ROOT / f"results/ce/{run}_english_128_course.json").read_text())
            self.assertEqual(r["evaluation"]["checkpoint_sha256"], saved[run])
            self.assertEqual(r["evaluation"]["final_ce"], course["loss"])
            self.assertEqual(r["evaluation"]["target_reached"], course["loss"] <= target)
            mix = r["data"]["mixture_by_token_count"]
            self.assertEqual(mix["italian"] + mix["english_replay"], r["data"]["nonpadding_token_exposures"])
            self.assertEqual(mix["english_replay"] > 0, run.startswith("m2"))

    def test_committed_file_is_up_to_date(self):
        self.assertEqual((ROOT / "submission/result.json").read_text(), self.out.read_text())


if __name__ == "__main__":
    unittest.main()
