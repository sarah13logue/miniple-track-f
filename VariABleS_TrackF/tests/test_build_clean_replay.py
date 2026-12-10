"""CPU check for build_clean_replay.py (task 28): overlapping documents are dropped, the rest kept in order."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import build_clean_replay as bcr  # noqa: E402
import check_replay_overlap as cro  # noqa: E402

B = cro.BOS


class BuildCleanReplayTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def doc(self, n):
        return self.rng.integers(0, 32_000, n).tolist()

    def write(self, name, docs):
        path = self.dir / name
        np.array([t for d in docs for t in [B] + d], dtype=np.uint16).tofile(path)
        return path

    def test_drops_overlaps_and_keeps_the_rest_in_order(self):
        a, b, c = self.doc(100), self.doc(80), self.doc(120)
        val = self.write("val.bin", [a, b, c])
        x, w, z = self.doc(90), self.doc(70), self.doc(60)
        passage = self.doc(30) + c[10:70] + self.doc(30)  # 60 tokens of validation document c
        src = self.write("rep.bin", [x, b, passage, w, z])
        bcr.main(["--val", str(val), "--replay", f"{src}:150", "--out-dir", str(self.dir / "out")])
        out = np.fromfile(self.dir / "out" / "rep_noval.bin", dtype=np.uint16).tolist()
        self.assertEqual(out, [B] + x + [B] + w)  # 162 >= 151 tokens, so z is not needed
        meta = json.loads((self.dir / "out" / "metadata.json").read_text())["files"][0]
        self.assertEqual((meta["dropped_exact_documents"], meta["dropped_near_documents"]), (1, 1))
        self.assertEqual(meta["output_tokens"], 162)
        cro.main(["--val", str(val), "--replay", f"{self.dir / 'out' / 'rep_noval.bin'}:100000",
                  "--out", str(self.dir / "check.json")])
        total = json.loads((self.dir / "check.json").read_text())["total"]
        self.assertEqual((total["exact_shared_val_documents"], total["near_shared_val_documents"]), (0, 0))

    def test_too_few_clean_tokens_fails(self):
        a = self.doc(100)
        val = self.write("val.bin", [a])
        src = self.write("rep.bin", [self.doc(50), a])
        with self.assertRaises(SystemExit):
            bcr.main(["--val", str(val), "--replay", f"{src}:100", "--out-dir", str(self.dir / "out")])


if __name__ == "__main__":
    unittest.main()
