"""CPU check for check_replay_overlap.py (task 28) on tiny synthetic token files; numpy only."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import check_replay_overlap as cro  # noqa: E402

B = cro.BOS


class CheckReplayOverlapTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def doc(self, n):
        return self.rng.integers(0, 32_000, n).tolist()

    def write(self, name, docs):
        """Pack documents the course's way: <|bos|> before each one, uint16."""
        path = self.dir / name
        np.array([t for d in docs for t in [B] + d], dtype=np.uint16).tofile(path)
        return path

    def run_check(self, val, replay_specs, *extra):
        out = self.dir / "out.json"
        args = ["--val", str(val), "--out", str(out), *extra]
        for spec in replay_specs:
            args += ["--replay", spec]
        cro.main(args)
        return json.loads(out.read_text())

    def test_finds_exact_copy_and_shared_passage(self):
        a, b, c = self.doc(100), self.doc(80), self.doc(120)
        val = self.write("val.bin", [a, b, c])
        passage = self.doc(30) + c[10:70] + self.doc(30)  # 60 tokens of c inside another document
        rep = self.write("rep.bin", [self.doc(90), b, passage, self.doc(100)])
        r = self.run_check(val, [f"{rep}:100000"])["replay"][0]
        self.assertEqual(r["exact_shared_val_documents"], 1)
        self.assertEqual(r["exact_pairs"][0]["val_doc"], 1)  # b
        self.assertEqual(r["near_shared_val_doc_ids"], [1, 2])  # b whole, c through the passage
        self.assertEqual(r["hash_collisions"], 0)

    def test_unrelated_slice_reports_zero(self):
        val = self.write("val.bin", [self.doc(100), self.doc(100)])
        rep = self.write("rep.bin", [self.doc(100) for _ in range(5)])
        total = self.run_check(val, [f"{rep}:100000"])["total"]
        self.assertEqual(total["exact_shared_val_documents"], 0)
        self.assertEqual(total["near_shared_val_documents"], 0)

    def test_document_cut_by_the_slice_is_checked_whole(self):
        a = self.doc(100)
        val = self.write("val.bin", [a])
        rep = self.write("rep.bin", [self.doc(100), a, self.doc(100)])  # the copy of a is tokens 102..201
        r = self.run_check(val, [f"{rep}:150"])["replay"][0]
        self.assertEqual(r["tokens_checked"], 202)  # extended to the next <|bos|>
        self.assertEqual(r["exact_shared_val_documents"], 1)

    def test_windows_across_documents_are_ignored(self):
        short = [self.doc(30), self.doc(30)]  # each shorter than a 50-token window
        val = self.write("val.bin", short)
        rep = self.write("rep.bin", short)
        r = self.run_check(val, [f"{rep}:100000"])["replay"][0]
        self.assertEqual(r["exact_shared_val_documents"], 2)
        self.assertEqual(r["near_shared_val_documents"], 0)  # only windows spanning a <|bos|> would match

    def test_scored_part_is_counted_separately(self):
        a, b, c = self.doc(100), self.doc(80), self.doc(120)
        val = self.write("val.bin", [a, b, c])  # c starts at token 183
        rep = self.write("rep.bin", [self.doc(50), c])
        old, cro.SCORED_TOKENS = cro.SCORED_TOKENS, 150
        try:
            r = self.run_check(val, [f"{rep}:100000"])["replay"][0]
        finally:
            cro.SCORED_TOKENS = old
        self.assertEqual((r["exact_shared_val_documents"], r["exact_shared_in_scored_part"]), (1, 0))
        self.assertEqual((r["near_shared_val_documents"], r["near_shared_in_scored_part"]), (1, 0))

    def test_counts_scored_targets_inside_shared_runs(self):
        a = self.doc(100)
        val = self.write("val.bin", [a])  # a is tokens 1..100, all inside the scored part
        rep = self.write("rep.bin", [self.doc(20) + a[:60] + self.doc(20)])
        total = self.run_check(val, [f"{rep}:100000"])["total"]
        self.assertEqual(total["scored_targets_in_shared_runs"], 60)  # the 60 shared tokens, positions 1..60

    def test_files_must_match_the_manifest(self):
        val = self.write("val.bin", [self.doc(100)])
        rep = self.write("rep.bin", [self.doc(100)])

        def record(p):
            return {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

        good = self.dir / "good.json"
        good.write_text(json.dumps({"val.bin": record(val), "rep.bin": record(rep)}))
        self.assertTrue(self.run_check(val, [f"{rep}:100000"], "--manifest", str(good))["replay"][0]["matches_manifest"])
        bad = self.dir / "bad.json"
        bad.write_text(json.dumps({"val.bin": record(val), "rep.bin": {**record(rep), "sha256": "0" * 64}}))
        with self.assertRaises(SystemExit):
            self.run_check(val, [f"{rep}:100000"], "--manifest", str(bad))


if __name__ == "__main__":
    unittest.main()
