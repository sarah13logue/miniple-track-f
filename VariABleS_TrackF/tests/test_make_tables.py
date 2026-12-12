"""Check for make_tables.py (task 52) on the committed results: every block is filled, and a second run changes nothing."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_tables  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ("T1", "english_benchmarks", "italian_benchmarks", "evalita_faq", "T4")


class MakeTablesTests(unittest.TestCase):
    def test_report_blocks_are_filled_and_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "REPORT.md"
            shutil.copy(ROOT / "submission/REPORT.md", report)
            args = ["--results", str(ROOT / "results"), "--report", str(report), "--update-report"]
            make_tables.main(args)
            first = report.read_text()
            make_tables.main(args)
            self.assertEqual(report.read_text(), first)
            for name in BLOCKS:
                body = first.split(f"<!-- table:{name} -->")[1].split(f"<!-- /table:{name} -->")[0]
                self.assertNotIn("TODO", body)
                self.assertIn("|", body)
            self.assertIn("| M0 (supplied 50B) | 0 / 0 (inherits 50B English) | 4.215 (67.7) |", first)

    def test_missing_block_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "REPORT.md"
            report.write_text("# empty report\n")
            with self.assertRaises(SystemExit):
                make_tables.main(["--results", str(ROOT / "results"), "--report", str(report), "--update-report"])


if __name__ == "__main__":
    unittest.main()
