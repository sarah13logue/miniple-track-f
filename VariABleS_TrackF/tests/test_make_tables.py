"""Checks for make_tables.py (task 52) on the committed results: every block is filled, a second run changes nothing,
and the script stops when the ledger disagrees with the run logs."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_tables  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ("T1", "criteria", "english_benchmarks", "italian_benchmarks", "evalita_faq", "T2", "T4", "T5")


def run(report: Path, ledger: Path = ROOT / "submission/EXPERIMENT_LEDGER.md"):
    make_tables.main(["--results", str(ROOT / "results"), "--report", str(report), "--ledger", str(ledger),
                      "--update-report"])


class MakeTablesTests(unittest.TestCase):
    def test_report_blocks_are_filled_and_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "REPORT.md"
            shutil.copy(ROOT / "submission/REPORT.md", report)
            run(report)
            first = report.read_text()
            run(report)
            self.assertEqual(report.read_text(), first)
            for name in BLOCKS:
                body = first.split(f"<!-- table:{name} -->")[1].split(f"<!-- /table:{name} -->")[0]
                self.assertNotIn("TODO", body)
                self.assertIn("|", body)
            self.assertIn("| M0 (supplied 50B) | 0 / 0 (inherits 50B English) | 4.215 (67.7) |", first)
            self.assertIn("`0411ab6ae582…` / `a7895241d1c2…` / `f914ea9754a2…`", first)  # M1 checkpoints, T2
            self.assertIn("| **~22.2** | **~6.37** |", first)  # T5 total from the ledger
            appendix = (ROOT / "results/tables/generations_appendix.md").read_text()
            self.assertEqual(appendix.count("\n- **m"), 63)  # 9 prompts × 7 models

    def test_missing_block_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "REPORT.md"
            report.write_text("# empty report\n")
            with self.assertRaises(SystemExit):
                run(report)

    def test_ledger_that_disagrees_with_the_run_logs_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            report, ledger = Path(d) / "REPORT.md", Path(d) / "EXPERIMENT_LEDGER.md"
            shutil.copy(ROOT / "submission/REPORT.md", report)
            text = (ROOT / "submission/EXPERIMENT_LEDGER.md").read_text()
            row = next(line for line in text.splitlines() if line.startswith("| 21 |"))
            self.assertIn("| 1.922 |", row)
            ledger.write_text(text.replace(row, row.replace("| 1.922 |", "| 2.922 |")))
            with self.assertRaises(SystemExit):
                run(report, ledger)

    def test_ledger_cells_and_row_lists(self):
        self.assertEqual(make_tables.ledger_number("0.104"), (0.104, False))
        self.assertEqual(make_tables.ledger_number("~0.17"), (0.17, True))
        self.assertEqual(make_tables.ledger_number("<0.01"), (0.01, True))
        self.assertEqual(make_tables.ledger_number("—"), (None, False))
        total, cell = make_tables.ledger_sum(["~0.1", "0.2", "—"])
        self.assertAlmostEqual(total, 0.3)
        self.assertEqual(cell, "~0.30")
        self.assertEqual(make_tables.ledger_sum(["<0.02", "—"]), (0.02, "<0.02"))
        self.assertEqual(make_tables.row_list(["23", "21", "22", "7", "0a"]), "L0a, L7, L21–L23")
        self.assertEqual(make_tables.row_list(["8", "9"]), "L8, L9")


if __name__ == "__main__":
    unittest.main()
