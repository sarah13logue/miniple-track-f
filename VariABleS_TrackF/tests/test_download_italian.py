"""CPU checks for download_italian.py: row-group selection and slice writing, on local files (no network)."""
from pathlib import Path
import sys
import tempfile
import unittest

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import download_italian as di


class SelectRowGroups(unittest.TestCase):
    counts = [("a.parquet", 50), ("b.parquet", 30), ("c.parquet", 20)]

    def test_deterministic_unique_and_spread(self):
        picks = di.select_row_groups(self.counts, 40, 1337)
        self.assertEqual(picks, di.select_row_groups(self.counts, 40, 1337))
        self.assertEqual(len(set(picks)), 40)
        self.assertEqual({p for p, _ in picks}, {"a.parquet", "b.parquet", "c.parquet"})
        self.assertTrue(all(0 <= rg < dict(self.counts)[p] for p, rg in picks))

    def test_taking_more_keeps_earlier_picks(self):
        self.assertEqual(di.select_row_groups(self.counts, 60, 1337)[:40], di.select_row_groups(self.counts, 40, 1337))

    def test_extension_picks_continue_the_same_permutation(self):
        full = di.select_row_groups(self.counts, 60, 1337)
        self.assertEqual(full[40:], di.select_row_groups(self.counts, 60, 1337)[40:])
        self.assertFalse(set(full[40:]) & set(di.select_row_groups(self.counts, 40, 1337)))

    def test_bounds(self):
        for k in (0, 101):
            with self.assertRaises(ValueError):
                di.select_row_groups(self.counts, k, 1337)


class WriteSlice(unittest.TestCase):
    def test_reads_only_picked_row_groups(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in ("a", "b"):
                t = pa.table({c: pa.array([f"{name}{i}" for i in range(12)]) if c not in ("minhash_cluster_size", "language_score")
                              else pa.array(range(12), pa.int64() if c == "minhash_cluster_size" else pa.float64())
                              for c in di.COLUMNS + ["extra"]})
                pq.write_table(t, d / f"{name}.parquet", row_group_size=4)  # 3 row groups of 4 rows
            picks = [(str(d / "b.parquet"), 2), (str(d / "a.parquet"), 0), (str(d / "b.parquet"), 0)]
            rows, per_pick = di.write_slice(fsspec.filesystem("file"), picks, d / "out.parquet")
            out = pq.read_table(d / "out.parquet")
            self.assertEqual(rows, 12)
            self.assertEqual(out.num_rows, 12)
            self.assertNotIn("extra", out.column_names)  # only the chosen columns are kept
            self.assertEqual(sorted(out["text"].to_pylist()), sorted([f"a{i}" for i in range(4)] + [f"b{i}" for i in (0, 1, 2, 3, 8, 9, 10, 11)]))
            ranks = {(s, g): r for s, g, r in zip(out["source_file"].to_pylist(), out["row_group"].to_pylist(), out["pick_rank"].to_pylist())}
            self.assertEqual(ranks, {pick: r for r, pick in enumerate(picks)})
            self.assertEqual(set(per_pick.values()), {4})
            # An extension slice records absolute ranks in the permutation.
            di.write_slice(fsspec.filesystem("file"), picks, d / "ext.parquet", first_rank=700)
            self.assertEqual(sorted(pq.read_table(d / "ext.parquet")["pick_rank"].to_pylist())[::4], [700, 701, 702])


if __name__ == "__main__":
    unittest.main()
