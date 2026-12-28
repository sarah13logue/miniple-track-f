"""CPU checks for build_italian_extension.py on tiny synthetic slices (no network)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_build_italian import SRC, make_slice  # noqa: E402

sys.path.insert(0, str(SRC))
import build_italian as bi  # noqa: E402
import build_italian_extension as bx  # noqa: E402
import continue_pretraining as cp  # noqa: E402
from validation_reference import sha256_file  # noqa: E402


class BuildItalianExtension(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        base_texts = make_slice(self.d / "slice")
        bi.main(["--slice-dir", str(self.d / "slice"), "--out-dir", str(self.d / "v1"), "--test-tokens", "800",
                 "--dev-tokens", "800", "--min-train-tokens", "1000", "--batch-docs", "50"])
        new = [f"testo nuovo numero {i} con parole diverse." for i in range(40)]
        # one copy of a base document (whatever split it landed in), one duplicate inside the extension, one empty
        texts = new + [base_texts[11], new[0], ""]
        ext = self.d / "ext"
        ext.mkdir()
        pq.write_table(pa.table({"text": texts, "id": [f"x{i}" for i in range(len(texts))],
                                 "url": [f"https://nuovo{i}.it" for i in range(len(texts))],
                                 "dump": ["CC-MAIN-2021-04"] * len(texts)}), ext / "slice.parquet")
        (ext / "manifest.json").write_text(json.dumps({
            "dataset": "test", "revision": "test", "seed": 0, "row_groups_requested": 2, "first_rank": 1,
            "output": {"documents": len(texts), "sha256": sha256_file(ext / "slice.parquet")}}))

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, min_tokens=10):
        bx.main(["--base-dir", str(self.d / "v1"), "--base-slice-dir", str(self.d / "slice"),
                 "--ext-slice-dir", str(self.d / "ext"), "--out-dir", str(self.d / "v1x"),
                 "--min-ext-tokens", str(min_tokens), "--batch-docs", "7"])
        return json.loads((self.d / "v1x/metadata.json").read_text())

    def test_extends_train_keeps_prefix_dev_and_test(self):
        meta = self.build()
        base = json.loads((self.d / "v1/metadata.json").read_text())
        p = meta["processing"]
        self.assertEqual((p["rows_read"], p["empty_removed"], p["removed_as_in_base_slice"],
                          p["exact_duplicates_removed"], p["kept"]), (43, 1, 1, 1, 40))
        old = (self.d / "v1/train.bin").read_bytes()
        new = (self.d / "v1x/train.bin").read_bytes()
        self.assertEqual(new[:len(old)], old)
        self.assertEqual(len(new) // 2, base["files"]["train.bin"] + meta["train_layout"]["extension_tokens"])
        for name in ("dev.bin", "test.bin"):
            self.assertEqual((self.d / "v1x" / name).read_bytes(), (self.d / "v1" / name).read_bytes())
        self.assertEqual(meta["documents"]["train"], base["documents"]["train"] + 40)
        cp.load_italian_metadata(self.d / "v1x")  # the trainer accepts the folder

    def test_too_few_tokens_fails(self):
        with self.assertRaisesRegex(ValueError, "below --min-ext-tokens"):
            self.build(min_tokens=10**9)

    def test_extension_must_continue_the_permutation(self):
        m = json.loads((self.d / "ext/manifest.json").read_text())
        m["first_rank"] = 0
        (self.d / "ext/manifest.json").write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, "continue the base slice"):
            self.build()


if __name__ == "__main__":
    unittest.main()
