import json
from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import shuffle_italian_train as sh  # noqa: E402
from validation_reference import sha256_file  # noqa: E402

BOS = 7


class ShuffleTest(unittest.TestCase):
    def test_same_documents_new_order_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "it"
            src.mkdir()
            # Train documents in file order are B, A, C (by position); a dev doc sits between them in position.
            docs = {"A": [BOS, 1, 2], "B": [BOS, 3], "C": [BOS, 4, 5, 6]}
            rows = [("A", "train", 2), ("D", "dev", 1), ("B", "train", 0), ("C", "train", 3)]
            train = np.asarray(docs["B"] + docs["A"] + docs["C"], dtype=np.uint16)
            train.tofile(src / "train.bin")
            np.asarray([BOS, 9], dtype=np.uint16).tofile(src / "dev.bin")
            np.asarray([BOS, 8], dtype=np.uint16).tofile(src / "test.bin")
            pq.write_table(pa.table({"id": [r[0] for r in rows], "split": [r[1] for r in rows],
                                     "tokens": [len(docs.get(r[0], [BOS, 9])) for r in rows],
                                     "position": [r[2] for r in rows]}), src / "documents.parquet")
            meta = {"bos_token_id": BOS, "files": {"train.bin": len(train)},
                    "sha256": {"train.bin": sha256_file(src / "train.bin")}}
            (src / "metadata.json").write_text(json.dumps(meta))

            self.assertEqual(sh.train_document_bounds(src).tolist(), [0, 2, 5, 9])
            sh.main(["--italian-dir", str(src), "--seed", "5"])
            out = Path(tmp) / "it_s5"
            new = np.fromfile(out / "train.bin", dtype=np.uint16)
            order = np.random.default_rng(5).permutation(3)
            expected = [t for d in order for t in (docs["B"], docs["A"], docs["C"])[d]]
            self.assertEqual(new.tolist(), expected)
            self.assertEqual(Counter(new.tolist()), Counter(train.tolist()))
            self.assertEqual(np.fromfile(out / "dev.bin", dtype=np.uint16).tolist(), [BOS, 9])
            m = json.loads((out / "metadata.json").read_text())
            self.assertEqual(m["sha256"]["train.bin"], sha256_file(out / "train.bin"))
            self.assertEqual(m["train_shuffle"]["seed"], 5)
            self.assertEqual(m["files"]["train.bin"], len(train))
            with self.assertRaises(FileExistsError):  # never overwrite an existing copy
                sh.main(["--italian-dir", str(src), "--seed", "5"])


if __name__ == "__main__":
    unittest.main()
