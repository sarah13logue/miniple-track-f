"""CPU checks for build_italian.py on a tiny synthetic slice (no network)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import build_italian as bi
import continue_pretraining as cp
from tokenizers import Tokenizer
from validation_reference import sha256_file

TOKENIZER = bi.COURSE / "baselines/validation/tokenizer.json"
WORDS = "casa gatto mare sole luna strada libro tempo città amico notte fiume".split()


def make_slice(folder: Path, n: int = 300) -> list[str]:
    rng = np.random.default_rng(0)
    texts = [" ".join(rng.choice(WORDS, rng.integers(5, 60))) + f" documento {i}." for i in range(n)]
    texts[7] += " <|bos|>"  # literal special-token text inside one page
    texts += [texts[3], "  " + texts[5].replace(" ", "\n  ") + " ", "", "   "]  # exact dup, whitespace dup, 2 empty
    t = pa.table({"text": texts, "id": [f"id{i}" for i in range(len(texts))],
                  "url": [f"https://www.site{i % 40}.it/p{i}" for i in range(len(texts))],
                  "dump": ["CC-MAIN-2020-10"] * len(texts), "minhash_cluster_size": [1 + i % 3 for i in range(len(texts))]})
    folder.mkdir()
    pq.write_table(t, folder / "slice.parquet")
    (folder / "manifest.json").write_text(json.dumps({
        "dataset": "test", "revision": "test", "seed": 0, "row_groups_requested": 1,
        "output": {"documents": len(texts), "sha256": sha256_file(folder / "slice.parquet")}}))
    return texts


class BuildItalian(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.texts = make_slice(self.d / "slice")

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, **kw):
        args = ["--slice-dir", str(self.d / "slice"), "--out-dir", str(self.d / "out"),
                "--test-tokens", "800", "--dev-tokens", "800", "--min-train-tokens", "1000", "--batch-docs", "50"]
        for k, v in kw.items():
            args += [f"--{k.replace('_', '-')}", str(v)]
        bi.main(args)
        return json.loads((self.d / "out/metadata.json").read_text())

    def test_dedup_split_and_format(self):
        meta = self.build()
        p = meta["processing"]
        self.assertEqual((p["rows_read"], p["empty_removed"], p["exact_duplicates_removed"], p["kept"]), (304, 2, 2, 300))
        self.assertGreaterEqual(meta["files"]["test.bin"], 800)
        self.assertGreaterEqual(meta["files"]["dev.bin"], 800)
        self.assertEqual(sum(meta["documents"].values()), 300)
        self.assertEqual(meta["checks"]["special_tokens_inside_documents"], 1)

        docs = pq.read_table(self.d / "out/documents.parquet").to_pandas()
        self.assertEqual(docs["id"].nunique(), 300)  # each kept document in exactly one split
        for name in bi.SPLITS:
            self.assertEqual(int(docs.loc[docs.split == name, "tokens"].sum()), meta["files"][f"{name}.bin"])

        # The train file is the train documents, in shuffled order, each = <|bos|> + its tokens.
        tok = Tokenizer.from_file(str(TOKENIZER))
        train = np.fromfile(self.d / "out/train.bin", dtype=np.uint16)
        pos = 0
        for _, row in docs[docs.split == "train"].sort_values("position").iterrows():
            text = self.texts[int(row["id"][2:])]
            expected = [meta["bos_token_id"], *tok.encode(text, add_special_tokens=False).ids]
            self.assertEqual(train[pos:pos + len(expected)].tolist(), expected)
            pos += len(expected)
        self.assertEqual(pos, len(train))

        cp.load_italian_metadata(self.d / "out")  # the training script accepts the folder
        self.assertEqual(meta["tokenizer_sha256"], cp.TOKENIZER_SHA256)

    def test_same_seed_same_split(self):
        a = self.build()
        (self.d / "out").rename(self.d / "out1")
        b = self.build()
        self.assertEqual(a["sha256"], b["sha256"])

    def test_too_little_train_fails(self):
        with self.assertRaises(ValueError):
            self.build(min_train_tokens=10**9)
        self.assertFalse((self.d / "out/all_tokens.tmp").exists())  # no 2 GB leftover


if __name__ == "__main__":
    unittest.main()
