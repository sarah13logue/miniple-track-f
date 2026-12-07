"""CPU checks for tokenizer_stats.py (no network)."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tokenizer_stats as ts
from tokenizers import Tokenizer

TOK = Tokenizer.from_file(str(ts.COURSE / "baselines/validation/tokenizer.json"))
BOS = TOK.token_to_id(ts.BOS_TOKEN)
TEXTS = ["L'acqua è più fresca perché la città è vicina al fiume, nel 2023.",
         "Precipitevolissimevolmente: un avverbio lunghissimo! E poi... perché no?",
         "The quick brown fox jumps over the lazy dog's back, isn't it?"]


def pack(texts):
    return np.asarray([t for x in texts for t in [BOS, *TOK.encode(x, add_special_tokens=False).ids]], dtype=np.uint16)


class TokenizerStats(unittest.TestCase):
    def test_documents_split_at_bos_and_drop_last(self):
        docs = ts.documents(pack(TEXTS), BOS)
        self.assertEqual(len(docs), 2)
        self.assertEqual(TOK.decode(docs[1].tolist(), skip_special_tokens=False), TEXTS[1])
        with self.assertRaises(ValueError):
            ts.documents(pack(TEXTS)[1:], BOS)  # does not start with <|bos|>

    def test_counts_match_brute_force(self):
        docs = ts.documents(pack(TEXTS + ["fine"]), BOS)
        s = ts.stats(docs, TOK)
        words = split = 0
        for text in TEXTS:
            offs = TOK.encode(text, add_special_tokens=False).offsets
            for m in ts.WORD.finditer(text):
                words += 1
                split += sum(a < m.end() and b > m.start() for a, b in offs) > 1
        self.assertEqual(s["words"], words)
        self.assertAlmostEqual(s["word_split_rate"], round(split / words, 4))
        self.assertEqual(s["bytes"], sum(len(t.encode()) for t in TEXTS))
        self.assertEqual(s["characters"], sum(len(t) for t in TEXTS))
        self.assertGreater(s["word_split_rate"], 0)  # "Precipitevolissimevolmente" cannot be one token


if __name__ == "__main__":
    unittest.main()
