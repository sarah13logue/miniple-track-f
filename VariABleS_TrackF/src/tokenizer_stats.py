"""Tokenizer statistics (table T3, task 29): the frozen course tokenizer on Italian vs English.

Works directly on packed token files: documents are split at <|bos|>, decoded back to text (the byte-level BPE
round-trips exactly; every document is re-encoded and checked), then measured. The last document of each file
is left out, because the course's English validation file cuts its last document at the 5M-token boundary.

Definitions (tokens exclude <|bos|>):
  tokens per byte / per character, characters per token   over all kept documents
  words              maximal runs of Unicode letters and digits (regex \\w+, without "_")
  tokens per word    tokens / words ("fertility", Rust et al. 2021, ACL, "How Good is Your Tokenizer?")
  word split rate    share of words covered by 2 or more tokens ("continued words", same paper)

Run from the repo root (defaults: Italian dev vs the frozen English validation):
  python VariABleS_TrackF/src/tokenizer_stats.py --out VariABleS_TrackF/results/tokenizer_stats.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

COURSE = Path(__file__).resolve().parents[2] / "miniple-challenge_original"
sys.path.insert(0, str(COURSE))
from tokenizer_utils import BOS_TOKEN  # noqa: E402
from validation_reference import sha256_file, verify_tokenizer_reference  # noqa: E402

WORD = re.compile(r"[^\W_]+")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--italian", type=Path, default=Path("VariABleS_TrackF/data/italian_v1/dev.bin"))
    p.add_argument("--english", type=Path, default=COURSE / "baselines/validation/val_l2.bin")
    p.add_argument("--tokenizer-json", type=Path, default=COURSE / "baselines/validation/tokenizer.json")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def documents(tokens: np.ndarray, bos: int) -> list[np.ndarray]:
    """Documents without their <|bos|>; the file's last document is dropped (may be truncated)."""
    starts = np.flatnonzero(tokens == bos)
    if len(starts) < 2 or starts[0] != 0:
        raise ValueError("Expected a file of whole documents, each starting with <|bos|>")
    return [tokens[a + 1:b] for a, b in zip(starts[:-1], starts[1:])]


def stats(docs: list[np.ndarray], tok) -> dict:
    n_tok = n_bytes = n_chars = n_words = n_split = 0
    lengths = []
    for ids in docs:
        ids = ids.tolist()
        text = tok.decode(ids, skip_special_tokens=False)
        enc = tok.encode(text, add_special_tokens=False)
        if enc.ids != ids:
            raise ValueError("Tokenizer did not round-trip a document; statistics would be wrong")
        # Byte tokens of one accented letter share offsets, so count overlaps exactly instead of walking tokens:
        # tokens overlapping word [s, e) = #(token start < e) - #(token end <= s).
        starts = np.sort([a for a, _ in enc.offsets])
        ends = np.sort([b for _, b in enc.offsets])
        for m in WORD.finditer(text):
            n_split += (np.searchsorted(starts, m.end(), "left") - np.searchsorted(ends, m.start(), "right")) > 1
        n_words += sum(1 for _ in WORD.finditer(text))
        n_tok += len(ids); n_bytes += len(text.encode()); n_chars += len(text)
        lengths.append(len(ids))
    lengths = np.asarray(lengths)
    return {
        "documents": len(docs), "tokens": n_tok, "bytes": n_bytes, "characters": n_chars, "words": n_words,
        "tokens_per_byte": round(n_tok / n_bytes, 4), "tokens_per_character": round(n_tok / n_chars, 4),
        "characters_per_token": round(n_chars / n_tok, 3), "tokens_per_word": round(n_tok / n_words, 3),
        "word_split_rate": round(n_split / n_words, 4),
        "doc_tokens_mean": round(float(lengths.mean()), 1), "doc_tokens_median": float(np.median(lengths)),
    }


def main(argv=None):
    args = parse_args(argv)
    from tokenizers import Tokenizer

    verify_tokenizer_reference(args.tokenizer_json)
    tok = Tokenizer.from_file(str(args.tokenizer_json))
    bos = tok.token_to_id(BOS_TOKEN)
    result = {"definitions": __doc__.split("Definitions")[1].split("Run from")[0].strip()}
    for lang, path in (("italian", args.italian), ("english", args.english)):
        result[lang] = {"file": str(path), "sha256": sha256_file(path),
                        **stats(documents(np.fromfile(path, dtype=np.uint16), bos), tok)}
    result["italian_over_english"] = {k: round(result["italian"][k] / result["english"][k], 3)
                                      for k in ("tokens_per_byte", "tokens_per_word", "word_split_rate")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")

    rows = [("Documents", "documents"), ("Tokens per byte", "tokens_per_byte"),
            ("Tokens per character", "tokens_per_character"), ("Characters per token", "characters_per_token"),
            ("Tokens per word", "tokens_per_word"), ("Word split rate", "word_split_rate"),
            ("Tokens per document (mean)", "doc_tokens_mean"), ("Tokens per document (median)", "doc_tokens_median")]
    print("| Statistic | Italian | English |\n|---|---:|---:|")
    for label, k in rows:
        print(f"| {label} | {result['italian'][k]:,} | {result['english'][k]:,} |")


if __name__ == "__main__":
    main()
