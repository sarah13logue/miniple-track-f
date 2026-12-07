"""Build the Italian training data (format track_f_italian_v1) from a downloaded slice (tasks 23-26).

Steps, in this order (decided 7 Dec, see planning/data_research.md):
  1. drop empty texts; exact dedup on SHA256 of the text after Unicode NFC and whitespace collapsing (first copy kept)
  2. tokenize each kept document with the frozen course tokenizer, <|bos|> first
  3. shuffle whole documents (seed), fill test >= --test-tokens, then dev >= --dev-tokens, the rest is train
     (train keeps the shuffled order); fail if train < --min-train-tokens
  4. leakage checks: no document id or text hash in two splits; report crawl dumps, cluster sizes and
     how many dev/test documents come from a website that also appears in train

Output folder (must not exist yet): train.bin, dev.bin, test.bin (uint16), documents.parquet (every kept
document: id, url, split, tokens), metadata.json (written last; read by continue_pretraining.py).

Run from the repo root:
  python VariABleS_TrackF/src/build_italian.py --slice-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1 \
      --out-dir VariABleS_TrackF/data/italian_v1
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import urlparse

import numpy as np

COURSE = Path(__file__).resolve().parents[2] / "miniple-challenge_original"
sys.path.insert(0, str(COURSE))
from tokenizer_utils import BOS_TOKEN  # noqa: E402
from validation_reference import TOKENIZER_SHA256, sha256_file, verify_tokenizer_reference  # noqa: E402

FORMAT = "track_f_italian_v1"
SPLITS = ("test", "dev", "train")  # filled in this order
_SPACE = re.compile(r"\s+")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slice-dir", type=Path, required=True, help="Folder from download_italian.py")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tokenizer-json", type=Path, default=COURSE / "baselines/validation/tokenizer.json")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--test-tokens", type=int, default=5_000_000)
    p.add_argument("--dev-tokens", type=int, default=5_000_000)
    p.add_argument("--min-train-tokens", type=int, default=800_000_000)
    p.add_argument("--batch-docs", type=int, default=2_000)
    return p.parse_args(argv)


def text_key(text: str) -> bytes:
    """Exact-dedup key: NFC, whitespace runs collapsed to one space, ends stripped."""
    return hashlib.sha256(_SPACE.sub(" ", unicodedata.normalize("NFC", text)).strip().encode()).digest()


def assign_splits(doc_tokens: np.ndarray, targets: dict[str, int], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle documents; fill splits in SPLITS order until each reaches its token target; train takes the rest.
    Returns (order, split index per position in order)."""
    order = np.random.default_rng(seed).permutation(len(doc_tokens))
    cum = np.cumsum(doc_tokens[order])
    split = np.full(len(order), SPLITS.index("train"), dtype=np.int8)
    start = 0
    for i, name in enumerate(SPLITS[:-1]):
        # first position where the running total within this split reaches the target
        base = cum[start - 1] if start else 0
        end = int(np.searchsorted(cum, base + targets[name])) + 1
        if end > len(order):
            raise ValueError(f"Not enough documents to fill {name}")
        split[start:end] = i
        start = end
    return order, split


def site(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def main(argv=None):
    args = parse_args(argv)
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    slice_path = args.slice_dir / "slice.parquet"
    slice_manifest = json.loads((args.slice_dir / "manifest.json").read_text())  # missing = incomplete download
    if sha256_file(slice_path) != slice_manifest["output"]["sha256"]:
        raise ValueError("slice.parquet does not match its manifest SHA256")
    verify_tokenizer_reference(args.tokenizer_json)
    tok = Tokenizer.from_file(str(args.tokenizer_json))
    bos = tok.token_to_id(BOS_TOKEN)
    if bos is None or tok.get_vocab_size() != 32_768:
        raise ValueError("Unexpected tokenizer: need the frozen 32,768-token course tokenizer with <|bos|>")

    args.out_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()

    # Pass 1: dedup + tokenize into one scratch file, document after document.
    pf = pq.ParquetFile(slice_path)
    seen: set[bytes] = set()
    keys, ids, urls, dumps, clusters, lengths = [], [], [], [], [], []
    n_rows = n_empty = n_dup = 0
    scratch = args.out_dir / "all_tokens.tmp"
    with open(scratch, "wb") as out:
        for batch in pf.iter_batches(batch_size=args.batch_docs, columns=["text", "id", "url", "dump", "minhash_cluster_size"]):
            cols = batch.to_pydict()
            texts = []
            for j, text in enumerate(cols["text"]):
                n_rows += 1
                if not text or not text.strip():
                    n_empty += 1
                    continue
                k = text_key(text)
                if k in seen:
                    n_dup += 1
                    continue
                seen.add(k)
                keys.append(k); ids.append(cols["id"][j]); urls.append(cols["url"][j])
                dumps.append(cols["dump"][j]); clusters.append(cols["minhash_cluster_size"][j])
                texts.append(text)
            for enc in tok.encode_batch(texts, add_special_tokens=False):
                arr = np.asarray([bos, *enc.ids], dtype=np.uint16)
                out.write(arr.tobytes())
                lengths.append(len(arr))
            print(f"\r  read {n_rows:,} documents; kept {len(lengths):,}; {sum(lengths):,} tokens", end="", flush=True)
    print()
    if n_rows != slice_manifest["output"]["documents"]:
        raise ValueError(f"Read {n_rows:,} rows, manifest says {slice_manifest['output']['documents']:,}")

    # Split whole documents.
    doc_tokens = np.asarray(lengths, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(doc_tokens)])
    order, split = assign_splits(doc_tokens, {"test": args.test_tokens, "dev": args.dev_tokens}, args.seed)
    totals = {name: int(doc_tokens[order[split == i]].sum()) for i, name in enumerate(SPLITS)}
    if totals["train"] < args.min_train_tokens:
        scratch.unlink()  # don't leave ~2 GB behind in a folder nobody can use
        raise ValueError(f"Train has {totals['train']:,} tokens, below --min-train-tokens {args.min_train_tokens:,}; "
                         "download more row groups (same seed) into a new slice folder")

    # Pass 2: copy documents into the split files in shuffled order.
    src = np.memmap(scratch, dtype=np.uint16, mode="r")
    # Literal special-token text inside a page (e.g. "<|bos|>") becomes the real token, as in the course's English data.
    specials_inside = int(np.isin(src, list(tok.get_added_tokens_decoder())).sum()) - len(lengths)
    files = {}
    for i, name in enumerate(SPLITS):
        path = args.out_dir / f"{name}.bin"
        with open(path, "wb") as f:
            for d in order[split == i]:
                f.write(src[offsets[d]:offsets[d + 1]].tobytes())
        if path.stat().st_size != totals[name] * 2:
            raise RuntimeError(f"{name}.bin has the wrong size")
        files[name] = path
    del src
    scratch.unlink()

    # Leakage checks and slice statistics.
    doc_split = np.empty(len(order), dtype=np.int8)
    doc_split[order] = split
    names = np.asarray(SPLITS)[doc_split]
    for a in range(len(SPLITS)):
        for b in range(a + 1, len(SPLITS)):
            ia = {ids[d] for d in np.flatnonzero(doc_split == a)}
            ib = {ids[d] for d in np.flatnonzero(doc_split == b)}
            ka = {keys[d] for d in np.flatnonzero(doc_split == a)}
            kb = {keys[d] for d in np.flatnonzero(doc_split == b)}
            if ia & ib or ka & kb:
                raise RuntimeError(f"Leakage: {SPLITS[a]} and {SPLITS[b]} share documents")
    train_sites = {site(urls[d]) for d in np.flatnonzero(names == "train")}
    site_overlap = {}
    for name in ("dev", "test"):
        docs = np.flatnonzero(names == name)
        site_overlap[name] = round(sum(site(urls[d]) in train_sites for d in docs) / len(docs), 4)
    cluster = np.asarray(clusters)

    pq.write_table(pa.table({"id": ids, "url": urls, "dump": dumps, "minhash_cluster_size": clusters,
                             "split": names.tolist(), "tokens": doc_tokens,
                             "position": np.argsort(order).astype(np.int64)}),  # rank in the shuffled order
                   args.out_dir / "documents.parquet")
    metadata = {
        "format": FORMAT, "vocab_size": 32_768, "tokenizer_sha256": TOKENIZER_SHA256, "bos_token_id": bos,
        "dtype": "uint16", "files": {f"{n}.bin": totals[n] for n in SPLITS},
        "documents": {n: int((doc_split == i).sum()) for i, n in enumerate(SPLITS)},
        "sha256": {f"{n}.bin": sha256_file(p) for n, p in files.items()},
        "source": {"slice_dir": str(args.slice_dir), "slice_sha256": slice_manifest["output"]["sha256"],
                   "manifest_sha256": sha256_file(args.slice_dir / "manifest.json"),
                   "dataset": slice_manifest["dataset"], "revision": slice_manifest["revision"],
                   "row_groups": slice_manifest["row_groups_requested"], "selection_seed": slice_manifest["seed"]},
        "processing": {
            "rows_read": n_rows, "empty_removed": n_empty, "exact_duplicates_removed": n_dup, "kept": len(lengths),
            "dedup_key": "sha256(NFC text, whitespace runs -> one space, stripped); first copy kept",
            "split": "documents shuffled with seed; test then dev filled to their token targets; train is the rest, in shuffled order",
            "seed": args.seed, "targets": {"test": args.test_tokens, "dev": args.dev_tokens, "min_train": args.min_train_tokens},
            "filters": "none beyond FineWeb-2; no rehydration",
        },
        "checks": {"no_shared_ids_or_text_between_splits": True,
                   "special_tokens_inside_documents": specials_inside,
                   "share_of_docs_whose_site_is_in_train": site_overlap},
        "slice_stats": {
            "dump_years": dict(sorted(Counter(d[8:12] for d in dumps).items())),
            "minhash_cluster_size": {"share_1": round(float((cluster == 1).mean()), 4),
                                     "median": float(np.median(cluster)), "p90": float(np.percentile(cluster, 90))},
            "tokens_per_doc": {"mean": round(float(doc_tokens.mean()), 1), "median": float(np.median(doc_tokens))},
        },
        "command": [sys.executable, *sys.argv],
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    print(json.dumps({k: metadata[k] for k in ("files", "documents", "processing", "checks")}, indent=1))


if __name__ == "__main__":
    main()
