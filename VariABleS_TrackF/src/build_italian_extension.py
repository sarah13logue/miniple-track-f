"""Extend italian_v1's training data for the 1B-token runs (28 Dec), keeping everything already trained on.

The 500M runs trained on the first tokens of italian_v1/train.bin, and the 1B runs branch from their snapshot at
375M tokens, so the extended train.bin must start with italian_v1's train.bin byte for byte. New documents come from
an extension slice (download_italian.py --first-rank: the next row groups of the same permutation). They go only to
train, never to dev or test, which are copied unchanged:

  1. drop empty texts, exact duplicates within the extension, and any document whose id or dedup key (same key as
     build_italian.py) occurs anywhere in the base slice, so no new document repeats a train, dev or test document
  2. tokenize with the frozen tokenizer, <|bos|> first; shuffle the new documents (seed)
  3. train.bin = italian_v1 train.bin + new documents; dev.bin and test.bin copied; check the SHA256 of the prefix

Output folder (must not exist yet): train.bin, dev.bin, test.bin, extension_documents.parquet, metadata.json (last).

Run from the repo root:
  python VariABleS_TrackF/src/build_italian_extension.py \\
      --base-dir VariABleS_TrackF/data/italian_v1 --base-slice-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1 \\
      --ext-slice-dir VariABleS_TrackF/data/fineweb2_ita_slice_ext1 --out-dir VariABleS_TrackF/data/italian_v1x \\
      --min-ext-tokens 168528553
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_italian as bi  # noqa: E402  (same dedup key, tokenizer checks and output format)
from validation_reference import TOKENIZER_SHA256, sha256_file, verify_tokenizer_reference  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-dir", type=Path, required=True, help="italian_v1 (from build_italian.py)")
    p.add_argument("--base-slice-dir", type=Path, required=True, help="the slice italian_v1 was built from")
    p.add_argument("--ext-slice-dir", type=Path, required=True, help="from download_italian.py --first-rank")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--min-ext-tokens", type=int, required=True, help="fail if the new documents hold fewer tokens")
    p.add_argument("--tokenizer-json", type=Path, default=bi.COURSE / "baselines/validation/tokenizer.json")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--batch-docs", type=int, default=2_000)
    return p.parse_args(argv)


def checked_slice(folder: Path):
    import pyarrow.parquet as pq
    manifest = json.loads((folder / "manifest.json").read_text())  # missing = incomplete download
    if sha256_file(folder / "slice.parquet") != manifest["output"]["sha256"]:
        raise ValueError(f"{folder}/slice.parquet does not match its manifest SHA256")
    return pq.ParquetFile(folder / "slice.parquet"), manifest


def main(argv=None):
    args = parse_args(argv)
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    base_meta = json.loads((args.base_dir / "metadata.json").read_text())
    if base_meta.get("format") != bi.FORMAT:
        raise ValueError(f"{args.base_dir} is not {bi.FORMAT} data")
    for name, sha in base_meta["sha256"].items():
        if sha256_file(args.base_dir / name) != sha:
            raise ValueError(f"{args.base_dir}/{name} does not match its metadata SHA256")
    base_pf, base_manifest = checked_slice(args.base_slice_dir)
    if base_manifest["output"]["sha256"] != base_meta["source"]["slice_sha256"]:
        raise ValueError("--base-slice-dir is not the slice italian_v1 was built from")
    ext_pf, ext_manifest = checked_slice(args.ext_slice_dir)
    if (ext_manifest["revision"], ext_manifest["seed"]) != (base_manifest["revision"], base_manifest["seed"]) \
            or ext_manifest.get("first_rank") != base_manifest["row_groups_requested"]:
        raise ValueError("The extension must continue the base slice's permutation (same revision and seed, "
                         "--first-rank = the base's --row-groups)")
    verify_tokenizer_reference(args.tokenizer_json)
    tok = Tokenizer.from_file(str(args.tokenizer_json))
    bos = tok.token_to_id(bi.BOS_TOKEN)
    if bos != base_meta["bos_token_id"]:
        raise ValueError("Tokenizer <|bos|> id differs from the base data")

    args.out_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()

    # Every document of the base slice (train, dev and test alike) is off limits for the extension.
    base_keys, base_ids = set(), set()
    for batch in base_pf.iter_batches(batch_size=args.batch_docs, columns=["text", "id"]):
        cols = batch.to_pydict()
        base_ids.update(cols["id"])
        base_keys.update(bi.text_key(t) for t in cols["text"] if t and t.strip())

    seen: set[bytes] = set()
    ids, urls, dumps, lengths = [], [], [], []
    n_rows = n_empty = n_dup = n_in_base = 0
    scratch = args.out_dir / "ext_tokens.tmp"
    with open(scratch, "wb") as out:
        for batch in ext_pf.iter_batches(batch_size=args.batch_docs, columns=["text", "id", "url", "dump"]):
            cols = batch.to_pydict()
            texts = []
            for j, text in enumerate(cols["text"]):
                n_rows += 1
                if not text or not text.strip():
                    n_empty += 1
                    continue
                k = bi.text_key(text)
                if k in base_keys or cols["id"][j] in base_ids:
                    n_in_base += 1
                    continue
                if k in seen:
                    n_dup += 1
                    continue
                seen.add(k)
                ids.append(cols["id"][j]); urls.append(cols["url"][j]); dumps.append(cols["dump"][j])
                texts.append(text)
            for enc in tok.encode_batch(texts, add_special_tokens=False):
                arr = np.asarray([bos, *enc.ids], dtype=np.uint16)
                out.write(arr.tobytes())
                lengths.append(len(arr))
            print(f"\r  read {n_rows:,} documents; kept {len(lengths):,}; {sum(lengths):,} tokens", end="", flush=True)
    print()
    if n_rows != ext_manifest["output"]["documents"]:
        raise ValueError(f"Read {n_rows:,} rows, manifest says {ext_manifest['output']['documents']:,}")
    doc_tokens = np.asarray(lengths, dtype=np.int64)
    ext_total = int(doc_tokens.sum())
    if ext_total < args.min_ext_tokens:
        scratch.unlink()
        raise ValueError(f"New documents hold {ext_total:,} tokens, below --min-ext-tokens {args.min_ext_tokens:,}; "
                         "download more row groups")

    # train.bin = base train (unchanged) + new documents in shuffled order; hash the prefix while writing.
    order = np.random.default_rng(args.seed).permutation(len(doc_tokens))
    offsets = np.concatenate([[0], np.cumsum(doc_tokens)])
    src = np.memmap(scratch, dtype=np.uint16, mode="r")
    prefix_hash = hashlib.sha256()
    with open(args.out_dir / "train.bin", "wb") as f, open(args.base_dir / "train.bin", "rb") as base:
        for block in iter(lambda: base.read(1 << 24), b""):
            prefix_hash.update(block)
            f.write(block)
        for d in order:
            f.write(src[offsets[d]:offsets[d + 1]].tobytes())
    del src
    scratch.unlink()
    base_train = int(base_meta["files"]["train.bin"])
    if prefix_hash.hexdigest() != base_meta["sha256"]["train.bin"]:
        raise RuntimeError("Prefix of the new train.bin differs from italian_v1 train.bin")
    if (args.out_dir / "train.bin").stat().st_size != (base_train + ext_total) * 2:
        raise RuntimeError("train.bin has the wrong size")
    for name in ("dev.bin", "test.bin"):
        shutil.copyfile(args.base_dir / name, args.out_dir / name)

    pq.write_table(pa.table({"id": ids, "url": urls, "dump": dumps, "tokens": doc_tokens,
                             "position": np.argsort(order).astype(np.int64)}),  # rank among the new documents
                   args.out_dir / "extension_documents.parquet")
    files = {"train.bin": base_train + ext_total, "dev.bin": base_meta["files"]["dev.bin"],
             "test.bin": base_meta["files"]["test.bin"]}
    metadata = {
        "format": bi.FORMAT, "vocab_size": 32_768, "tokenizer_sha256": TOKENIZER_SHA256, "bos_token_id": bos,
        "dtype": "uint16", "files": files,
        "documents": {"train": base_meta["documents"]["train"] + len(lengths),
                      "dev": base_meta["documents"]["dev"], "test": base_meta["documents"]["test"]},
        "sha256": {n: sha256_file(args.out_dir / n) for n in files},
        "train_layout": {"base_tokens": base_train, "base_sha256": base_meta["sha256"]["train.bin"],
                         "extension_tokens": ext_total, "extension_documents": len(lengths),
                         "note": "tokens [0, base_tokens) are italian_v1 train.bin unchanged; the rest are new documents"},
        "source": {"base_dir": str(args.base_dir), "base_metadata_sha256": sha256_file(args.base_dir / "metadata.json"),
                   "base": base_meta["source"],
                   "extension": {"slice_dir": str(args.ext_slice_dir), "slice_sha256": ext_manifest["output"]["sha256"],
                                 "manifest_sha256": sha256_file(args.ext_slice_dir / "manifest.json"),
                                 "revision": ext_manifest["revision"], "selection_seed": ext_manifest["seed"],
                                 "picks": f"{ext_manifest['first_rank']}-{ext_manifest['row_groups_requested'] - 1}"}},
        "processing": {"rows_read": n_rows, "empty_removed": n_empty, "exact_duplicates_removed": n_dup,
                       "removed_as_in_base_slice": n_in_base, "kept": len(lengths),
                       "dedup_key": "same as build_italian.py; also checked against every base-slice document",
                       "seed": args.seed, "min_ext_tokens": args.min_ext_tokens},
        "checks": {"train_prefix_equals_base_train": True, "dev_test_copied_unchanged": True,
                   "no_extension_document_in_base_slice": True},
        "command": [sys.executable, *sys.argv],
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    if metadata["sha256"]["dev.bin"] != base_meta["sha256"]["dev.bin"] or \
            metadata["sha256"]["test.bin"] != base_meta["sha256"]["test.bin"]:
        raise RuntimeError("dev.bin or test.bin changed while copying")
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    print(json.dumps({k: metadata[k] for k in ("files", "train_layout", "processing")}, indent=1))


if __name__ == "__main__":
    main()
