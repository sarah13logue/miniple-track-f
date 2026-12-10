"""Task 28: does the English replay slice share documents with the frozen English validation?

M2 replaces 20% of its Italian training tokens with English "replay" text from the course's prepared 3B corpus.
English retention is measured on the frozen validation file (val_l2.bin). If a validation document also sits in
the replay slice, M2 is scored partly on text it trained on, and its English CE overstates what replay protects.
The course packs its files so that no document is split across two files, but the same text can occur twice in
the source data, so the overlap is measured, not assumed (course PROTOCOL.md: no exact or near duplicates across
training and validation).

For each replay file the slice is its first TOKENS tokens from offset 0, extended to the end of the document cut
at that point. M2 reads every replay file from offset 0, so any run that reads at most TOKENS tokens per file is
covered (continue_pretraining.py logs the microbatches it takes from each file).

Two counts per replay file:
  exact - documents (the tokens between two <|bos|> markers) identical in the slice and in the validation file;
  near  - validation documents that share at least one 50-token run with the slice. Windows that cross a document
          boundary are ignored, and every hash match is confirmed by comparing the tokens.
"scored" counts only validation documents inside the frozen evaluation (the first 128 x 2048 + 1 tokens), and
"scored_targets_in_shared_runs" is how many of its 262,144 scored targets lie inside a shared 50-token run.
With --manifest, every file's size and SHA256 must match the course's data manifest.

Run from the repo root (numpy only, no GPU):
  python VariABleS_TrackF/src/check_replay_overlap.py \
      --val miniple-challenge_original/baselines/validation/val_l2.bin \
      --replay DATA/decay_l2.bin:100000000 --replay DATA/decay_l3_qa.bin:50000000 \
      --replay DATA/decay_l3_style.bin:50000000 \
      --manifest miniple-challenge_original/baselines/3b/data_manifest.json \
      --out VariABleS_TrackF/results/replay_overlap.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BOS = 32759                 # <|bos|>, the course's document delimiter (baselines/3b/data_metadata.json)
SCORED_TOKENS = 128 * 2048 + 1   # the part of val_l2.bin the frozen English evaluation reads
CHUNK = 8_000_000           # tokens per block in the n-gram pass, to keep memory low
MULT = np.uint64(0x9E3779B97F4A7C15)  # odd multiplier of the rolling hash (arithmetic wraps mod 2**64)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val", type=Path, required=True, help="frozen English validation file (uint16 tokens)")
    p.add_argument("--replay", action="append", required=True, metavar="FILE:TOKENS",
                   help="replay file and how many tokens to check from offset 0; repeat per file")
    p.add_argument("--manifest", type=Path, help="course data_manifest.json: size and SHA256 of every file must match")
    p.add_argument("--ngram", type=int, default=50, help="length in tokens of a 'long shared passage'")
    p.add_argument("--bos", type=int, default=BOS)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def file_info(path: Path, manifest: dict | None) -> dict:
    info = {"file": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    if manifest is not None:
        record = manifest.get(path.name)
        if record is None or record["bytes"] != info["bytes"] or record["sha256"] != info["sha256"]:
            raise SystemExit(f"{path} does not match the course manifest (size or SHA256)")
        info["matches_manifest"] = True
    return info


def doc_spans(tokens: np.ndarray, bos: int) -> list[tuple[int, int]]:
    """(start, end) of each document's content: the tokens after one <|bos|> up to the next.
    Tokens before the first <|bos|> count as a (cut) document; empty spans are dropped."""
    marks = np.flatnonzero(tokens == bos)
    starts = np.concatenate(([0], marks + 1))
    ends = np.concatenate((marks, [len(tokens)]))
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e > s]


def slice_end(tokens: np.ndarray, n: int, bos: int) -> int:
    """First <|bos|> at or after position n, so the document cut at n is checked whole."""
    i = n
    while i < len(tokens):
        hits = np.flatnonzero(tokens[i:i + (1 << 20)] == bos)
        if len(hits):
            return i + int(hits[0])
        i += 1 << 20
    return len(tokens)


def window_hashes(tokens: np.ndarray, n: int, bos: int) -> tuple[np.ndarray, np.ndarray]:
    """Rolling hash of every n-token window that contains no <|bos|>, with the window start positions."""
    m = len(tokens) - n + 1
    if m <= 0:
        return np.empty(0, np.uint64), np.empty(0, np.int64)
    t = np.asarray(tokens, dtype=np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    for k in range(n):
        np.multiply(h, MULT, out=h)
        np.add(h, t[k:k + m], out=h)
    bos_before = np.concatenate(([0], np.cumsum(tokens == bos)))
    clean = bos_before[n:n + m] == bos_before[:m]
    return h[clean], np.flatnonzero(clean)


def digest(tokens: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(tokens).tobytes(), digest_size=16).digest()


def check_file(val, val_spans, val_index, val_starts, val_hash_sorted, val_hash, val_pos, path: Path, want: int,
               n: int, bos: int, manifest) -> dict:
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    end = slice_end(tokens, min(want, len(tokens)), bos)
    part = tokens[:end]
    spans = doc_spans(part, bos)

    exact = []  # (replay document, validation document, length)
    for i, (s, e) in enumerate(spans):
        for j in val_index.get(digest(part[s:e]), []):
            vs, ve = val_spans[j]
            if np.array_equal(part[s:e], val[vs:ve]):
                exact.append((i, j, e - s))

    first_seen = {}  # hash of a validation window -> first replay position with that hash
    a, last = 0, end - n + 1
    while a < last:
        b = min(a + CHUNK, last)
        h, pos = window_hashes(part[a:b + n - 1], n, bos)
        idx = np.minimum(np.searchsorted(val_hash_sorted, h), len(val_hash_sorted) - 1)
        hit = val_hash_sorted[idx] == h if len(val_hash_sorted) else np.zeros(len(h), bool)
        for hv, p in zip(h[hit].tolist(), pos[hit].tolist()):
            first_seen.setdefault(hv, a + p)
        a = b
    near_pos, collisions = [], 0
    if first_seen:
        keys = np.fromiter(first_seen.keys(), dtype=np.uint64, count=len(first_seen))
        mask = np.isin(val_hash, keys)
        for hv, vp in zip(val_hash[mask].tolist(), val_pos[mask].tolist()):
            rp = first_seen[hv]
            if np.array_equal(val[vp:vp + n], part[rp:rp + n]):
                near_pos.append(vp)
            else:
                collisions += 1
    near_docs = sorted({int(d) for d in np.searchsorted(val_starts, near_pos, side="right") - 1}) if near_pos else []
    exact_docs = sorted({j for _, j, _ in exact})
    covered = np.zeros(SCORED_TOKENS, dtype=bool)  # positions 1 .. SCORED_TOKENS-1 are the scored targets
    for vp in near_pos:
        if vp < SCORED_TOKENS:
            covered[vp:vp + n] = True
    covered[0] = False

    return {**file_info(path, manifest), "tokens_requested": want, "tokens_checked": int(end),
            "documents": len(spans),
            "exact_shared_val_documents": len(exact_docs),
            "exact_shared_in_scored_part": sum(val_spans[j][0] < SCORED_TOKENS for j in exact_docs),
            "exact_pairs": [{"replay_doc": i, "val_doc": j, "tokens": L} for i, j, L in exact],
            "near_shared_val_documents": len(near_docs),
            "near_shared_in_scored_part": sum(val_spans[j][0] < SCORED_TOKENS for j in near_docs),
            "near_shared_val_windows": len(near_pos), "hash_collisions": collisions,
            "scored_targets_in_shared_runs": int(covered.sum()),
            "scored_share_in_shared_runs": float(covered.sum() / (SCORED_TOKENS - 1)),
            "near_shared_val_doc_ids": near_docs, "_covered": covered}


def main(argv=None):
    args = parse_args(argv)
    manifest = json.loads(args.manifest.read_text()) if args.manifest else None
    n, bos = args.ngram, args.bos

    val = np.memmap(args.val, dtype=np.uint16, mode="r")
    val_spans = doc_spans(val, bos)
    val_index = {}
    for j, (s, e) in enumerate(val_spans):
        val_index.setdefault(digest(val[s:e]), []).append(j)
    val_starts = np.array([s for s, _ in val_spans])
    val_hash, val_pos = window_hashes(val, n, bos)
    val_hash_sorted = np.unique(val_hash)

    report = {"task": 28, "ngram": n, "bos": bos, "scored_tokens": SCORED_TOKENS,
              "val": {**file_info(args.val, manifest), "tokens": len(val), "documents": len(val_spans),
                      "documents_in_scored_part": int(np.sum(val_starts < SCORED_TOKENS))},
              "replay": []}
    for spec in args.replay:
        path, _, want = spec.rpartition(":")
        if not path or not want.isdigit():
            raise SystemExit(f"--replay expects FILE:TOKENS, got {spec!r}")
        report["replay"].append(check_file(val, val_spans, val_index, val_starts, val_hash_sorted, val_hash, val_pos,
                                           Path(path), int(want), n, bos, manifest))
    covered = np.logical_or.reduce([r.pop("_covered") for r in report["replay"]])
    exact_all = {p["val_doc"] for r in report["replay"] for p in r["exact_pairs"]}
    near_all = {j for r in report["replay"] for j in r["near_shared_val_doc_ids"]}
    report["total"] = {"exact_shared_val_documents": len(exact_all),
                       "exact_shared_in_scored_part": sum(val_spans[j][0] < SCORED_TOKENS for j in exact_all),
                       "near_shared_val_documents": len(near_all),
                       "near_shared_in_scored_part": sum(val_spans[j][0] < SCORED_TOKENS for j in near_all),
                       "scored_targets_in_shared_runs": int(covered.sum()),
                       "scored_share_in_shared_runs": float(covered.sum() / (SCORED_TOKENS - 1))}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for r in report["replay"]:
        print(f"{Path(r['file']).name}: {r['tokens_checked']:,} tokens, {r['documents']:,} documents | "
              f"exact shared {r['exact_shared_val_documents']} (scored {r['exact_shared_in_scored_part']}) | "
              f"val documents with a shared {n}-token run {r['near_shared_val_documents']} "
              f"(scored {r['near_shared_in_scored_part']}) | scored targets in shared runs "
              f"{r['scored_targets_in_shared_runs']:,} ({100 * r['scored_share_in_shared_runs']:.3f}%)")
    tot = report["total"]
    print(f"total: exact {tot['exact_shared_val_documents']}, near {tot['near_shared_val_documents']} "
          f"(scored {tot['near_shared_in_scored_part']}), scored targets in shared runs "
          f"{tot['scored_targets_in_shared_runs']:,} ({100 * tot['scored_share_in_shared_runs']:.3f}%)")


if __name__ == "__main__":
    main()
