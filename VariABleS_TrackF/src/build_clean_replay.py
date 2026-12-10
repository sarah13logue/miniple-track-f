"""Task 28: English replay files without the documents that overlap the frozen English validation.

check_replay_overlap.py found validation documents inside the replay slice M2 would read (exact copies of templated
web pages and a few articles, plus long shared passages). This script reads each replay file from offset 0, drops
every document that is an exact copy of a validation document or shares a 50-token run with one (matches confirmed
token by token), and writes the other documents in their original order and packing (<|bos|> before each) until the
output holds at least TOKENS + 1 tokens. M2 then reads the clean files from offset 0. Same inputs, same bytes out.

Run from the repo root (numpy only), then check the output with check_replay_overlap.py:
  python VariABleS_TrackF/src/build_clean_replay.py \
      --val miniple-challenge_original/baselines/validation/val_l2.bin \
      --replay DATA/decay_l2.bin:60000000 --replay DATA/decay_l3_qa.bin:30000000 \
      --replay DATA/decay_l3_style.bin:30000000 \
      --manifest miniple-challenge_original/baselines/3b/data_manifest.json \
      --out-dir VariABleS_TrackF/data/english_replay_noval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import check_replay_overlap as cro


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--replay", action="append", required=True, metavar="FILE:TOKENS",
                   help="source replay file and the minimum number of tokens to write; repeat per file")
    p.add_argument("--manifest", type=Path, help="course data_manifest.json: the source files must match it")
    p.add_argument("--ngram", type=int, default=50)
    p.add_argument("--bos", type=int, default=cro.BOS)
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args(argv)


def overlapping(part, spans, val, val_spans, val_index, uh, upos, n, bos) -> np.ndarray:
    """1 = exact copy of a validation document, 2 = shares an n-token run with one, 0 = clean; one value per span."""
    kind = np.zeros(len(spans), dtype=np.int8)
    for i, (s, e) in enumerate(spans):
        for j in val_index.get(cro.digest(part[s:e]), []):
            vs, ve = val_spans[j]
            if np.array_equal(part[s:e], val[vs:ve]):
                kind[i] = 1
                break
    if len(uh) == 0:
        return kind
    starts = np.array([s for s, _ in spans])
    a, last = 0, len(part) - n + 1
    while a < last:
        b = min(a + cro.CHUNK, last)
        h, pos = cro.window_hashes(part[a:b + n - 1], n, bos)
        idx = np.minimum(np.searchsorted(uh, h), len(uh) - 1)
        for k in np.flatnonzero(uh[idx] == h).tolist():
            p, vp = a + int(pos[k]), int(upos[idx[k]])
            d = int(np.searchsorted(starts, p, side="right") - 1)
            if kind[d] == 0 and np.array_equal(part[p:p + n], val[vp:vp + n]):
                kind[d] = 2
        a = b
    return kind


def main(argv=None):
    args = parse_args(argv)
    manifest = json.loads(args.manifest.read_text()) if args.manifest else None
    n, bos = args.ngram, args.bos
    val = np.memmap(args.val, dtype=np.uint16, mode="r")
    val_spans = cro.doc_spans(val, bos)
    val_index = {}
    for j, (s, e) in enumerate(val_spans):
        val_index.setdefault(cro.digest(val[s:e]), []).append(j)
    val_hash, val_pos = cro.window_hashes(val, n, bos)
    uh, first = np.unique(val_hash, return_index=True)
    upos = val_pos[first]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"task": 28, "rule": f"drop documents that are an exact copy of a validation document or share a "
                                f"{n}-token run with one; keep order and <|bos|> packing",
            "ngram": n, "bos": bos, "val": cro.file_info(args.val, manifest), "files": []}
    for spec in args.replay:
        src, _, want = spec.rpartition(":")
        if not src or not want.isdigit():
            raise SystemExit(f"--replay expects FILE:TOKENS, got {spec!r}")
        src, need = Path(src), int(want) + 1
        tokens = np.memmap(src, dtype=np.uint16, mode="r")
        end = cro.slice_end(tokens, min(len(tokens), int(need * 1.1)), bos)
        while True:  # scan a prefix long enough that the kept documents reach `need` tokens
            part = tokens[:end]
            spans = cro.doc_spans(part, bos)
            kind = overlapping(part, spans, val, val_spans, val_index, uh, upos, n, bos)
            if sum(e - s + 1 for (s, e), k in zip(spans, kind) if k == 0) >= need or end == len(tokens):
                break
            end = cro.slice_end(tokens, min(len(tokens), int(end * 1.25)), bos)

        out = args.out_dir / f"{src.stem}_noval.bin"
        written, used, dropped = 0, 0, {1: [0, 0], 2: [0, 0]}  # kind -> [documents, tokens]
        marker = np.array([bos], dtype=np.uint16).tobytes()
        with out.open("wb") as f:
            for (s, e), k in zip(spans, kind):
                if written >= need:
                    break
                used = e
                if k:
                    dropped[int(k)][0] += 1
                    dropped[int(k)][1] += e - s
                    continue
                f.write(marker)
                f.write(np.ascontiguousarray(part[s:e]).tobytes())
                written += e - s + 1
        if written < need:
            raise SystemExit(f"{src} has too few clean tokens: {written:,} < {need:,}")
        meta["files"].append({"source": cro.file_info(src, manifest), "source_tokens_used": int(used),
                              "tokens_requested": int(want),
                              "dropped_exact_documents": dropped[1][0], "dropped_exact_tokens": dropped[1][1],
                              "dropped_near_documents": dropped[2][0], "dropped_near_tokens": dropped[2][1],
                              "output": cro.file_info(out, None), "output_tokens": written})
        r = meta["files"][-1]
        print(f"{src.name} -> {out.name}: {written:,} tokens from the first {used:,} source tokens; dropped "
              f"{r['dropped_exact_documents']} exact + {r['dropped_near_documents']} near documents "
              f"({r['dropped_exact_tokens'] + r['dropped_near_tokens']:,} tokens)")
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
