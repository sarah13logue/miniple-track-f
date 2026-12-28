"""Download the bounded FineWeb-2 Italian slice decided in task 21 (see planning/data_research.md).

Row groups (1,000 documents each) are chosen as the first --row-groups entries of
numpy.random.default_rng(--seed).permutation(N) over all N row groups of all train files, listed in
file-name order. Taking more row groups later keeps the earlier ones; --first-rank K downloads only picks K onwards
(an extension slice that adds to an earlier one without re-downloading it). Only the chosen row groups are read,
at a pinned dataset revision; nothing is filtered or deduplicated here (that is the next step).

Output folder (must not exist yet):
  slice.parquet   chosen documents, plus source_file, row_group and pick_rank (position in the permutation)
  manifest.json   revision, seed, every train file (size, Hub SHA256, row groups), every pick, output SHA256,
                  library versions; written last, so a folder without it is an incomplete download

Run from the repo root:
  python VariABleS_TrackF/src/download_italian.py --out-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1
Extension used for the 1B-token M1 (28 Dec): picks 700-874 of the same permutation:
  python VariABleS_TrackF/src/download_italian.py --row-groups 875 --first-rank 700 \
      --out-dir VariABleS_TrackF/data/fineweb2_ita_slice_ext1
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys

import numpy as np

REPO = "HuggingFaceFW/fineweb-2"
REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"  # decided 6 Dec; pinned so the slice never changes
TRAIN_DIR = "data/ita_Latn/train"
COLUMNS = ["text", "id", "url", "dump", "minhash_cluster_size", "language_score"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--row-groups", type=int, default=700)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--first-rank", type=int, default=0, help="skip the first K picks (already downloaded)")
    return p.parse_args(argv)


def select_row_groups(counts: list[tuple[str, int]], k: int, seed: int) -> list[tuple[str, int]]:
    """First k of a seeded permutation over all (file, row group) pairs, files in the given order."""
    flat = [(path, i) for path, n in counts for i in range(n)]
    if not 0 < k <= len(flat):
        raise ValueError(f"--row-groups must be between 1 and {len(flat):,}")
    return [flat[j] for j in np.random.default_rng(seed).permutation(len(flat))[:k]]


def write_slice(fs, picks: list[tuple[str, int]], out_path: Path, first_rank: int = 0) -> tuple[int, dict]:
    """Read the picked row groups file by file and append them to one parquet file.
    pick_rank is the position in the whole permutation, so it starts at first_rank."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rank = {pick: first_rank + r for r, pick in enumerate(picks)}
    by_file = defaultdict(list)
    for path, rg in picks:
        by_file[path].append(rg)
    rows, per_pick, writer = 0, {}, None
    try:
        for n, path in enumerate(sorted(by_file), 1):
            with fs.open(path, "rb") as f:
                pf = pq.ParquetFile(f)
                for rg in sorted(by_file[path]):
                    expected = pf.metadata.row_group(rg).num_rows
                    t = pf.read_row_group(rg, columns=COLUMNS)
                    if t.num_rows != expected:
                        raise RuntimeError(f"{path} row group {rg}: read {t.num_rows} rows, footer says {expected}")
                    t = (t.append_column("source_file", pa.array([path] * t.num_rows))
                          .append_column("row_group", pa.array([rg] * t.num_rows, pa.int32()))
                          .append_column("pick_rank", pa.array([rank[(path, rg)]] * t.num_rows, pa.int32())))
                    writer = writer or pq.ParquetWriter(out_path, t.schema)
                    writer.write_table(t)
                    rows += t.num_rows
                    per_pick[(path, rg)] = t.num_rows
            print(f"  [{n}/{len(by_file)}] {path.rsplit('/', 1)[-1]}: {len(by_file[path])} row groups; {rows:,} documents so far",
                  flush=True)
    finally:
        if writer:
            writer.close()
    return rows, per_pick


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main(argv=None):
    args = parse_args(argv)
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    args.out_dir.mkdir(parents=True, exist_ok=False)  # never mix two downloads in one folder
    started = datetime.now(timezone.utc).isoformat()
    fs = HfFileSystem()
    root = f"datasets/{REPO}@{REVISION}/"

    tree = HfApi().list_repo_tree(REPO, repo_type="dataset", path_in_repo=TRAIN_DIR, revision=REVISION, expand=True)
    files = sorted((f for f in tree if f.path.endswith(".parquet")), key=lambda f: f.path)
    print(f"{len(files)} train files at {REPO}@{REVISION[:7]}; reading footers", flush=True)
    listing = []
    for f in files:
        with fs.open(root + f.path, "rb") as fh:
            md = pq.ParquetFile(fh).metadata
        listing.append({"path": f.path, "size": f.size, "hub_sha256": f.lfs.sha256 if f.lfs else None,
                        "row_groups": md.num_row_groups, "rows": md.num_rows})
    total = sum(x["row_groups"] for x in listing)
    if not 0 <= args.first_rank < args.row_groups:
        raise SystemExit("--first-rank must be at least 0 and below --row-groups")
    picks = select_row_groups([(x["path"], x["row_groups"]) for x in listing], args.row_groups, args.seed)[args.first_rank:]
    print(f"Chose picks {args.first_rank}-{args.row_groups - 1} of {total:,} row groups (seed {args.seed}); downloading",
          flush=True)

    out = args.out_dir / "slice.parquet"
    # shortcut: no retry or resume; a network error aborts the run (~10 min) and you rerun into a new folder.
    # Add retries if that happens twice.
    rows, per_pick = write_slice(fs, [(root + p, rg) for p, rg in picks], out, args.first_rank)
    manifest = {
        "dataset": REPO, "config": "ita_Latn", "split": "train", "revision": REVISION,
        "selection": "first row_groups of numpy.random.default_rng(seed).permutation(N) over all (file, row group) "
                     "pairs, files sorted by path",
        "seed": args.seed, "row_groups_requested": args.row_groups, "first_rank": args.first_rank,
        "row_groups_total": total,
        "columns": COLUMNS,
        "files": listing,
        "picks": [{"rank": args.first_rank + r, "path": p, "row_group": rg, "rows": per_pick[(root + p, rg)]}
                  for r, (p, rg) in enumerate(picks)],
        "output": {"file": out.name, "documents": rows, "sha256": sha256_file(out)},
        "note": "Hub SHA256s are of whole files and are recorded, not re-checked: only row groups were read, "
                "at a fixed commit, so the content cannot change.",
        "command": [sys.executable, *sys.argv],
        "packages": {n: package_version(n) for n in ("numpy", "pyarrow", "huggingface_hub", "datasets")},
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"Done: {rows:,} documents in {out} (sha256 {manifest['output']['sha256'][:12]}…)")


if __name__ == "__main__":
    main()
