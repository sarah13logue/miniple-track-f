"""Make a seed-specific copy of the Italian data with the training documents in a new random order.

Why: the course loader reads train.bin in order and uses its seed only when it wraps, which a 500M-token run never
does, so --seed alone does not change a run. Each extra seed therefore trains on its own document order.

  python VariABleS_TrackF/src/shuffle_italian_train.py --italian-dir VariABleS_TrackF/data/italian_v1 --seed 1338

writes VariABleS_TrackF/data/italian_v1_s1338/: train.bin (same documents, whole, in the order of
numpy default_rng(seed).permutation), dev.bin and test.bin as symlinks to the originals (unchanged), and
metadata.json (the original plus the new train.bin SHA256 and a "train_shuffle" record).
Seed 1337 needs no copy: the original train.bin is already in a seed-1337 shuffled order (build_italian.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "miniple-challenge_original"))
from validation_reference import sha256_file  # noqa: E402


def train_document_bounds(italian_dir: Path) -> np.ndarray:
    """Start offsets of the training documents in train.bin, plus the end (length n_docs + 1)."""
    docs = pq.read_table(italian_dir / "documents.parquet", columns=["split", "tokens", "position"]).to_pandas()
    lengths = docs[docs.split == "train"].sort_values("position").tokens.to_numpy()
    return np.concatenate([[0], np.cumsum(lengths)])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--italian-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out-dir", type=Path, help="default: <italian-dir>_s<seed>")
    args = p.parse_args(argv)
    src_dir = args.italian_dir.resolve()
    out = args.out_dir or src_dir.with_name(f"{src_dir.name}_s{args.seed}")
    meta = json.loads((src_dir / "metadata.json").read_text())
    if sha256_file(src_dir / "train.bin") != meta["sha256"]["train.bin"]:
        raise SystemExit("train.bin does not match its metadata SHA256")

    bounds = train_document_bounds(src_dir)
    src = np.memmap(src_dir / "train.bin", dtype=np.uint16, mode="r")
    bos = int(meta["bos_token_id"])
    if bounds[-1] != len(src) or not (src[bounds[:-1]] == bos).all():
        raise SystemExit("documents.parquet does not describe train.bin (lengths or <|bos|> starts differ)")

    out.mkdir(parents=False, exist_ok=False)
    order = np.random.default_rng(args.seed).permutation(len(bounds) - 1)
    with open(out / "train.bin", "wb") as f:
        for d in order:
            f.write(src[bounds[d]:bounds[d + 1]].tobytes())
    if (out / "train.bin").stat().st_size != len(src) * 2:
        raise SystemExit("shuffled train.bin has the wrong size")
    for name in ("dev.bin", "test.bin", "documents.parquet"):
        (out / name).symlink_to(src_dir / name)

    meta["sha256"]["train.bin"] = sha256_file(out / "train.bin")
    meta["train_shuffle"] = {"seed": args.seed, "method": "numpy default_rng(seed).permutation over whole training documents",
                             "documents": int(len(order)), "from_dir": str(src_dir),
                             "from_train_sha256": sha256_file(src_dir / "train.bin")}
    (out / "metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"out_dir": str(out), **meta["train_shuffle"], "train_sha256": meta["sha256"]["train.bin"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
