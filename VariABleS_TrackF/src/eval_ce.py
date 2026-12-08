"""Per-sequence cross-entropy of one checkpoint on one token file (task 34), for error bars.

Scores consecutive 2,048-token sequences from the start of the file, exactly like the course's evaluate() (same targets,
same full-vocabulary loss), but keeps one CE per sequence. Their mean equals evaluate()'s mean on the same sequences;
the per-sequence values give a standard error and, between two models on the same file, a paired difference.

Run from the repo root, e.g. on the GPU box:
  python VariABleS_TrackF/src/eval_ce.py --checkpoint runs/m1/final.pt \
      --data VariABleS_TrackF/data/italian_v1/test.bin --out VariABleS_TrackF/results/ce/m1_italian_test.json
  python VariABleS_TrackF/src/eval_ce.py --checkpoint runs/m1/final.pt --sequences 128 \
      --data miniple-challenge_original/baselines/validation/val_l2.bin --out VariABleS_TrackF/results/ce/m1_english.json
"""
from __future__ import annotations

import argparse
from argparse import Namespace
import json
import math
from pathlib import Path

import numpy as np
import torch

import continue_pretraining as cp  # also puts the course code on sys.path
from train import MemmapTokenLoader, autocast_context, choose_device, choose_dtype, sha256_file

SEQ_LEN = 2048


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="uint16 token file, e.g. Italian test.bin")
    p.add_argument("--sequences", type=int, default=None, help="default: every whole sequence in the file")
    p.add_argument("--tokenizer-json", type=Path, default=cp.COURSE / "baselines/validation/tokenizer.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    return p.parse_args(argv)


def per_sequence_ce(model, loader: MemmapTokenLoader, sequences: int, device, dtype) -> list[float]:
    """CE of each of the first `sequences` sequences; batch size 1, so the loss of each forward is one sequence's mean."""
    if sequences * loader.seq_len + 1 > len(loader.tokens):
        raise ValueError("File is too short for --sequences without repeating data")
    model.eval()
    loader.reset(0)
    out = []
    with torch.no_grad():
        for _ in range(sequences):
            x, y = loader.next_batch(batch_size=1)
            with autocast_context(device, dtype):
                out.append(float(model(x, y)))
    return out


def main(argv=None):
    args = parse_args(argv)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    cuda = device.type == "cuda"
    model, ckpt_sha = cp.load_init_weights(args.checkpoint, Namespace(
        seq_len=SEQ_LEN, attn="flash" if cuda else "sdpa", loss_backend="liger" if cuda else "chunked"), device)

    n_tokens = args.data.stat().st_size // 2
    sequences = args.sequences or (n_tokens - 1) // SEQ_LEN
    ce = per_sequence_ce(model, MemmapTokenLoader(args.data, 1, SEQ_LEN, device, seed=0), sequences, device, dtype)
    if not all(map(math.isfinite, ce)):
        raise ValueError("Non-finite loss")

    # Bytes of each sequence's targets, tokens[1 + i*T : 1 + (i+1)*T], as evaluate() scores them.
    lengths = cp.token_byte_lengths(args.tokenizer_json)
    targets = np.memmap(args.data, dtype=np.uint16, mode="r")[1:sequences * SEQ_LEN + 1].reshape(sequences, SEQ_LEN)
    seq_bytes = lengths[targets].sum(axis=1)
    arr = np.asarray(ce)
    mean = float(arr.mean())
    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": ckpt_sha,
        "data": str(args.data), "data_sha256": sha256_file(args.data),
        "sequences": sequences, "sequence_length": SEQ_LEN, "tokens_scored": sequences * SEQ_LEN,
        "ce": mean, "ce_se": float(arr.std(ddof=1) / math.sqrt(sequences)) if sequences > 1 else None,
        "perplexity": math.exp(mean),
        "bits_per_byte": cp.bits_per_byte(mean, sequences * SEQ_LEN, int(seq_bytes.sum())),
        "device": str(device), "dtype": str(dtype), "torch_version": torch.__version__,
        "per_sequence_ce": ce, "per_sequence_bytes": seq_bytes.tolist(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report) + "\n")
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("per_sequence")}, indent=1))


if __name__ == "__main__":
    main()
