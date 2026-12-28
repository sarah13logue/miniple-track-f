"""Track F: continued pretraining of a supplied checkpoint on Italian, with optional English replay.

This is a new training stage, not a resume: only the model weights (ckpt["model"]) are loaded.
The optimizer, learning-rate schedule and data order start fresh. The reference trainer
(train.py) is not modified; its loader, evaluator, schedule, optimizer and checkpoint code are
reused so the measured CE is computed exactly as for the reference models.

Logged to <out-dir>/metrics.jsonl:
  start      configuration, init-checkpoint SHA256, data metadata, git revision, library versions
  train      training objective (full-vocabulary CE on training batches), overall and split into
             Italian and English-replay batches; lr, throughput
  eval       Italian dev CE and English frozen-validation CE at the same step, with bits per byte;
             always at step 0 (before any update; must equal the init checkpoint's numbers), at
             1M/2M/5M/10M tokens (EARLY_EVAL_TOKENS), every --eval-every-tokens, and at the end
  snapshot   weights-only checkpoint at fixed token milestones and at the schedule boundaries
             (end of warmup, start of cooldown)
  complete   wall-clock time, GPU-hours and cost

Branching (28 Dec, for the 1B-token runs): --start-step S continues the same schedule from update S, starting from
the weights-only snapshot saved after update S of an earlier run with the same data arguments. Every data reader
starts exactly where an uninterrupted run would be at update S, and the step and token counters continue from there,
so the logs join the earlier run's. Only the weights are carried over (snapshots hold no optimizer state), so the
optimizer is new and --rewarm-tokens ramps the learning rate up again from zero.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import metadata
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]  # repo root (this file is VariABleS_TrackF/src/); git revision recorded from here pins the course submodule too
COURSE = ROOT / "miniple-challenge_original"  # course repo as a git submodule, unchanged
sys.path[:0] = [str(COURSE), str(COURSE / "scripts")]

from model import MiniPLE, MiniPLEConfig
from train import (
    MemmapTokenLoader, autocast_context, choose_device, choose_dtype, compile_training_model,
    evaluate, log_metrics, make_optimizer, save_checkpoint, sha256_file, wsd_lr,
)
from evaluate_loss import validation_files
from validation_reference import TOKENIZER_SHA256

ITALIAN_FORMAT = "track_f_italian_v1"
# Extra evaluations right after the LR re-warm, where Italian gain and English forgetting move fastest.
EARLY_EVAL_TOKENS = (1_000_000, 2_000_000, 5_000_000, 10_000_000)


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init-checkpoint", type=Path, required=True,
                   help="Checkpoint whose model weights start the stage "
                        "(e.g. miniple-challenge_original/baselines/50b/final_l3_mix.pt)")
    p.add_argument("--italian-dir", type=Path, required=True,
                   help=f"Folder with train.bin, dev.bin and metadata.json (format {ITALIAN_FORMAT})")
    p.add_argument("--english-val-dir", type=Path, default=COURSE / "baselines/validation")
    p.add_argument("--out-dir", type=Path, required=True)

    p.add_argument("--total-tokens", type=int, required=True,
                   help="Adaptation budget in training tokens (Italian + English); floored to whole updates")
    p.add_argument("--english-share", type=float, default=0.0,
                   help="Fraction of microbatches taken from English replay (0 = Italian only)")
    p.add_argument("--english-replay", action="append", default=[], metavar="FILE[:OFFSET]",
                   help="Packed uint16 English stream, optionally starting at token OFFSET. "
                        "Repeat to cycle several files in order (e.g. l2, l2, qa, style for 50/25/25); "
                        "a file listed twice is read on from where it stopped, never from the start again")

    p.add_argument("--micro-batch", type=int, default=20)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--lr", type=float, default=6e-4, help="AdamW peak LR (embeddings, norms)")
    p.add_argument("--muon-lr", type=float, default=8e-4, help="Muon peak LR (hidden matrices)")
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-tokens", type=int, default=10_000_000)
    p.add_argument("--decay-tokens", type=int, required=True,
                   help="Length of the final linear cooldown to zero LR")

    p.add_argument("--start-step", type=int, default=0,
                   help="branch: continue the schedule from this update; --init-checkpoint must be the snapshot "
                        "saved after it (same data arguments as the earlier run)")
    p.add_argument("--rewarm-tokens", type=int, default=0,
                   help="with --start-step: ramp the learning rate linearly from 0 over this many tokens")
    p.add_argument("--eval-every-tokens", type=int, default=20_000_000)
    p.add_argument("--eval-sequences", type=int, default=128,
                   help="Sequences of --seq-len for both Italian dev and English validation")
    p.add_argument("--snapshot-every-tokens", type=int, default=100_000_000,
                   help="Weights-only snapshot interval (0 disables); the end of warmup and the start of "
                        "cooldown are always snapshotted")
    p.add_argument("--log-interval", type=int, default=10)

    p.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    p.add_argument("--loss-backend", choices=["auto", "torch", "liger", "chunked"], default="auto")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", default="max-autotune-no-cudagraphs")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--price-per-hour", type=float, default=None, help="USD per GPU-hour, for cost logging")
    return p.parse_args(argv)


def english_microbatches(total: int, share: float) -> list[bool]:
    """Deterministic interleave: microbatch m is English when floor((m+1)*share) > floor(m*share)."""
    if not 0.0 <= share < 1.0:
        raise ValueError("--english-share must be in [0, 1)")
    return [math.floor((m + 1) * share) > math.floor(m * share) for m in range(total)]


def token_byte_lengths(tokenizer_json: Path) -> np.ndarray:
    """UTF-8 bytes per token id. Byte-level BPE stores one character per byte; special tokens are 0."""
    spec = json.loads(tokenizer_json.read_text())
    pre = spec.get("pre_tokenizer") or {}
    if "ByteLevel" not in json.dumps(pre) or spec["model"]["type"] != "BPE":
        raise ValueError("Byte counting assumes the course's byte-level BPE tokenizer")
    lengths = np.zeros(32_768, dtype=np.int64)
    for text, idx in spec["model"]["vocab"].items():
        lengths[idx] = len(text)
    for added in spec.get("added_tokens", []):
        lengths[added["id"]] = 0
    return lengths


def eval_target_bytes(path: Path, sequences: int, seq_len: int, byte_lengths: np.ndarray) -> int:
    """Bytes covered by the targets evaluate() scores: tokens[1 : sequences*seq_len + 1]."""
    tokens = np.memmap(path, dtype=np.uint16, mode="r")[1:sequences * seq_len + 1]
    return int(byte_lengths[tokens].sum())


def bits_per_byte(ce: float, targets: int, n_bytes: int) -> float:
    return ce * targets / (n_bytes * math.log(2))


def load_italian_metadata(italian_dir: Path) -> dict:
    meta = json.loads((italian_dir / "metadata.json").read_text())
    if meta.get("format") != ITALIAN_FORMAT or int(meta.get("vocab_size", -1)) != 32_768:
        raise ValueError(f"{italian_dir} is not {ITALIAN_FORMAT} data with vocab_size 32768")
    if meta.get("tokenizer_sha256") != TOKENIZER_SHA256:
        raise ValueError("Italian data was not tokenized with the frozen course tokenizer")
    for name in ("train.bin", "dev.bin"):
        expected = int(meta["files"][name])
        if (italian_dir / name).stat().st_size != expected * 2:
            raise ValueError(f"{name}: size does not match metadata token count {expected:,}")
    return meta


def load_init_weights(path: Path, args, device) -> tuple[MiniPLE, str]:
    """Weights only: the checkpoint's optimizer, schedule, loader and RNG state are ignored."""
    state = torch.load(path, map_location="cpu", weights_only=False)  # trusted course/own checkpoints only
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    if cfg.vocab_size != 32_768 or cfg.max_seq_len != args.seq_len:
        raise ValueError("Init checkpoint must use vocabulary 32768 and the chosen --seq-len")
    cfg.attn_backend = args.attn
    cfg.loss_backend = args.loss_backend
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    del state
    return model.to(device), sha256_file(path)


def git_revision() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None):
    t_start = time.time()
    args = parse_args(argv)
    if args.english_share > 0 and not args.english_replay:
        raise SystemExit("--english-share > 0 needs at least one --english-replay file")

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")

    # Budget and exact token accounting (no source may wrap around and repeat data).
    tokens_per_micro = args.micro_batch * args.seq_len
    tokens_per_step = tokens_per_micro * args.grad_accum
    total_steps = args.total_tokens // tokens_per_step
    decay_steps = args.decay_tokens // tokens_per_step
    warmup_steps = max(1, math.ceil(args.warmup_tokens / tokens_per_step))
    stable_end = total_steps - decay_steps
    if not 0 < warmup_steps <= stable_end <= total_steps:
        raise SystemExit("Need warmup <= total - decay; check --total-tokens/--warmup-tokens/--decay-tokens")
    is_english = english_microbatches(total_steps * args.grad_accum, args.english_share)
    n_english = sum(is_english)
    n_italian = len(is_english) - n_english
    start = args.start_step
    if start and not warmup_steps <= start < stable_end:
        raise SystemExit("--start-step must lie after the warmup and before the cooldown")
    if args.rewarm_tokens and not start:
        raise SystemExit("--rewarm-tokens needs --start-step")
    rewarm_steps = math.ceil(args.rewarm_tokens / tokens_per_step) if args.rewarm_tokens else 0
    pre_english = sum(is_english[:start * args.grad_accum])  # microbatches an uninterrupted run used before `start`
    pre_italian = start * args.grad_accum - pre_english

    it_meta = load_italian_metadata(args.italian_dir)
    it_train = MemmapTokenLoader(args.italian_dir / "train.bin", args.micro_batch, args.seq_len, device, args.seed)
    it_train.reset(pre_italian * tokens_per_micro)
    if n_italian * tokens_per_micro + 1 > len(it_train.tokens):
        raise SystemExit(f"train.bin has {len(it_train.tokens):,} tokens; budget needs "
                         f"{n_italian * tokens_per_micro + 1:,}")
    # One reader per file: a file listed twice continues where it stopped, so no English batch is repeated.
    readers, replay = {}, []  # replay: the cycle order, one entry per --english-replay
    for i, spec in enumerate(args.english_replay):
        path, _, offset = spec.partition(":")
        key = Path(path).resolve()
        if key not in readers:
            loader = MemmapTokenLoader(Path(path), args.micro_batch, args.seq_len, device, args.seed + 100 + len(readers))
            loader.reset(int(offset or 0))
            readers[key] = {"file": path, "offset": loader.pos, "microbatches": 0, "before_start": 0, "loader": loader}
        elif int(offset or 0) != readers[key]["offset"]:
            raise SystemExit(f"{path} is listed with two different offsets; give each file one offset")
        readers[key]["microbatches"] += len(range(i, n_english, len(args.english_replay)))
        readers[key]["before_start"] += len(range(i, pre_english, len(args.english_replay)))
        replay.append(readers[key])
    for r in readers.values():
        if r["offset"] + r["microbatches"] * tokens_per_micro + 1 > len(r["loader"].tokens):
            raise SystemExit(f"{r['file']} is too short for {r['microbatches']:,} microbatches from offset {r['offset']:,}")
        r["loader"].reset(r["offset"] + r["before_start"] * tokens_per_micro)

    # Fixed evaluation sets, scored with the reference evaluate().
    en_val_path, en_val_sha = validation_files(args.english_val_dir)
    byte_lengths = token_byte_lengths(args.english_val_dir / "tokenizer.json")
    eval_sets = {
        "italian_dev": args.italian_dir / "dev.bin",
        "english_val": en_val_path,
    }
    targets = args.eval_sequences * args.seq_len
    eval_bytes = {k: eval_target_bytes(p, args.eval_sequences, args.seq_len, byte_lengths)
                  for k, p in eval_sets.items()}
    eval_loaders = {k: MemmapTokenLoader(p, args.micro_batch, args.seq_len, device, args.seed)
                    for k, p in eval_sets.items()}

    args.out_dir.mkdir(parents=True, exist_ok=False)  # atomic: a second launch into the same folder fails here
    if start:  # the snapshot after update S stores step S - 1 (as the trainer counts)
        init_step = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False, mmap=True).get("step")
        if init_step != start - 1:
            raise SystemExit(f"--init-checkpoint was saved after update {init_step + 1 if init_step is not None else '?'}, "
                             f"not after --start-step {start}")
    raw_model, init_sha = load_init_weights(args.init_checkpoint, args, device)
    optimizer = make_optimizer(raw_model, args, device)  # fresh: no state from the checkpoint
    model = compile_training_model(raw_model, args.compile_mode) if args.compile else raw_model
    scaler = torch.amp.GradScaler(device.type, enabled=(dtype == torch.float16))

    schedule = {
        "tokens_per_step": tokens_per_step, "total_steps": total_steps,
        "warmup_steps": warmup_steps, "decay_start_step": stable_end, "decay_steps": decay_steps,
        "total_scheduled_tokens": total_steps * tokens_per_step,
        "italian_tokens": n_italian * tokens_per_micro, "english_tokens": n_english * tokens_per_micro,
        "lr": args.lr, "muon_lr": args.muon_lr, "dtype": str(dtype), "sampled_softmax": "off",
        "start_step": start, "rewarm_steps": rewarm_steps,
    }
    log_metrics(args.out_dir, "start",
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                init_checkpoint_sha256=init_sha, git_revision=git_revision(),
                model_config=asdict(raw_model.cfg), parameters=raw_model.num_parameters(),
                schedule=schedule, italian_metadata=it_meta,
                english_replay=[{k: v for k, v in r.items() if k != "loader"} for r in readers.values()],
                english_replay_cycle=args.english_replay,
                english_val_sha256=en_val_sha, eval_targets=targets, eval_bytes=eval_bytes,
                device=str(device), torch_version=torch.__version__,
                versions={n: package_version(n) for n in ("torch", "numpy", "flash_attn", "liger_kernel")},
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    print(json.dumps(schedule, indent=2))

    counters = {"italian": pre_italian * tokens_per_micro, "english": pre_english * tokens_per_micro}

    def run_eval(step: int) -> float:
        t0 = time.time()
        record = {}
        for name, loader in eval_loaders.items():
            ce = evaluate(raw_model, loader, args.eval_sequences, device, dtype)
            record[name] = {"ce": ce, "perplexity": math.exp(min(ce, 20)),
                            "bits_per_byte": bits_per_byte(ce, targets, eval_bytes[name])}
        log_metrics(args.out_dir, "eval", step=step, tokens=step * tokens_per_step,
                    italian_tokens=counters["italian"], english_tokens=counters["english"],
                    eval_seconds=time.time() - t0, **record)
        print(f"  eval @ step {step}: Italian dev CE {record['italian_dev']['ce']:.4f} | "
              f"English CE {record['english_val']['ce']:.4f}")
        return time.time() - t0

    def snapshot(step: int) -> None:
        path = args.out_dir / "snapshots" / f"tokens_{step * tokens_per_step:011d}.pt"
        path.parent.mkdir(exist_ok=True)
        torch.save({"model": raw_model.state_dict(), "model_config": asdict(raw_model.cfg),
                    "step": step - 1, "schedule": schedule,
                    "init_checkpoint_sha256": init_sha, "weights_only_snapshot": True}, path)
        log_metrics(args.out_dir, "snapshot", step=step, tokens=step * tokens_per_step, path=str(path))

    eval_every = max(1, args.eval_every_tokens // tokens_per_step)
    early_eval_steps = {start + math.ceil(t / tokens_per_step) for t in EARLY_EVAL_TOKENS}  # after the (re)warm start
    snap_every = args.snapshot_every_tokens // tokens_per_step
    snap_steps = {s for s in (warmup_steps, stable_end, start + rewarm_steps if rewarm_steps else 0) if s > start}
    run_eval(start)  # correctness check: must equal the init checkpoint's own numbers

    raw_model.train()
    micro = start * args.grad_accum
    window_loss, window_steps, window_start = 0.0, 0, time.perf_counter()
    lang_sum = {"italian": torch.zeros((), device=device), "english": torch.zeros((), device=device)}
    lang_n = {"italian": 0, "english": 0}
    for step in range(start, total_steps):
        factor = wsd_lr(step, total_steps, stable_end, 1.0, warmup_steps)
        if rewarm_steps:
            factor *= min(1.0, (step - start + 1) / rewarm_steps)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor
        loss_accum = torch.zeros((), device=device)
        for _ in range(args.grad_accum):
            lang = "english" if is_english[micro] else "italian"
            source = (replay[counters["english"] // tokens_per_micro % len(replay)]["loader"]
                      if lang == "english" else it_train)
            counters[lang] += tokens_per_micro
            micro += 1
            x, y = source.next_batch()
            with autocast_context(device, dtype):
                loss = model(x, y) / args.grad_accum
            loss_accum += loss.detach().float()
            lang_sum[lang] += loss.detach().float() * args.grad_accum
            lang_n[lang] += 1
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip,
                                                   error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        window_loss += float(loss_accum)
        window_steps += 1

        done = step + 1
        if done % args.log_interval == 0 or done == total_steps:
            elapsed = time.perf_counter() - window_start
            log_metrics(args.out_dir, "train", step=done, tokens=done * tokens_per_step,
                        italian_tokens=counters["italian"], english_tokens=counters["english"],
                        objective="full_vocabulary_ce_on_training_batches",
                        loss=window_loss / window_steps,
                        **{f"loss_{k}": float(lang_sum[k]) / lang_n[k] if lang_n[k] else None for k in lang_n},
                        lr_factor=factor,
                        adamw_lr=args.lr * factor, muon_lr=args.muon_lr * factor,
                        grad_norm=float(grad_norm),
                        tokens_per_second=window_steps * tokens_per_step / max(elapsed, 1e-9),
                        peak_memory_gib=(torch.cuda.max_memory_allocated() / 2**30
                                         if device.type == "cuda" else None),
                        peak_reserved_gib=(torch.cuda.max_memory_reserved() / 2**30  # result.json asks for both
                                           if device.type == "cuda" else None))
            print(f"step {done}/{total_steps} | loss {window_loss / window_steps:.4f} | lr x{factor:.3f} | "
                  f"it {counters['italian'] / 1e6:.1f}M en {counters['english'] / 1e6:.1f}M")
            window_loss, window_steps, window_start = 0.0, 0, time.perf_counter()
            for k in lang_n:
                lang_sum[k].zero_()
                lang_n[k] = 0
        if done % eval_every == 0 or done in early_eval_steps or done == total_steps:
            window_start += run_eval(done)  # keep eval time out of tokens_per_second
        if (snap_every and done % snap_every == 0 or done in snap_steps) and done < total_steps:  # final.pt covers the end
            t0 = time.perf_counter()
            snapshot(done)
            window_start += time.perf_counter() - t0  # keep snapshot time out of tokens_per_second

    assert counters["italian"] == n_italian * tokens_per_micro
    assert counters["english"] == n_english * tokens_per_micro
    final = args.out_dir / "final.pt"
    save_checkpoint(final, raw_model, optimizer, total_steps - 1,
                    {"italian_train": it_train.state_dict(),
                     **{f"english_{i}": r["loader"].state_dict() for i, r in enumerate(readers.values())}},
                    args, schedule, scaler)
    hours = (time.time() - t_start) / 3600
    log_metrics(args.out_dir, "complete", step=total_steps, tokens=total_steps * tokens_per_step,
                italian_tokens=counters["italian"], english_tokens=counters["english"],
                checkpoint=str(final), checkpoint_sha256=sha256_file(final), wall_clock_hours=hours,
                cost_usd=hours * args.price_per_hour if args.price_per_hour else None)
    print(f"saved {final}")


if __name__ == "__main__":
    main()
