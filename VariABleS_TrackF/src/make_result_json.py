"""Task 55: the course's result metadata (templates/result.json), filled for each final run from the logged files.

Writes VariABleS_TrackF/submission/result.json: a JSON list with one object per final run (M1 and M2, seeds 1337, 1338,
1339). Each object has every key of miniple-challenge_original/templates/result.json, filled only from files in the
repo: results/ (metrics.jsonl, final CE and benchmark JSON, data manifests, statistics, environment records), the
experiment ledger, the proposal's hypotheses and the course's own files. A few keys are added where the template has no
place for a Track F fact ("arm", "generated_by", notes next to some values, and "not_applicable": template fields that
do not apply to Track F, with the reason). The script stops if the files disagree, for example a checkpoint hash that
differs between metrics.jsonl, checkpoints_sha256.txt and the evaluation outputs.

Run from the repo root:  python VariABleS_TrackF/src/make_result_json.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables import EN_TASKS, ledger_rows, row_list  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # VariABleS_TrackF/
REPO = ROOT.parent
TF = "VariABleS_TrackF"
BOX = "/root/miniple-track-f/"  # repo path on the GPU machine, stripped from logged paths
NOT_APPLICABLE = {
    "evaluation.preceding_evaluation": "Tracks B/C only (the scheduled evaluation before a first target crossing).",
    "evaluation.qualifying_evaluation": "Tracks B/C only. Track F starts from M0, whose English CE is already below the "
                                        "target, so there is no first crossing; see evaluation.target_note.",
    "timing.process_to_target_seconds": "Track C only: no time-to-target claim is made.",
    "timing.training_start_to_target_seconds": "Track C only: no time-to-target claim is made.",
    "data.sft_unmasked_response_tokens": "No SFT stage.",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--ledger", type=Path, default=ROOT / "submission/EXPERIMENT_LEDGER.md")
    p.add_argument("--proposal", type=Path, default=ROOT / "submission/PROPOSAL.md")
    p.add_argument("--course", type=Path, default=REPO / "miniple-challenge_original")
    p.add_argument("--out", type=Path, default=ROOT / "submission/result.json")
    return p.parse_args(argv)


def load(path: Path):
    return json.loads(path.read_text())


def events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def one(evs: list[dict], kind: str, path: Path) -> dict:
    found = [e for e in evs if e.get("event") == kind]
    if len(found) != 1:
        raise SystemExit(f"{path}: {len(found)} '{kind}' events, expected 1")
    return found[0]


def utc(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")


def seconds(start_iso: str, end_iso: str) -> float:
    return round((datetime.fromisoformat(end_iso) - datetime.fromisoformat(start_iso)).total_seconds(), 1)


def rel(path: str) -> str:
    return str(path).replace(BOX, "")


def sci(x: float) -> str:
    return f"{x:.1e}".replace("e-0", "e-")


def first_sentence(md: str, label: str) -> str:
    """First sentence of the proposal bullet that starts with **label**."""
    m = re.search(rf"^- \*\*{re.escape(label)}\*\*(.+?)(?=^- |^#|\Z)", md, re.S | re.M)
    if not m:
        raise SystemExit(f"proposal: no bullet '{label}'")
    return " ".join(m.group(1).split()).split(". ")[0].rstrip(".") + "."


def field(text: str, name: str) -> str:
    m = re.search(rf"^\s*{re.escape(name)}\s*:\s*(.+?)\s*$", text, re.M)
    if not m:
        raise SystemExit(f"environment record: no field '{name}'")
    return m.group(1)


def check(cond: bool, what: str) -> None:
    if not cond:
        raise SystemExit(f"check failed: {what}")


def benchmarks(b: dict, b0: dict, wanted: list[tuple[str, str]]) -> dict:
    out = {}
    for task, metric in wanted:
        t, m = b["tasks"][task], b["tasks"][task]["metrics"]
        entry = {"n": t["sample_len"], "reported_metric": metric}
        if "chance" in t:
            entry["chance"] = t["chance"]
        for k in ("acc", "acc_norm"):
            if f"{k},none" in m:
                entry[k], entry[f"{k}_stderr"] = m[f"{k},none"], m[f"{k}_stderr,none"]
        entry["control_M0"] = {metric: b0["tasks"][task]["metrics"][f"{metric},none"]}
        out[task] = entry
    return out


class Context:
    """Every shared input, loaded once."""

    def __init__(self, args):
        res, course = args.results, args.course
        self.res, self.course = res, course
        self.tpl = load(course / "templates/result.json")
        self.stats = load(res / "statistics/ce_stats.json")
        self.meta = load(res / "italian_v1/metadata.json")
        self.slice = load(res / "italian_v1/slice_manifest.json")
        self.replay = load(res / "english_replay_noval_metadata.json")
        self.overlap = load(res / "replay_overlap_noval.json")
        self.order = load(res / "data_order_evidence.json")
        self.seed_check = load(res / "seed_check.json")
        self.labels = load(res / "generations/labels.json")
        self.m0_ce = {k: load(res / f"ce/m0_{k}.json") for k in ("italian_test", "english_all", "english_128_course")}
        self.m0_en, self.m0_it = load(res / "english_benchmarks/m0.json"), load(res / "italian_benchmarks/m0.json")
        self.supplied = load(course / "baselines/50b/evaluation_metadata.json")
        self.unique = int(re.search(r"Unique parameters \| ([\d,]+)", (course / "docs/BASELINE.md").read_text())
                          .group(1).replace(",", ""))
        self.ledger, self.ledger_text = ledger_rows(args.ledger), args.ledger.read_text()
        self.proposal = args.proposal.read_text()
        self.ckpt = {}
        for line in (res / "checkpoints_sha256.txt").read_text().splitlines():
            if line.strip().endswith("/final.pt"):
                digest, path = line.split()
                self.ckpt[path.split("/")[-2]] = digest
        env = res / "env_65121585"
        self.env = {n: (env / f"{n}.txt").read_text() for n in
                    ("nvidia_smi", "nvidia_smi_q", "lscpu", "free", "df", "thread_env", "compile_cache")}
        box = res / "box_65121585"
        self.scripts = {n: (box / f"scripts/{n}.sh").read_text() for n in ("pipeline", "m2")}
        self.dubious = any("dubious ownership" in p.read_text(errors="ignore") for p in (box / "logs").glob("*.log"))
        self.figures = (res / "figures/final").is_dir()
        totals = (re.search(r"Total about \*\*([\d.]+) GPU-hours\*\*", self.ledger_text),
                  re.search(r"total about \*\*([\d.]+) USD\*\*", self.ledger_text))
        check(all(totals), "ledger running totals present")
        self.total_h, self.total_c = (float(t.group(1)) for t in totals)
        self.pilot = events(res / "runs/pilot_lr1x_40m/metrics.jsonl")[0]["args"]
        self.starts = {r: events(res / "runs" / r / "metrics.jsonl")[0] for arm in ("M1", "M2")
                       for r in self.stats["runs"][arm]}
        self.m2_share = self.starts[self.stats["runs"]["M2"][0]]["args"]["english_share"]


def environment(ctx: Context, start: dict) -> dict:
    smi, q = ctx.env["nvidia_smi"], ctx.env["nvidia_smi_q"]
    drv = re.search(r"NVIDIA-SMI (\S+)\s+KMD Version: (\S+)\s+CUDA UMD Version: (\S+)", smi)
    check(drv is not None, "driver line in nvidia_smi.txt")
    check(field(q, "Product Name") == start["gpu"], "GPU in metrics.jsonl = GPU in nvidia_smi_q.txt")
    mem = re.search(r"FB Memory Usage\s*\n\s*Total\s*:\s*(.+)", q).group(1).strip()
    ram = ctx.env["free"].split("Mem:")[1].split()[0]
    swap = ctx.env["free"].split("Swap:")[1].split()[0]
    disk = ctx.env["df"].splitlines()[1].split()
    threads = dict(line.split("=", 1) for line in ctx.env["thread_env"].splitlines()
                   if line.startswith(("OMP_NUM_THREADS=", "TORCHINDUCTOR_COMPILE_THREADS=")))
    changed = re.search(r"nvidia-smi\s+-(pl|lgc|ac|pm|rgc)\b", "".join(ctx.scripts.values()))
    v = start["versions"]
    return {
        "gpu_model_and_uuid": f"{field(q, 'Product Name')} ({field(q, 'GPU UUID')}), {mem}; Vast.ai instance 65121585",
        "gpu_power_clock_policy": f"power limit {field(q, 'Current Power Limit')} (default {field(q, 'Default Power Limit')}), "
                                  f"persistence mode {field(q, 'Persistence Mode').lower()}, compute mode "
                                  f"{field(q, 'Compute Mode')}, application clocks {field(q, 'Applications Clocks Setting').lower()}"
                                  + ("" if changed else "; we changed no GPU setting (no nvidia-smi power or clock command "
                                     "in results/box_65121585/scripts/)"),
        "driver_cuda_pytorch": f"driver {drv.group(2)}, CUDA {drv.group(3)} (host); PyTorch {v['torch']}; FlashAttention "
                               f"{v['flash_attn']}, Liger {v['liger_kernel']}",
        "package_versions_file": f"{TF}/results/env_65121585/pip_freeze.txt",
        "cpu_ram_storage": f"{field(ctx.env['lscpu'], 'Model name')}, {field(ctx.env['lscpu'], 'CPU(s)')} CPUs; {ram} GiB RAM "
                           f"({swap} GiB swap); {disk[1]} disk ({disk[0]}); records in {TF}/results/env_65121585/",
        "compile_and_thread_settings": f"torch.compile, mode {start['args']['compile_mode']}; "
                                       + ", ".join(f"{k}={v}" for k, v in sorted(threads.items())),
    }


def build(ctx: Context, arm: str, run: str) -> dict:
    res, stats, meta = ctx.res, ctx.stats, ctx.meta
    path = res / "runs" / run / "metrics.jsonl"
    evs = events(path)
    start, done = one(evs, "start", path), one(evs, "complete", path)
    a, sch, cfg = start["args"], start["schedule"], start["model_config"]
    seed, i = a["seed"], stats["seeds"].index(a["seed"])
    sha = done["checkpoint_sha256"]
    ce = {k: load(res / f"ce/{run}_{k}.json") for k in ("italian_test", "english_all", "english_128_course")}
    en_b, it_b = load(res / f"english_benchmarks/{run}.json"), load(res / f"italian_benchmarks/{run}.json")
    m0_sha = ctx.m0_ce["english_128_course"]["checkpoint_sha256"]

    # --- cross-checks ------------------------------------------------------------------------------------------------
    check(sha == ctx.ckpt.get(run), f"{run}: checkpoint hash in checkpoints_sha256.txt")
    for name, d in [*ce.items(), ("English benchmarks", en_b), ("Italian benchmarks", it_b)]:
        check(d["checkpoint_sha256"] == sha, f"{run}: {name} evaluated the final checkpoint")
    check(start["init_checkpoint_sha256"] == m0_sha == ctx.supplied["checkpoint_sha256"], f"{run}: starts from M0")
    check(ctx.m0_ce["english_128_course"]["training_tokens"] == ctx.supplied["training_tokens"], "M0's inherited tokens")
    check(start["parameters"] == ctx.unique, f"{run}: trainable parameters = the course's unique count")
    check(a["compile"] and done["step"] == sch["total_steps"], f"{run}: compiled, all updates done")
    check(en_b["limit"] is None and it_b["limit"] is None and en_b["truncated_requests"] == 0
          and it_b["truncated_requests"] == 0, f"{run}: full benchmark sets, nothing truncated")
    run_rows = [k for k, row in ctx.ledger.items() if sha[:12] in " ".join(row.values())]
    check(len(run_rows) == 1, f"{run}: exactly one ledger row holds its checkpoint")
    row = ctx.ledger[run_rows[0]]
    script = ctx.scripts["m2" if a["english_share"] else "pipeline"]
    at = script.index(f"--out-dir $RUNS/{arm.lower()}_s$s")
    block = script[script.rindex("continue_pretraining.py", 0, at):script.index(">", at)]
    flags = sorted(set(re.findall(r"--[a-z][a-z-]*", block)))

    # --- command, reconstructed from the logged arguments --------------------------------------------------------------
    threads = dict(line.split("=", 1) for line in ctx.env["thread_env"].splitlines()
                   if line.startswith(("OMP_NUM_THREADS=", "TORCHINDUCTOR_COMPILE_THREADS=")))
    cmd = [f"{k}={v}" for k, v in sorted(threads.items())] + [
        "python", f"{TF}/src/continue_pretraining.py", "--init-checkpoint", rel(a["init_checkpoint"]),
        "--italian-dir", rel(a["italian_dir"]), "--out-dir", rel(a["out_dir"]), "--seed", str(seed),
        "--total-tokens", str(a["total_tokens"]), "--warmup-tokens", str(a["warmup_tokens"]),
        "--decay-tokens", str(a["decay_tokens"]), "--lr", sci(a["lr"]), "--muon-lr", sci(a["muon_lr"]),
        "--eval-every-tokens", str(a["eval_every_tokens"]), "--compile", "--price-per-hour", str(a["price_per_hour"])]
    if a["english_share"]:
        cmd += ["--english-share", str(a["english_share"])]
        for f in a["english_replay"]:
            cmd += ["--english-replay", rel(f)]
    check(sorted({c for c in cmd if c.startswith("--")}) == flags,
          f"{run}: rebuilt command uses the same flags as the GPU machine's script")

    # --- data --------------------------------------------------------------------------------------------------------
    it_tok, en_tok = done["italian_tokens"], done["english_tokens"]
    check(done["tokens"] == it_tok + en_tok == sch["total_scheduled_tokens"], f"{run}: token counters add up")
    mb_tok = a["micro_batch"] * a["seq_len"]
    reads = {Path(x["file"]).name: x["microbatches"] * mb_tok for x in start["english_replay"]}
    check(sum(reads.values()) == en_tok, f"{run}: English micro-batches × tokens = English tokens")
    files = {Path(f["output"]["file"]).name: f for f in ctx.replay["files"]}
    check(all(reads[n] <= files[n]["output_tokens"] for n in reads), f"{run}: no replay file is read twice")
    check(it_tok <= meta["files"]["train.bin"], f"{run}: no Italian token is read twice")
    it_meta = start["italian_metadata"]
    shuffle = it_meta.get("train_shuffle")
    check(all(it_meta["sha256"][f] == meta["sha256"][f] for f in ("dev.bin", "test.bin")), f"{run}: Italian dev/test")
    check(shuffle is None and it_meta["sha256"]["train.bin"] == meta["sha256"]["train.bin"]
          or shuffle is not None and shuffle["from_train_sha256"] == meta["sha256"]["train.bin"],
          f"{run}: Italian training file comes from metadata.json's train.bin")
    proc, src, sl = meta["processing"], meta["source"], ctx.slice
    shuffle_cmd = f"shuffle_italian_train.py --italian-dir $D/italian_v1 --seed $s"
    check(shuffle_cmd in ctx.scripts["pipeline"], "the seed copies were made with shuffle_italian_train.py")
    italian = {
        "name": "FineWeb-2, Italian (ita_Latn)", "dataset": src["dataset"], "config": sl["config"], "split": sl["split"],
        "revision": src["revision"], "license": "ODC-By 1.0",
        "selection": f"the first {sl['row_groups_requested']} of {sl['row_groups_total']:,} (file, row group) pairs of a "
                     f"seed-{sl['seed']} permutation, files sorted by path; {proc['rows_read']:,} documents",
        "processing": {k: proc[k] for k in ("dedup_key", "exact_duplicates_removed", "empty_removed", "filters", "split",
                                            "seed")},
        "files": {s: {"tokens": meta["files"][f"{s}.bin"], "documents": meta["documents"][s], "sha256": meta["sha256"][f"{s}.bin"]}
                  for s in ("train", "dev", "test")},
        "training_order_this_run": {"seed": seed, "train_sha256": it_meta["sha256"]["train.bin"],
                                    "method": shuffle["method"] if shuffle else "the build's own order (a seed-1337 shuffle)"},
        "built_with": ["python " + " ".join(sl["command"][1:]), "python " + " ".join(meta["command"][1:])]
                      + ([f"python {TF}/src/shuffle_italian_train.py --italian-dir {TF}/data/italian_v1 --seed {seed}"]
                         if shuffle else []),
        "manifests": [f"{TF}/results/italian_v1/slice_manifest.json", f"{TF}/results/italian_v1/metadata.json"],
    }
    upstream = re.findall(r"`(openbmb/Ultra-FineWeb(?:-L3)?)` \(revision `([0-9a-f]{40})`\)", ctx.proposal)
    check(len(upstream) == 2, "proposal names the two Ultra-FineWeb revisions")
    english = None if not en_tok else {
        "name": "MiniPLE 3B English corpus (course release data-3b-v1), cooldown files",
        "upstream": [{"dataset": d, "revision": r} for d, r in upstream],
        "files": [{"source": Path(f["source"]["file"]).name, "source_sha256": f["source"]["sha256"],
                   "cleaned_file": n, "cleaned_sha256": f["output"]["sha256"], "cleaned_tokens": f["output_tokens"],
                   "dropped_documents": f["dropped_exact_documents"] + f["dropped_near_documents"],
                   "tokens_read_this_run": reads[n]} for n, f in files.items()],
        "selection": "each file read in order from its start, the same slice for every seed; English micro-batches cycle "
                     + ", ".join(Path(f).name for f in start["english_replay_cycle"]),
        "processing": ctx.replay["rule"],
        "overlap_with_validation": {k: ctx.overlap["total"][k] for k in
                                    ("exact_shared_val_documents", "near_shared_val_documents", "scored_targets_in_shared_runs")},
        "built_with": "src/build_clean_replay.py, exact command in ledger row 17; rebuilt on the GPU machine with matching "
                      "SHA256s (row 24)",
        "manifests": [f"{TF}/results/english_replay_noval_metadata.json", f"{TF}/results/replay_overlap_noval.json"],
    }
    val = ctx.overlap["val"]
    check(val["sha256"] == start["english_val_sha256"] == ce["english_all"]["data_sha256"], f"{run}: English validation")
    validation = {"name": "course frozen English validation set", "file": val["file"], "tokens": val["tokens"],
                  "documents": val["documents"], "sha256": val["sha256"]}
    mixture = {"italian": it_tok, "english_replay": en_tok}
    if en_tok:
        mixture["english_replay_by_file"] = reads
    data = {
        "manifest": italian["manifests"] + (english["manifests"] if en_tok else []),
        "tokenizer_sha256": meta["tokenizer_sha256"],
        "validation_sha256": val["sha256"],
        "sources_and_revisions": [italian] + ([english] if en_tok else []) + [validation],
        "mixture_by_token_count": mixture,
        "nonpadding_token_exposures": done["tokens"],
        "replayed_tokens": {"english_replay_data": en_tok, "repeated_within_run": 0, "repeated_after_restart": 0},
        "auxiliary_prediction_events": 0,
        "sft_unmasked_response_tokens": None,
        "note": "Packed documents with one <|bos|> each and no padding, so every input position is one next-token target. "
                "replayed_tokens: English replay data read once; no token was read twice (checked against the file "
                "lengths) and no run was restarted.",
    }

    # --- training ------------------------------------------------------------------------------------------------------
    factor = a["lr"] / ctx.pilot["lr"]
    check(abs(a["muon_lr"] / ctx.pilot["muon_lr"] - factor) < 1e-9, "both learning rates scaled by the same factor")
    c128 = ce["english_128_course"]
    training = {
        "effective_batch_tokens": sch["tokens_per_step"],
        "context_length": a["seq_len"],
        "optimizer_and_schedule": (
            f"New optimizer state (weights-only load of M0). Muon for hidden matrices (peak lr {sci(a['muon_lr'])}, momentum "
            f"{a['muon_momentum']}, {a['muon_ns_steps']} Newton–Schulz steps) and AdamW for embeddings and norms (peak lr "
            f"{sci(a['lr'])}, betas {a['beta1']} and {a['beta2']}); weight decay {a['weight_decay']}; gradient clipping "
            f"{a['grad_clip']}. Learning rates {factor:.1f}× the original ones, chosen in the pilots (ledger rows 12–14). "
            f"Warmup-stable-decay: linear warmup over {sch['warmup_steps']} updates ({a['warmup_tokens']:,} tokens), "
            f"constant until update {sch['decay_start_step']:,}, linear decay to zero over {sch['decay_steps']} updates "
            f"({a['decay_tokens']:,} tokens); {sch['total_steps']:,} updates of {a['micro_batch']} × {a['grad_accum']} × "
            f"{a['seq_len']:,} tokens."),
        "precision": f"{sch['dtype'].replace('torch.', '')}; attention backend '{a['attn']}' and loss backend "
                     f"'{a['loss_backend']}', chosen by the course model code (FlashAttention {start['versions']['flash_attn']} "
                     f"and Liger {start['versions']['liger_kernel']} installed; the course evaluator on this machine reports "
                     f"'{c128['attention_backend']}' and '{c128['loss_backend']}')",
        "eval_grid_tokens": a["eval_every_tokens"],
        "all_attempts_gpu_hours": ctx.total_h,
        "note": f"In-run evaluation every {a['eval_every_tokens']:,} tokens; the course's 40,960,000-token grid is a multiple, "
                f"so every course grid point was evaluated. all_attempts_gpu_hours: rented GPU time of the whole project from "
                f"the ledger's running totals (approximate; about {ctx.total_c} USD, storage not included), every attempt "
                "in REPORT.md table T5.",
    }
    check(40960000 % a["eval_every_tokens"] == 0, "the course grid is a multiple of our evaluation interval")

    # --- evaluation ----------------------------------------------------------------------------------------------------
    target = ctx.tpl["evaluation"]["target_ce"]
    check(target == stats["reference_3b"], "target CE = the course 3B reference in ce_stats.json")
    evals = [e for e in evs if e.get("event") == "eval"]
    positions = [e["tokens"] for e in evals]
    curve = [(e["tokens"], e["english_val"]["ce"]) for e in evals]
    final = c128["loss"]
    check(abs(curve[-1][1] - final) < 1e-6 and positions[-1] == done["tokens"], f"{run}: last in-run point = final checkpoint")
    above = [t for t, c in curve if c > target]
    peak_t, peak_c = max(curve, key=lambda x: x[1])
    per_seq = ce["english_all"]["per_sequence_ce"][:c128["sequences"]]
    se128 = statistics.stdev(per_seq) / math.sqrt(len(per_seq))
    m0_128 = ctx.m0_ce["english_128_course"]["loss"]
    reached = final <= target
    target_note = (
        f"Track F reading: whether the final checkpoint's English CE on the course protocol is at or below the course "
        f"3B model's, i.e. English retention against that reference. Not a B/C crossing claim: training starts from M0 "
        f"at {m0_128:.4f}, already below the target. In-run English CE (same {c128['sequences']} sequences) "
        + (f"rose above the target at {above[0]:,} tokens, " if above else "stayed at or below the target, ")
        + f"peaked at {peak_c:.3f} ({peak_t:,} tokens) and ended at {final:.4f}"
        + (f". The margin, {target - final:.4f}, is far smaller than the {se128:.3f} standard error of a "
           f"{c128['sequences']}-sequence mean, and we did not evaluate the 3B model ourselves, so no paired comparison "
           "is possible: read it as level with the 3B model, not better." if reached else ", above it."))
    d = stats["differences"]

    def diff(metric: str, contrast: str) -> dict:
        x = d[metric][contrast]["per_seed"][i]
        return {"mean": x["mean"], "paired_se": x["se"]}

    def ce_entry(kind: str, name: str) -> dict:
        x, x0 = ce[kind], ctx.m0_ce[kind]
        e = {"name": name, "file": f"{TF}/results/ce/{run}_{kind}.json", "data_sha256": x["data_sha256"],
             "sequences": x["sequences"], "tokens_scored": x["tokens_scored"], "ce": x["ce"], "ce_se": x["ce_se"],
             "perplexity": x["perplexity"], "bits_per_byte": x["bits_per_byte"],
             "control_M0": {"ce": x0["ce"], "bits_per_byte": x0["bits_per_byte"]},
             "difference_vs_M0": diff(kind, f"{arm}-M0")}
        if arm == "M2":
            e["difference_vs_M1_same_seed"] = diff(kind, "M2-M1")
        return e

    it_tasks = [(t, it_b["tasks"][t]["primary_metric"]) for t in it_b["tasks"]]
    labels = {x["prompt_id"]: x["label"] for x in ctx.labels["items"] if x["run"] == run}
    criteria = {"file": f"{TF}/results/statistics/ce_scorecard.md",
                "overall_hypothesis_supported": stats["overall_hypothesis"]["supported"]}
    if arm == "M2":
        criteria["replay_hypothesis_supported"] = stats["replay_hypothesis"]["supported"]
    curves = {"name": "Training curves", "file": f"{TF}/results/runs/{run}/metrics.jsonl",
              "content": "Italian dev and English validation CE at every evaluation position; training loss split by "
                         "language (loss_italian, loss_english)"}
    if ctx.figures:
        curves["figures"] = f"{TF}/results/figures/final/"
    test_row = next(r for r in ctx.ledger.values() if "test.bin" in r["Exact command"] and "Final evaluation" in r["What was run"])
    evaluation = {
        "final_ce": final,
        "final_ce_note": f"course scripts/evaluate_loss.py on the final checkpoint: full vocabulary, the first "
                         f"{c128['sequences']} × {c128['sequence_length']:,} targets of val_l2.bin, batch {c128['batch_size']}, "
                         f"{c128['dtype'].replace('torch.', '')}. Track F's primary metric, Italian test CE, is in "
                         "task_specific_outputs.",
        "target_ce": target,
        "target_reached": reached,
        "target_note": target_note,
        "preceding_evaluation": None,
        "qualifying_evaluation": None,
        "actual_evaluation_token_positions": positions,
        "checkpoint_sha256": sha,
        "benchmark_outputs": [{
            "suite": "course zero-shot four-task suite, full sets, no --limit",
            "file": f"{TF}/results/english_benchmarks/{run}.json",
            "evaluator": f"{en_b['course_evaluator']} ({en_b['course_evaluator_scoring']})",
            "harness_commit": en_b["harness_commit"], "dataset_revisions": en_b["dataset_revisions"],
            "batch_size": en_b["batch_size"], "truncated_requests": en_b["truncated_requests"],
            "tasks": benchmarks(en_b, ctx.m0_en, [(t, m) for t, _, m, _ in EN_TASKS])}],
        "task_specific_outputs": [
            ce_entry("italian_test", "Italian test CE (Track F's primary metric)"),
            ce_entry("english_all", f"English CE on all {ce['english_all']['sequences']:,} validation sequences (retention)"),
            {"name": "Italian benchmarks (task 32): MultiBLiMP-ita, ITA-Bench HellaSwag-ita and PIQA-ita, Evalita FAQ "
                     "prompts 1, 2, 5, 6", "file": f"{TF}/results/italian_benchmarks/{run}.json",
             "harness_commit": it_b["harness_commit"], "ita_bench_commit": it_b["ita_bench_commit"],
             "dataset_revisions": it_b["dataset_revisions"], "batch_size": it_b["batch_size"],
             "truncated_requests": it_b["truncated_requests"], "tasks": benchmarks(it_b, ctx.m0_it, it_tasks)},
            {"name": "Generated samples (task 49)", "file": f"{TF}/results/generations/{run}.json",
             "settings": f"{TF}/src/prompts.json (frozen)", "labels_file": f"{TF}/results/generations/labels.json",
             "labels": labels},
            {"name": "Success criteria (arm level, task 67)", **criteria},
            curves,
        ],
        "test_set_status": (
            f"Italian test split ({meta['documents']['test']:,} documents, {ce['italian_test']['sequences']:,} sequences "
            f"scored) evaluated once, for every model together after training (ledger row {test_row['#']}, "
            f"{test_row['Date']}: {test_row['Decision']}). English: the course's public validation set, a development "
            f"measurement; its first {c128['sequences']} sequences also guided the learning-rate choice, and the "
            f"robustness check uses the other {stats['sequences']['english_robustness']:,}. No instructor-held-out test "
            "set was used."),
    }

    # --- timing ----------------------------------------------------------------------------------------------------------
    t_end = done["time_unix"]
    t0 = t_end - done["wall_clock_hours"] * 3600
    trains = [e for e in evs if e.get("event") == "train"]
    timing = {
        "definition": "Wall-clock time from the start of the trainer's main() (after Python imports) to the saved final "
                      "checkpoint: wall_clock_hours in metrics.jsonl (time.time()). It includes data and model setup, "
                      "torch.compile, every update, the in-run evaluations and snapshot saves. Track F makes no "
                      "time-to-target claim.",
        "process_to_target_seconds": None,
        "training_start_to_target_seconds": None,
        "compile_cache_policy": ctx.env["compile_cache"].strip().removeprefix("compile cache: ")
                                + "; training runs on this machine, in order: seed check, M1 seeds 1337–1339, M2 seeds "
                                  "1337–1339 (ledger rows 20–27)",
        "segments_and_interruptions": [{"segment": 1, "updates": [0, done["step"]], "start_utc": utc(t0),
                                        "end_utc": utc(t_end), "wall_clock_seconds": round(done["wall_clock_hours"] * 3600, 1),
                                        "restarts": 0}],
        "preprocessing_seconds": {
            "italian_slice_download_laptop": seconds(sl["started_utc"], sl["finished_utc"]),
            "italian_build_gpu_machine_cpu": seconds(it_meta["started_utc"], it_meta["finished_utc"]),
            "note": f"CPU only. The slice was first downloaded on a laptop ({sl['started_utc'][:10]}, slice_manifest.json) "
                    f"and downloaded again on the GPU machine before this build ({it_meta['started_utc'][:10]}; that "
                    "download is not timed on its own, ledger row 18). The seed copies, the cleaned English replay files "
                    "and the overlap checks are in ledger rows 17, 18 and 24.",
        },
        "peak_allocated_gib": max(e["peak_memory_gib"] for e in trains),
        "peak_reserved_gib": max(e["peak_reserved_gib"] for e in trains),
    }

    # --- checks and limitations --------------------------------------------------------------------------------------------
    step0 = next(e for e in evals if e["step"] == 0)["english_val"]["ce"]
    check(abs(step0 - m0_128) < 1e-9, f"{run}: step-0 evaluation equals M0")
    eval_ce_128 = stats["means"][arm]["english_128_course"]["eval_ce_first_128"][i]
    same_seed = [r for r, s in ctx.starts.items() if s["args"]["seed"] == seed]
    check(len({ctx.starts[r]["italian_metadata"]["sha256"]["train.bin"] for r in same_seed}) == 1 and len(same_seed) == 2,
          f"seed {seed}: M1 and M2 read the same Italian training file")
    key = next(k for k in ctx.order[str(seed)] if k.startswith("sha256_first_"))
    n_shared = int(key.split("_")[2])
    check(n_shared == stats_runs_tokens(ctx, "M2"), "data_order_evidence.json hashes the tokens M2 reads")
    checks = [
        {"check": "Supplied checkpoint reproduced", "result": f"course evaluator on M0: {m0_128:.6f} vs supplied "
                  f"{ctx.supplied['final_validation']['loss']:.6f} (difference "
                  f"{abs(m0_128 - ctx.supplied['final_validation']['loss']):.5f}, tolerance 0.001)",
         "evidence": f"{TF}/results/ce/m0_english_128_course.json; miniple-challenge_original/baselines/50b/"
                     "evaluation_metadata.json; ledger rows 7 and 31"},
        {"check": "Weights-only load", "result": f"this run's step-0 English CE {step0:.9f} equals M0's {m0_128:.9f}",
         "evidence": f"{TF}/results/runs/{run}/metrics.jsonl (step 0)"},
        {"check": "Per-sequence scorer", "result": f"eval_ce.py on the first 128 English sequences {eval_ce_128:.4f} vs the "
                  f"course evaluator {final:.4f} (difference {abs(eval_ce_128 - final):.4f})",
         "evidence": f"{TF}/results/statistics/ce_stats.json"},
        {"check": "Seed changes the run", "result": f"over updates {ctx.seed_check['steps'][0]}–{ctx.seed_check['steps'][-1]} the "
                  f"largest training-loss difference is {ctx.seed_check['same_data_max_abs_diff']:.4f} with the same data "
                  f"(GPU non-determinism) and {ctx.seed_check['shuffled_max_abs_diff']:.4f} with the seed's own order",
         "evidence": f"{TF}/results/seed_check.json; ledger row 20"},
        {"check": "Italian splits", "result": f"no shared document id or text between splits: "
                  f"{it_meta['checks']['no_shared_ids_or_text_between_splits']}; special tokens inside documents: "
                  f"{it_meta['checks']['special_tokens_inside_documents']}",
         "evidence": f"{TF}/results/runs/{run}/metrics.jsonl (start event: metadata of the Italian build this run read); "
                     f"{TF}/results/italian_v1/metadata.json"},
        {"check": "Paired Italian stream", "result": f"M1 and M2 with seed {seed} read the same training file "
                  f"({it_meta['sha256']['train.bin'][:12]}…); its first {n_shared:,} tokens, the part M2 reads, have "
                  f"SHA256 {ctx.order[str(seed)][key][:12]}…",
         "evidence": f"{TF}/results/data_order_evidence.json; metrics.jsonl start events"},
        {"check": "Checkpoint identity", "result": "the same SHA256 in metrics.jsonl, checkpoints_sha256.txt and every "
                  "evaluation output", "evidence": f"{TF}/results/checkpoints_sha256.txt"},
    ]
    if arm == "M2":
        checks.append({"check": "Replay data kept away from the validation set",
                       "result": ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in english["overlap_with_validation"].items()),
                       "evidence": f"{TF}/results/replay_overlap_noval.json; ledger rows 16, 17, 24"})
    site = it_meta["checks"]["share_of_docs_whose_site_is_in_train"]
    limitations = [
        f"One peak learning rate ({factor:.1f}× the original, chosen on 40M-token pilots) and one replay share "
        f"({ctx.m2_share:.0%}); the conclusions hold at this setting only.",
        f"M2 reads {stats_runs_tokens(ctx, 'M1') - stats_runs_tokens(ctx, 'M2'):,} fewer Italian tokens than M1: the design "
        "cannot separate the effect of the English data from lighter Italian training (PROPOSAL.md).",
        f"{len(stats['seeds'])} seeds per arm: a rough spread only. The seed sets the Italian document order; the English "
        "replay slice is the same for every seed.",
        "English results are on the course's public validation set (development measurement); see test_set_status.",
        "The Italian benchmarks are mostly translations of English tasks; Evalita FAQ stays near chance for every model.",
        f"{site['dev']:.0%} of the Italian dev documents and {site['test']:.0%} of the test documents come from a website "
        "that also appears in train (whole documents are never shared).",
        f"GPU-hours and cost are estimates from hourly rates and rented time (about {ctx.total_h} GPU-hours, "
        f"{ctx.total_c} USD), not read from the billing page; storage not included.",
    ]

    revision = row["Code commit"].replace("`", "")
    unknown = start["git_revision"] == "unknown"
    return {
        "schema_version": ctx.tpl["schema_version"],
        "status": "complete",
        "generated_by": f"{TF}/src/make_result_json.py (task 55), from the files named in each field",
        "track": "F, build an Italian model: starting condition 1, continued pretraining of the supplied 50B English checkpoint",
        "arm": f"{arm}: " + ("Italian only" if arm == "M1" else f"{a['english_share']:.0%} English replay"),
        "run_name": run,
        "hypothesis": first_sentence(ctx.proposal, "Overall hypothesis:" if arm == "M1"
                                     else "Tested hypothesis (replay at a fixed budget):")
                      + " (PROPOSAL.md; success criteria and thresholds fixed there before the runs.)",
        "code_revision_or_patch": f"{revision} (ledger row {run_rows[0]})"
                                  + ("; metrics.jsonl logs the revision as 'unknown' because git refused to read the copy "
                                     "on the GPU machine ('detected dubious ownership' in VariABleS_TrackF/results/box_65121585/logs/)"
                                     if unknown and ctx.dubious else ""),
        "command": " ".join(cmd),
        "seed": seed,
        "starting_condition": f"weights of the supplied 50B checkpoint ({Path(a['init_checkpoint']).name}) loaded into a new "
                              "training stage: new optimizer state, learning-rate schedule and data order (no --resume)",
        "base_checkpoint_sha256": m0_sha,
        "inherited_training_tokens": ctx.m0_ce["english_128_course"]["training_tokens"],
        "parameters": {
            "unique_total_during_training": start["parameters"],
            "trainable": start["parameters"],
            "active_per_token": start["parameters"] - cfg["vocab_size"] * cfg["n_layers"] * cfg["ple_dim"]
                                + cfg["n_layers"] * cfg["ple_dim"],
            "auxiliary": 0,
            "deployed": start["parameters"],
            "note": f"The course architecture, unchanged; every parameter is trained (metrics.jsonl counts parameters with "
                    f"requires_grad, {start['parameters']:,}, the course's unique count). Active per token: the PLE table "
                    f"({cfg['vocab_size']:,} × {cfg['n_layers'] * cfg['ple_dim']:,} = "
                    f"{cfg['vocab_size'] * cfg['n_layers'] * cfg['ple_dim']:,}, model.py ple_embedding) is a lookup, so "
                    f"a token uses one row of {cfg['n_layers'] * cfg['ple_dim']:,}; the token embedding counts in full "
                    f"because it is also the tied output head. No auxiliary heads; the {cfg['n_heads'] * cfg['n_layers']} "
                    "attention-sink scalars are part of the total.",
        },
        "data": data,
        "training": training,
        "evaluation": evaluation,
        "timing": timing,
        "environment": environment(ctx, start),
        "correctness_checks": checks,
        "limitations": limitations,
        "not_applicable": NOT_APPLICABLE,
    }


def stats_runs_tokens(ctx: Context, arm: str) -> int:
    run = ctx.stats["runs"][arm][0]
    return one(events(ctx.res / "runs" / run / "metrics.jsonl"), "complete", ctx.res)["italian_tokens"]


def missing_keys(template: dict, obj: dict, prefix: str = "") -> list[str]:
    out = []
    for k, v in template.items():
        if k not in obj:
            out.append(prefix + k)
        elif isinstance(v, dict):
            out += missing_keys(v, obj[k], f"{prefix}{k}.")
    return out


def main(argv=None):
    args = parse_args(argv)
    ctx = Context(args)
    runs = [(arm, run) for arm in ("M1", "M2") for run in ctx.stats["runs"][arm]]
    out = [build(ctx, arm, run) for arm, run in runs]
    for obj in out:
        missing = missing_keys(ctx.tpl, obj)
        if missing:
            raise SystemExit(f"{obj['run_name']}: template keys missing: {missing}")
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {len(out)} runs ({', '.join(r for _, r in runs)})")


if __name__ == "__main__":
    main()
