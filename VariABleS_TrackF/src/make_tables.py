"""Task 52: results tables for the report, built only from the logged result files.

Reads results/statistics/ce_stats.json (task 67), results/runs/<run>/metrics.jsonl (settings, tokens, GPU-hours, cost,
checkpoint hashes), results/english_benchmarks/<run>.json, results/italian_benchmarks/<run>.json,
results/generations/labels.json (task 49), the data manifests (results/italian_v1/metadata.json,
results/english_replay_noval_metadata.json, results/data_order_evidence.json), results/checkpoints_sha256.txt and the
experiment ledger (submission/EXPERIMENT_LEDGER.md). Writes results/tables/<name>.md and, with --update-report,
replaces each block between <!-- table:<name> --> and <!-- /table:<name> --> in submission/REPORT.md.

Blocks: T1 (main results), criteria (success criteria), english_benchmarks, italian_benchmarks, evalita_faq,
T2 (setup and lineage), T4 (errors), T5 (run ledger summary). T3 is measured by tokenizer_stats.py. Also writes
results/tables/generations_appendix.md (every generation with its label), which is linked from T4, not copied.

M1 and M2 values are the mean of their three seeds, with the range across seeds in brackets. Benchmark ± values are
2 standard errors of one run (from lm-eval); CE ± values are 2 paired standard errors (task 67). The script stops if
the files disagree: a checkpoint hash in metrics.jsonl that differs from checkpoints_sha256.txt, final runs with
different settings, a training run that was restarted, or ledger GPU-hours that differ from metrics.jsonl.

Run from the repo root:  python VariABleS_TrackF/src/make_tables.py --update-report
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EN_TASKS = [("hellaswag", "HellaSwag", "acc_norm", 25), ("piqa", "PIQA", "acc", 50),
            ("arc_easy", "ARC-Easy", "acc", 25), ("arc_challenge", "ARC-Challenge", "acc_norm", 25)]
IT_TASKS = [("multiblimp_ita", "MultiBLiMP-ita"), ("itabench_hellaswag_it-it", "ITA-Bench HellaSwag-ita"),
            ("itabench_piqa_it-it", "ITA-Bench PIQA-ita")]
FAQ = [f"evalita-mp_faq_prompt-{p}" for p in (1, 2, 5, 6)]
LABELS = [("none", "none"), ("invented_facts", "invented facts"), ("repetition", "repetition"), ("off_topic", "off topic"),
          ("grammar", "grammar"), ("english_words", "English words")]
EXAMPLES = [  # (prompt id, run, why it is shown, words quoted); the text itself is read from results/generations/
    ("it_science", "m0", "M0 cannot continue in Italian and falls back to English", 24),
    ("en_story", "m1_s1338", "M1 forgets English: an English story switches to Italian", 36),
    ("en_course", "m1_s1337", "M1's English loops", 40),
    ("it_recipe", "m1_s1339", "fluent Italian, invented facts: a sweet carbonara", 26),
    ("en_story", "m2_s1339", "M2's English stays fluent and on topic", 26),
]
# Settings that must be identical in the six final runs (T2 reports them once).
SETTINGS = ("micro_batch", "grad_accum", "seq_len", "total_tokens", "lr", "muon_lr", "muon_momentum", "muon_ns_steps",
            "weight_decay", "beta1", "beta2", "grad_clip", "warmup_tokens", "decay_tokens", "eval_every_tokens",
            "eval_sequences", "compile", "compile_mode", "dtype", "price_per_hour")
M0_LEDGER = ("6", "7")  # ledger rows where the supplied checkpoint was downloaded, verified and its English CE reproduced
COMPUTE = [  # T5: (what was run, ledger rows, run directories under results/runs/ whose metrics.jsonl log the hours)
    ("**M1**, Italian only (3 seeds)", ("21", "22", "23"), ("m1_s1337", "m1_s1338", "m1_s1339")),
    ("**M2**, 20% English replay (3 seeds)", ("25", "26", "27"), ("m2_s1337", "m2_s1338", "m2_s1339")),
    ("Development runs: smoke run at the original learning rate; learning-rate pilots 1×, 0.3× and 0.1×; seed check",
     ("11", "12", "13", "14", "20"), ("smoke_10m", "pilot_lr1x_40m", "pilot_lr0p3x_40m", "pilot_lr0p1x_40m",
                                      "seedcheck_1337", "seedcheck_1338_same", "seedcheck_1338_shuffled")),
    ("Failed attempts: smoke run without `--compile` (out of memory at the first update); first Italian benchmark run "
     "(two configuration errors, fixed and run again)", ("10", "29"), ()),
    ("Evaluations: M0 checks and benchmarks; benchmarks and generations of every final model; final evaluation (test "
     "set, once); benchmarks on training snapshots", ("7", "15", "19", "28", "30", "31", "32"), ()),
    ("Setup and data preparation on the GPU machines: installs, checkpoint download, data rebuilds, cleaned replay "
     "files; one instance rented and stopped unused", ("0a", "6", "8", "9", "18", "24"), ()),
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--report", type=Path, default=ROOT / "submission/REPORT.md")
    p.add_argument("--ledger", type=Path, default=ROOT / "submission/EXPERIMENT_LEDGER.md")
    p.add_argument("--update-report", action="store_true")
    return p.parse_args(argv)


def mean(xs):
    return sum(xs) / len(xs)


def rng(xs, fmt):
    return f"[{fmt.format(min(xs))}–{fmt.format(max(xs))}]"


def events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def complete_event(path: Path) -> dict:
    done = [e for e in events(path) if e.get("event") == "complete"]
    if not done:
        raise SystemExit(f"{path} has no 'complete' event")
    return done[-1]


def start_event(path: Path) -> dict:
    """The run's start event; a second one would mean the run was restarted, which the tables do not handle."""
    starts = [e for e in events(path) if e.get("event") == "start"]
    if len(starts) != 1:
        raise SystemExit(f"{path} has {len(starts)} 'start' events, expected 1")
    return starts[0]


def short(sha: str) -> str:
    return f"`{sha[:12]}…`"


def ledger_rows(path: Path) -> dict[str, dict]:
    """Rows of the ledger's run table, keyed by the '#' column ('0a', '1', ...). Cells may contain escaped pipes."""
    rows, header = {}, None
    for line in path.read_text().splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.rstrip())[1:-1]]
        if cells and cells[0] == "#":
            header = cells
        elif header and len(cells) == len(header) and not re.fullmatch(r"[-: ]+", cells[0]):
            rows[cells[0]] = dict(zip(header, cells))
    return rows


def ledger_number(cell: str) -> tuple[float | None, bool]:
    """'0.104' -> (0.104, False); '~0.17' or '<0.01' -> (0.17 or 0.01, True: approximate); '—' -> (None, False)."""
    m = re.fullmatch(r"([~<]?)\s*(\d+(?:\.\d+)?)", cell.replace("*", "").strip())
    return (float(m.group(2)), bool(m.group(1))) if m else (None, False)


def ledger_sum(cells: list[str]) -> tuple[float, str]:
    """Total of the timed cells and how to print it: one cell as written in the ledger, several summed (~ if any is)."""
    vals = [ledger_number(c) for c in cells]
    known = [(c.replace("*", "").strip(), v, a) for c, (v, a) in zip(cells, vals) if v is not None]
    total = sum(v for _, v, _ in known)
    if not known:
        return 0.0, "—"
    if len(known) == 1:
        return total, known[0][0]
    return total, ("~" if any(a for *_, a in known) else "") + f"{total:.2f}"


def row_key(row_id: str):
    return int(re.match(r"\d+", row_id).group()), row_id


def row_list(ids) -> str:
    """('21', '22', '23') -> 'L21–L23'; ('7', '15') -> 'L7, L15'. Runs of three or more consecutive rows are joined."""
    ids, out, i = sorted(ids, key=row_key), [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1].isdigit() and ids[j].isdigit() and int(ids[j + 1]) == int(ids[j]) + 1:
            j += 1
        out.append(f"L{ids[i]}–L{ids[j]}" if j - i >= 2 else ", ".join(f"L{x}" for x in ids[i:j + 1]))
        i = j + 1
    return ", ".join(out)


def t1(stats: dict, res: Path) -> str:
    runs, m, d = stats["runs"], stats["means"], stats["differences"]
    lines = ["| Model | Training tokens (IT / EN) | Italian test CE (ppl) | Italian bits/byte | English CE, all 2,441 seq. (ppl) | "
             "English bits/byte | English CE, course protocol (128 seq.) | ΔCE vs M0, Italian / English (± 2 paired SE) | "
             "GPU-hours (cost) per run |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ("M0", "M1", "M2"):
        it, en, co = m[arm]["italian_test"], m[arm]["english_all"], m[arm]["english_128_course"]
        if arm == "M0":
            tokens, delta, gpu = "0 / 0 (inherits 50B English)", "—", "0"
        else:
            ev = [complete_event(res / "runs" / r / "metrics.jsonl") for r in runs[arm]]
            it_tok, en_tok = ev[0]["italian_tokens"], ev[0]["english_tokens"]
            assert all(e["italian_tokens"] == it_tok and e["english_tokens"] == en_tok for e in ev)
            tokens = f"{it_tok / 1e6:.1f}M / " + (f"{en_tok / 1e6:.1f}M" if en_tok else "0")
            di, de = d["italian_test"][f"{arm}-M0"], d["english_all"][f"{arm}-M0"]
            delta = f"{di['mean']:+.3f} ± {2 * di['se']:.3f} / {de['mean']:+.3f} ± {2 * de['se']:.3f}"
            gpu = f"{mean([e['wall_clock_hours'] for e in ev]):.2f} (${mean([e['cost_usd'] for e in ev]):.2f})"
        seeds = arm != "M0"
        cell = lambda x, fmt="{:.3f}": (fmt.format(x["ce"]) + (f" ({math.exp(x['ce']):.1f})" if "bpb" in x else "")  # noqa: E731
                                        + (f"<br>{rng(x['per_seed'], fmt)}" if seeds else ""))
        name = {"M0": "M0 (supplied 50B)", "M1": "M1, Italian only (3 seeds)", "M2": "M2, 20% replay (3 seeds)"}[arm]
        lines.append(f"| {name} | {tokens} | {cell(it)} | {it['bpb']:.3f} | {cell(en)} | {en['bpb']:.3f} | {cell(co)} | {delta} | {gpu} |")
    lines.append(f"| Course 3B model (reference) | 3.0B English, from scratch | — | — | — | — | {stats['reference_3b']:.3f} | — | — |")
    c, e = d["italian_test"]["M2-M1"], d["english_all"]["M2-M1"]
    lines += ["", f"M2 − M1 (the replay test, paired over sequences): Italian {c['mean']:+.3f} ± {2 * c['se']:.3f}, English "
              f"{e['mean']:+.3f} ± {2 * e['se']:.3f}. Success criteria: the next table. Brackets: range across the "
              "three seeds."]
    return "\n".join(lines)


def criteria(stats: dict) -> str:
    o, r, rb, d = stats["overall_hypothesis"], stats["replay_hypothesis"], stats["replay_robustness"], stats["differences"]
    n_all, n_rob = stats["sequences"]["english_all"], stats["sequences"]["english_robustness"]

    def ok(*passes):
        return "pass" if all(passes) else "**fail**"

    def diff(x):
        return f"{x['mean']:+.3f} (SE {x['se']:.3f})"

    def share(x):
        return f"{x['value']:.3f} (95% CI {x['ci95'][0]:.3f}–{x['ci95'][1]:.3f})"

    def pairs(x):
        return f"{sum(x['per_seed_pass'])} of {len(x['per_seed_pass'])} seed pairs"

    def threshold(x):
        return x["threshold"].replace("<=", "≤").replace(">=", "≥")

    lo, hi = o["italian_drop"], o["english_rise"]
    below, below_rb = r["english_m2_below_m1"], rb["english_m2_below_m1"]
    n_it = stats["sequences"]["italian_test"]
    lines = [f"| Criterion | Threshold | Value | Value on the {n_rob:,} English sequences not used to choose the learning "
             "rate | Result |", "|---|---|---:|---:|---|",
             f"| M1 vs M0: lower Italian test CE ({n_it:,} sequences) | more than 2 paired SE; every seed lower | "
             f"{diff(lo)} | — | {ok(lo['pass'], lo['seeds_same_direction'])} |",
             f"| M1 vs M0: higher English CE (all {n_all:,} sequences) | more than 2 paired SE; every seed higher | "
             f"{diff(hi)} | {diff(d['english_robustness']['M1-M0'])} | {ok(hi['pass'], hi['seeds_same_direction'])} |",
             f"| M2 vs M1: lower English CE, seed means | more than 2 paired SE | {diff(below)} | {diff(below_rb)} | "
             f"{ok(below['pass'], below_rb['pass'])} |",
             f"| M2 vs M1: lower English CE in each seed pair | more than 2 paired SE | {pairs(below)} | {pairs(below_rb)} | "
             f"{ok(*below['per_seed_pass'], *below_rb['per_seed_pass'])} |",
             f"| Share of M1's English rise that M2 keeps | {threshold(r['english_rise_kept'])} | "
             f"{share(r['english_rise_kept'])} | {share(rb['english_rise_kept'])} | "
             f"{ok(r['english_rise_kept']['pass'], rb['english_rise_kept']['pass'])} |",
             f"| Share of M1's Italian gain that M2 keeps | {threshold(r['italian_gain_kept'])} | "
             f"{share(r['italian_gain_kept'])} | — | {ok(r['italian_gain_kept']['pass'])} |"]
    yes = {True: "yes", False: "no"}
    also = "also" if rb["supported"] else "but not"
    lines += ["", f"Overall hypothesis (M1 vs M0) supported: {yes[o['supported']]}. Replay hypothesis (M2 vs M1) supported: "
              f"{yes[r['supported']]} ({also} on the {n_rob:,} sequences). Italian rows use the whole test set, which no "
              "decision used. SE: paired standard error over sequences, after averaging the seeds per sequence; ratio "
              f"intervals: paired bootstrap ({stats['bootstrap']['draws']:,} draws). Per-seed values: "
              "`results/statistics/ce_scorecard.md`."]
    return "\n".join(lines)


def bench_cell(rows: list[dict], metric: str, seeds: bool) -> str:
    acc = [100 * r["metrics"][f"{metric},none"] for r in rows]
    se = [100 * r["metrics"][f"{metric}_stderr,none"] for r in rows]
    return f"{mean(acc):.1f} ± {2 * mean(se):.1f}" + (f"<br>{rng(acc, '{:.1f}')}" if seeds else "")


def english(stats: dict, res: Path) -> str:
    runs = stats["runs"]
    load = {arm: [json.loads((res / "english_benchmarks" / f"{r}.json").read_text())["tasks"] for r in runs[arm]]
            for arm in runs}
    n = {t: load["M0"][0][t]["sample_len"] for t, *_ in EN_TASKS}
    head = " | ".join(f"{name} {metric} (n = {n[t]:,}; chance {ch}%)" for t, name, metric, ch in EN_TASKS)
    lines = [f"| Model | {head} |", "|---|" + "---:|" * len(EN_TASKS)]
    for arm in ("M0", "M1", "M2"):
        cells = [bench_cell([x[t] for x in load[arm]], metric, arm != "M0") for t, _, metric, _ in EN_TASKS]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "Accuracy in %. ± = 2 standard errors of one run; brackets: range across the three seeds of M1 and M2."]
    return "\n".join(lines)


def italian(stats: dict, res: Path) -> tuple[str, str]:
    runs = stats["runs"]
    load = {arm: [json.loads((res / "italian_benchmarks" / f"{r}.json").read_text())["tasks"] for r in runs[arm]]
            for arm in runs}
    lines = ["| Benchmark | Metric | n | Chance | M0 | M1 | M2 |", "|---|---|---:|---:|---:|---:|---:|"]
    for t, name in IT_TASKS:
        ref = load["M0"][0][t]
        cells = [bench_cell([x[t] for x in load[arm]], ref["primary_metric"], arm != "M0") for arm in ("M0", "M1", "M2")]
        lines.append(f"| {name} | {ref['primary_metric']} | {ref['sample_len']:,} | {100 * ref['chance']:.0f}% | " + " | ".join(cells) + " |")
    faq_mean = {arm: [mean([100 * x[t]["metrics"]["acc,none"] for t in FAQ]) for x in load[arm]] for arm in runs}
    lines.append("| Evalita FAQ, mean of prompts 1, 2, 5, 6 | acc | 401 | 25% | "
                 + " | ".join(f"{mean(faq_mean[a]):.1f}" + (f"<br>{rng(faq_mean[a], '{:.1f}')}" if a != "M0" else "")
                              for a in ("M0", "M1", "M2")) + " |")
    lines += ["", "Accuracy in %. ± = 2 standard errors of one run; brackets: range across the three seeds of M1 and M2."]
    faq = ["| Model | P1 acc | P2 acc | P5 acc | P6 acc | Unweighted mean acc |", "|---|---:|---:|---:|---:|---:|"]
    for arm in ("M0", "M1", "M2"):
        cells = [bench_cell([x[t] for x in load[arm]], "acc", arm != "M0") for t in FAQ]
        faq.append(f"| {arm} | " + " | ".join(cells) + f" | {mean(faq_mean[arm]):.1f} |")
    return "\n".join(lines), "\n".join(faq)


def errors(res: Path) -> str:
    lab = json.loads((res / "generations/labels.json").read_text())
    gens = {}
    for path in sorted((res / "generations").glob("m*.json")):
        for e in json.loads(path.read_text()):
            gens[(e["id"], path.stem)] = json.loads(e["stdout"])["continuations"][0]
    lines = ["| Model | Prompts | " + " | ".join(n for _, n in LABELS) + " | wrong-language words |",
             "|---|---|" + "---:|" * (len(LABELS) + 1)]
    for model in ("M0", "M1", "M2"):
        for lang, lname in (("it", "Italian"), ("en", "English")):
            c = lab["counts"][f"{model}_{lang}"]
            lines.append(f"| {model} | {lname} ({c['outputs']}) | " + " | ".join(str(c.get(k, 0)) for k, _ in LABELS)
                         + f" | {c['language_mix']} |")
    lines += ["", "One output per prompt and run (6 Italian and 3 English prompts; M1 and M2 counted over three seeds), one "
              "label each from the frozen list in `prompts.json`; rule and per-output notes in `results/generations/labels.json`. "
              f"Illustrations, not a measurement. All {len(lab['items'])} outputs with their labels: "
              "`results/tables/generations_appendix.md`.", "", "Representative outputs (start of the continuation):", ""]
    item = {(x["prompt_id"], x["run"]): x for x in lab["items"]}
    for pid, run, why, n_words in EXAMPLES:
        words = gens[(pid, run)].strip().replace("\n", " ").split()
        lines.append(f"- **{why}** ({run}, `{pid}`, label: {item[(pid, run)]['label']}): “{' '.join(words[:n_words])} …”")
    return "\n".join(lines)


def t2(stats: dict, res: Path, ledger: dict) -> str:
    """Setup and lineage: the data files (sources, processing, counts, hashes) and how each model was made."""
    runs = {arm: stats["runs"][arm] for arm in ("M1", "M2")}
    final = [r for arm in runs for r in runs[arm]]
    log = {r: res / "runs" / r / "metrics.jsonl" for r in final}
    start, done = {r: start_event(log[r]) for r in final}, {r: complete_event(log[r]) for r in final}
    meta = json.loads((res / "italian_v1/metadata.json").read_text())
    replay = json.loads((res / "english_replay_noval_metadata.json").read_text())
    val = json.loads((res / "replay_overlap_noval.json").read_text())["val"]
    order = json.loads((res / "data_order_evidence.json").read_text())
    m0 = json.loads((res / "ce/m0_english_128_course.json").read_text())
    en_all = json.loads((res / "ce/m0_english_all.json").read_text())
    it_test = json.loads((res / "ce/m0_italian_test.json").read_text())
    saved = {}
    for line in (res / "checkpoints_sha256.txt").read_text().splitlines():
        if line.strip().endswith("/final.pt"):
            digest, path = line.split()
            saved[path.split("/")[-2]] = digest

    # Cross-checks: one recipe for all six runs, every run starts from M0, hashes agree across files.
    for key in SETTINGS:
        if len({json.dumps(start[r]["args"][key]) for r in final}) != 1:
            raise SystemExit(f"final runs differ in setting {key!r}")
    sched = {json.dumps({k: v for k, v in start[r]["schedule"].items() if not k.endswith("_tokens")}) for r in final}
    if len(sched) != 1:
        raise SystemExit("final runs have different schedules")
    for r in final:
        it_meta = start[r]["italian_metadata"]
        checks = {"starts from M0": start[r]["init_checkpoint_sha256"] == m0["checkpoint_sha256"],
                  "checkpoint hash in checkpoints_sha256.txt": done[r]["checkpoint_sha256"] == saved.get(r),
                  "Italian dev/test as in metadata.json": all(it_meta["sha256"][f] == meta["sha256"][f]
                                                              for f in ("dev.bin", "test.bin")),
                  "English validation as evaluated": start[r]["english_val_sha256"] == en_all["data_sha256"]}
        for what, good in checks.items():
            if not good:
                raise SystemExit(f"{r}: check failed: {what}")
    train_sha = {}
    for r in final:
        train_sha.setdefault(start[r]["args"]["seed"], set()).add(start[r]["italian_metadata"]["sha256"]["train.bin"])
    if any(len(v) != 1 for v in train_sha.values()):
        raise SystemExit("M1 and M2 with the same seed read different Italian training files")
    train_sha = {seed: v.pop() for seed, v in sorted(train_sha.items())}
    seeds = list(train_sha)
    if val["sha256"] != en_all["data_sha256"]:
        raise SystemExit("replay_overlap_noval.json describes a different English validation file")
    if train_sha[seeds[0]] != meta["sha256"]["train.bin"] or it_test["data_sha256"] != meta["sha256"]["test.bin"]:
        raise SystemExit("Italian train or test hash differs from results/italian_v1/metadata.json")
    shuffle = {start[r]["args"]["seed"]: start[r]["italian_metadata"].get("train_shuffle") for r in final}
    if any(s is not None and s["from_train_sha256"] != meta["sha256"]["train.bin"] for s in shuffle.values()):
        raise SystemExit("a reshuffled Italian training file does not come from metadata.json's train.bin")

    s0, m2 = start[runs["M1"][0]], start[runs["M2"][0]]
    a, sch = s0["args"], s0["schedule"]
    tokens = {arm: (done[runs[arm][0]]["italian_tokens"], done[runs[arm][0]]["english_tokens"]) for arm in runs}
    mb_tokens = a["micro_batch"] * a["seq_len"]
    reads = {Path(x["file"]).name: x["microbatches"] * mb_tokens for x in m2["english_replay"]}
    en_mb, all_mb = sum(x["microbatches"] for x in m2["english_replay"]), sch["total_steps"] * a["grad_accum"]
    files, src, proc = replay["files"], meta["source"], meta["processing"]
    names = [Path(f["output"]["file"]).name for f in files]
    if set(names) != set(reads) or Path(m2["english_replay"][0]["file"]).name != names[0]:
        raise SystemExit("M2's replay files differ from english_replay_noval_metadata.json")
    sep = " / "
    stream = {}
    for seed in seeds:
        key = next(k for k in order[str(seed)] if k.startswith("sha256_first_"))
        if int(key.split("_")[2]) != tokens["M2"][0]:
            raise SystemExit("data_order_evidence.json hashes a different number of tokens than M2 reads")
        stream[seed] = order[str(seed)][key]
    replay_names = "`, `".join(n.replace("_noval.bin", "") for n in names)
    written = sep.join(f"{f['output_tokens']:,}" for f in files)
    read = sep.join(f"{reads[n]:,}" for n in names)
    cycle = "`, `".join(Path(f).name.replace("_noval.bin", "") for f in m2["english_replay_cycle"])
    data = ["| Data | Source | Processing | Documents | Tokens | Used for | SHA256 |", "|---|---|---|---:|---:|---|---|",
            f"| Italian train | FineWeb-2 `ita_Latn` (`{src['dataset']}`), revision `{src['revision'][:7]}`: "
            f"{src['row_groups']} row groups of a seed-{src['selection_seed']} permutation, {proc['rows_read']:,} documents "
            f"| exact deduplication ({proc['exact_duplicates_removed']} removed), no other filter; shuffled with seed "
            f"{proc['seed']}, split as whole documents | {meta['documents']['train']:,} | {meta['files']['train.bin']:,} | "
            f"M1 and M2, seed {seeds[0]}: the first {tokens['M1'][0]:,} (M1) or {tokens['M2'][0]:,} (M2) tokens | "
            f"{short(train_sha[seeds[0]])} |",
            f"| Italian train, seeds {' and '.join(map(str, seeds[1:]))} | the same documents | reshuffled as whole "
            f"documents with the seed | {meta['documents']['train']:,} | {meta['files']['train.bin']:,} | M1 and M2 with "
            f"that seed, same lengths | {sep.join(short(train_sha[s]) for s in seeds[1:])} |",
            f"| Italian dev | the same slice | whole documents | {meta['documents']['dev']:,} | {meta['files']['dev.bin']:,} | "
            f"evaluation during training: the first {a['eval_sequences']} × {a['seq_len']:,} tokens | "
            f"{short(meta['sha256']['dev.bin'])} |",
            f"| Italian test | the same slice | whole documents | {meta['documents']['test']:,} | "
            f"{meta['files']['test.bin']:,} | final evaluation, once: {it_test['sequences']:,} × "
            f"{it_test['sequence_length']:,} tokens | {short(meta['sha256']['test.bin'])} |",
            f"| English replay (M2) | course 3B English corpus (`data-3b-v1`): `{replay_names}` "
            f"({sep.join(short(f['source']['sha256']) for f in files)}) | read from the start; dropped: documents that "
            f"copy a validation document or share a {replay['ngram']}-token run with one "
            f"({sep.join(str(f['dropped_exact_documents'] + f['dropped_near_documents']) for f in files)}) | — | "
            f"{written}; each M2 run reads {read} | M2, every seed (the same slice) | "
            f"{sep.join(short(f['output']['sha256']) for f in files)} |",
            f"| English validation | course, frozen (`{Path(val['file']).name}`) | unchanged | {val['documents']:,} | "
            f"{val['tokens']:,} | English CE: the first {m0['sequences']} × {m0['sequence_length']:,} tokens "
            f"(course protocol, comparable with the 3B reference) and all {en_all['sequences']:,} sequences | "
            f"{short(en_all['data_sha256'])} |",
            f"| Tokenizer | course, frozen; vocabulary {meta['vocab_size']:,} | — | — | — | every file and model above | "
            f"{short(meta['tokenizer_sha256'])} |"]

    def ledger_of(sha: str) -> str:
        hits = [i for i, row in ledger.items() if sha[:12] in " ".join(row.values())]
        if len(hits) != 1:
            raise SystemExit(f"checkpoint {sha[:12]} is in {len(hits)} ledger rows, expected 1")
        return hits[0]

    if any(m0["checkpoint_sha256"][:12] not in " ".join(ledger[i].values()) for i in M0_LEDGER):
        raise SystemExit("the M0 ledger rows do not mention the M0 checkpoint")
    ckpts = {arm: sep.join(short(done[r]["checkpoint_sha256"]) for r in runs[arm]) for arm in runs}
    rows = {arm: row_list([ledger_of(done[r]["checkpoint_sha256"]) for r in runs[arm]]) for arm in runs}
    model = [f"| Model | Starts from | Training data | Tokens (IT / EN) | Updates | Final checkpoint SHA256 "
             f"(seeds {sep.join(map(str, seeds))}) | Ledger |", "|---|---|---|---:|---:|---|---|",
             f"| M0 | supplied by the course: `{Path(a['init_checkpoint']).name}`, {s0['parameters']:,} parameters, "
             f"{m0['training_tokens']:,} English tokens ({m0['step']:,} updates) | — | — | — | "
             f"{short(m0['checkpoint_sha256'])} | {row_list(M0_LEDGER)} |",
             f"| M1 | M0's weights only: new optimizer state, schedule and data order | Italian train in the seed's order | "
             f"{tokens['M1'][0]:,} / 0 | {sch['total_steps']:,} | {ckpts['M1']} | {rows['M1']} |",
             f"| M2 | as M1 | the first {tokens['M2'][0]:,} Italian tokens of the same order as M1 (SHA256 "
             f"{sep.join(short(stream[s]) for s in seeds)}), plus {en_mb:,} of the {all_mb:,} micro-batches from the "
             f"English replay files, cycled `{cycle}` | {tokens['M2'][0]:,} / {tokens['M2'][1]:,} | {sch['total_steps']:,} | {ckpts['M2']} | {rows['M2']} |"]
    pilot = start_event(res / "runs/pilot_lr1x_40m/metrics.jsonl")["args"]
    factor = a["lr"] / pilot["lr"]
    if abs(a["muon_lr"] / pilot["muon_lr"] - factor) > 1e-9:
        raise SystemExit("AdamW and Muon learning rates were not scaled by the same factor")
    peak = max(e.get("peak_reserved_gib") or 0 for r in final for e in events(log[r]))
    v = s0["versions"]
    code = ledger[ledger_of(done[runs["M1"][0]]["checkpoint_sha256"])]["Code commit"]
    unlogged = all(start[r]["git_revision"] == "unknown" for r in final)
    dubious = any("dubious ownership" in p.read_text(errors="ignore") for p in (res / "box_65121585/logs").glob("*.log"))

    def sci(x):
        return f"{x:.1e}".replace("e-0", "e-")

    note = (f"Common to the six runs (from each run's `metrics.jsonl`): batches of {a['micro_batch']} sequences × "
            f"{a['grad_accum']} accumulation steps × {a['seq_len']:,} tokens = {sch['tokens_per_step']:,} tokens per "
            f"update; {sch['total_steps']:,} updates: warmup over {sch['warmup_steps']} updates ({a['warmup_tokens']:,} "
            f"tokens), constant until update {sch['decay_start_step']:,}, then linear decay to zero over "
            f"{sch['decay_steps']} updates ({a['decay_tokens']:,} tokens). Peak learning rates: AdamW {sci(a['lr'])}, Muon "
            f"{sci(a['muon_lr'])} ({factor:.1f}× the original ones, chosen in the pilots); weight decay {a['weight_decay']}, "
            f"AdamW betas {a['beta1']} and {a['beta2']}, gradient clipping {a['grad_clip']}, Muon momentum "
            f"{a['muon_momentum']}; {sch['dtype'].replace('torch.', '')}, `torch.compile`. Evaluation every "
            f"{a['eval_every_tokens']:,} tokens on the first {a['eval_sequences']} sequences of the Italian dev and English "
            f"validation sets. Hardware: {s0['gpu']}; PyTorch {v['torch']}, FlashAttention {v['flash_attn']}, Liger "
            f"{v['liger_kernel']}; peak GPU memory reserved {peak:.2f} GiB. Code: {code}, as recorded in the ledger"
            + ("; `metrics.jsonl` logs the revision as `unknown` because git refused to read the copy on the GPU "
               "machine (\"detected dubious ownership\" in `results/box_65121585/logs/`)" if unlogged and dubious
               else "; `metrics.jsonl` logs the revision as `unknown`" if unlogged else "")
            + ". Data manifests: `results/italian_v1/`, `results/english_replay_noval_metadata.json`, "
            "`results/data_order_evidence.json`; every checkpoint hash: `results/checkpoints_sha256.txt`.")
    return "\n".join(["**Data**", "", *data, "", "**Models**", "", *model, "", note])


def t5(res: Path, ledger_path: Path) -> str:
    """Run ledger summary: every attempted run grouped by purpose, GPU-hours, cost, and the rented total."""
    ledger, text = ledger_rows(ledger_path), ledger_path.read_text()
    lines = ["| What was run | Ledger rows | Tokens trained (IT / EN) | GPU-hours | Cost (USD) |", "|---|---|---:|---:|---:|"]
    timed_h = timed_c = 0.0
    tok_it = tok_en = 0
    untimed_all, prices = [], {}
    for what, ids, run_dirs in COMPUTE:
        missing = [i for i in ids if i not in ledger]
        if missing:
            raise SystemExit(f"ledger rows {missing} not found in {ledger_path}")
        hours_cells = [ledger[i]["GPU-hours"] for i in ids]
        untimed = [i for i, c in zip(ids, hours_cells) if ledger_number(c)[0] is None]
        if run_dirs:
            logs = [res / "runs" / r / "metrics.jsonl" for r in run_dirs]
            done, starts = [complete_event(p) for p in logs], [start_event(p) for p in logs]
            hours, cost = sum(e["wall_clock_hours"] for e in done), sum(e["cost_usd"] for e in done)
            in_ledger = sum(ledger_number(c)[0] or 0 for c in hours_cells)
            if untimed or abs(in_ledger - hours) > 0.005:
                raise SystemExit(f"ledger GPU-hours for {row_list(ids)} ({in_ledger}) differ from metrics.jsonl ({hours:.3f})")
            it, en = sum(e["italian_tokens"] for e in done), sum(e["english_tokens"] for e in done)
            tok_it, tok_en = tok_it + it, tok_en + en
            prices.update({s["args"]["price_per_hour"]: s["time_unix"] for s in starts})
            h_cell, c_cell = f"{hours:.2f}", f"{cost:.2f}"
            tokens = f"{it / 1e6:,.1f}M / " + (f"{en / 1e6:,.1f}M" if en else "0")
        else:  # rows without a logged time count in the total only, for both hours and cost
            timed_ids = [i for i in ids if i not in untimed]
            hours, h_cell = ledger_sum([ledger[i]["GPU-hours"] for i in timed_ids])
            cost, c_cell = ledger_sum([ledger[i]["Cost (USD)"] for i in timed_ids])
            tokens = "—"
        timed_h, timed_c = timed_h + hours, timed_c + cost
        untimed_all += untimed
        rows = row_list(ids) + (f" (not timed: {row_list(untimed)})" if untimed else "")
        lines.append(f"| {what} | {rows} | {tokens} | {h_cell} | {c_cell} |")
    tot_h = re.search(r"Total about \*\*([\d.]+) GPU-hours\*\*", text)
    tot_c = re.search(r"total about \*\*([\d.]+) USD\*\*", text)
    if not (tot_h and tot_c):
        raise SystemExit(f"{ledger_path}: running totals (GPU-hours, USD) not found")
    lines.append(f"| **Total: rented instance time, idle time included** | ledger totals | {tok_it / 1e6:,.1f}M / "
                 f"{tok_en / 1e6:,.1f}M | **~{tot_h.group(1)}** | **~{tot_c.group(1)}** |")
    first, second = (p for p, _ in sorted(prices.items(), key=lambda kv: kv[1]))
    lines += ["", f"GPU-hours: wall-clock hours of each job, from `metrics.jsonl` for training runs and from the ledger for "
              "the other rows (~ approximate, < at most). Cost: hours × the machine's hourly price "
              f"(${first:.3f} for the first GPU, ${second:.3f} for the second); storage and bandwidth not included. The rows "
              f"count only jobs with a logged time, about {timed_h:.1f} GPU-hours and {timed_c:.2f} USD. The total is the "
              "rented time from the ledger, so it also covers the rows not timed on their own "
              f"({row_list(sorted(set(untimed_all), key=row_key))}) and the idle time between stages; on the first GPU "
              "several jobs ran in parallel, so their hours overlap. Every completed training run has a single start "
              "event in its `metrics.jsonl`: none was interrupted or resumed. Not included: the 50B-token English "
              "pretraining of M0 (done by the course) and CPU work on our laptops (Italian data build, overlap checks)."]
    return "\n".join(lines)


def appendix(res: Path) -> str:
    """Every generation with its label and note, in prompts.json order (the report's appendix; not a report block)."""
    cfg = json.loads((ROOT / "src/prompts.json").read_text())
    lab = json.loads((res / "generations/labels.json").read_text())
    item = {(x["prompt_id"], x["run"]): x for x in lab["items"]}
    labelled = {x["run"] for x in lab["items"]}  # 28 Dec: the 1B runs' generations are not labelled
    runs = [p.stem for p in sorted((res / "generations").glob("m*.json")) if p.stem in labelled]
    out = {(e["id"], run): json.loads(e["stdout"])
           for run in runs for e in json.loads((res / "generations" / f"{run}.json").read_text())}
    s = cfg["settings"]
    for (pid, run), o in out.items():
        prompt = next(p["text"] for p in cfg["prompts"] if p["id"] == pid)
        if (o["prompt"], o["temperature"], o["top_p"], o["top_k"]) != (prompt, s["temperature"], s["top-p"], s["top-k"]):
            raise SystemExit(f"{run} {pid}: prompt or sampling settings differ from src/prompts.json")

    def plain(text: str) -> str:  # one line, markdown characters escaped so the model's text shows as written
        text = " ".join(text.split())
        for ch in "\\`*_[]#":
            text = text.replace(ch, "\\" + ch)
        return text.replace("<", "&lt;")

    settings = ", ".join(f"{k} {v}" for k, v in s.items())
    lines = ["# Generation samples with their error labels (appendix to the report)", "",
             "Generated by `src/make_tables.py` from `results/generations/<run>.json` and `results/generations/labels.json` "
             f"(task 49). Prompts and settings frozen in `src/prompts.json`, course `generate.py` ({settings}); one sample "
             f"per prompt and model, the whole continuation. Labels: {lab['status']}. Rule: {lab['rule']} "
             f"Caveat: {lab['caveat']}.", ""]
    for p in cfg["prompts"]:
        lines += [f"## `{p['id']}` ({'Italian' if p['language'] == 'it' else 'English'} prompt)", "",
                  f"Prompt: “{plain(p['text'])}”", ""]
        for run in runs:
            x = item[(p["id"], run)]
            mix = "; wrong-language words" if x["language_mix"] else ""
            lines.append(f"- **{run}**: {x['label'].replace('_', ' ')}{mix} ({plain(x['note'])}). "
                         f"“{plain(out[(p['id'], run)]['continuations'][0])}”")
        lines.append("")
    return "\n".join(lines)


def update_report(report: Path, blocks: dict[str, str]) -> None:
    text = report.read_text()
    for name, body in blocks.items():
        pattern = re.compile(rf"(<!-- table:{name} -->\n).*?(\n<!-- /table:{name} -->)", re.S)
        if not pattern.search(text):
            raise SystemExit(f"{report} has no <!-- table:{name} --> block")
        text = pattern.sub(lambda mt: mt.group(1) + body + mt.group(2), text)
    report.write_text(text)


def main(argv=None):
    args = parse_args(argv)
    stats = json.loads((args.results / "statistics/ce_stats.json").read_text())
    it_table, faq_table = italian(stats, args.results)
    ledger = ledger_rows(args.ledger)
    blocks = {"T2": t2(stats, args.results, ledger), "T1": t1(stats, args.results), "criteria": criteria(stats),
              "english_benchmarks": english(stats, args.results), "italian_benchmarks": it_table,
              "evalita_faq": faq_table, "T4": errors(args.results), "T5": t5(args.results, args.ledger)}
    out = args.results / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, body in {**blocks, "generations_appendix": appendix(args.results)}.items():
        (out / f"{name}.md").write_text(body + "\n")
    if args.update_report:
        update_report(args.report, blocks)
    print("\n\n".join(f"## {k}\n{v}" for k, v in blocks.items()))


if __name__ == "__main__":
    main()
