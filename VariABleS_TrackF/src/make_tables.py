"""Task 52: results tables for the report, built only from the logged result files.

Reads results/statistics/ce_stats.json (task 67), results/runs/<run>/metrics.jsonl (tokens, GPU-hours, cost),
results/english_benchmarks/<run>.json, results/italian_benchmarks/<run>.json and results/generations/labels.json
(task 49). Writes results/tables/<name>.md and, with --update-report, replaces each block between
<!-- table:<name> --> and <!-- /table:<name> --> in submission/REPORT.md.

M1 and M2 values are the mean of their three seeds, with the range across seeds in brackets. Benchmark ± values are
2 standard errors of one run (from lm-eval); CE ± values are 2 paired standard errors (task 67).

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


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--report", type=Path, default=ROOT / "submission/REPORT.md")
    p.add_argument("--update-report", action="store_true")
    return p.parse_args(argv)


def mean(xs):
    return sum(xs) / len(xs)


def rng(xs, fmt):
    return f"[{fmt.format(min(xs))}–{fmt.format(max(xs))}]"


def complete_event(path: Path) -> dict:
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    done = [e for e in events if e.get("event") == "complete"]
    if not done:
        raise SystemExit(f"{path} has no 'complete' event")
    return done[-1]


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
              f"{e['mean']:+.3f} ± {2 * e['se']:.3f}. All success criteria and the robustness check: "
              "`results/statistics/ce_scorecard.md`. Brackets: range across the three seeds."]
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
              "Illustrations, not a measurement.", "", "Representative outputs (start of the continuation):", ""]
    item = {(x["prompt_id"], x["run"]): x for x in lab["items"]}
    for pid, run, why, n_words in EXAMPLES:
        words = gens[(pid, run)].strip().replace("\n", " ").split()
        lines.append(f"- **{why}** ({run}, `{pid}`, label: {item[(pid, run)]['label']}): “{' '.join(words[:n_words])} …”")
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
    blocks = {"T1": t1(stats, args.results), "english_benchmarks": english(stats, args.results),
              "italian_benchmarks": it_table, "evalita_faq": faq_table, "T4": errors(args.results)}
    out = args.results / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, body in blocks.items():
        (out / f"{name}.md").write_text(body + "\n")
    if args.update_report:
        update_report(args.report, blocks)
    print("\n\n".join(f"## {k}\n{v}" for k, v in blocks.items()))


if __name__ == "__main__":
    main()
