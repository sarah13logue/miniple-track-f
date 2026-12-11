"""Task 67: statistics for the final CE results and the proposal's success criteria.

Inputs, in results/ce/ (from src/eval_ce.py and the course's scripts/evaluate_loss.py), for <run> = m0, m1_s<seed>,
m2_s<seed> with the same seeds for M1 and M2 (a seed pair shares the Italian training order):
  <run>_italian_test.json        per-sequence CE on all 2,441 sequences of Italian test.bin
  <run>_english_all.json         per-sequence CE on all 2,441 sequences of the frozen English validation
  <run>_english_128_course.json  course protocol (first 128 sequences, evaluate_loss.py), compared with 3.008

Method (PROPOSAL.md, Metrics & Success Criteria; planning/RESULTS_PLAN.md, Statistics):
- each arm's CE is averaged over its seeds sequence by sequence; two arms are compared on the per-sequence
  differences, whose standard error is the paired SE; mean +- 2 SE is the approximate 95% interval;
- every difference is also given per seed (pair) and as its range across seeds;
- ratio (M2 - M0) / (M1 - M0): on English it is the share of M1's English rise that M2 keeps (pass if <= 0.75), on
  Italian the share of M1's Italian gain that M2 keeps (pass if >= 0.90). Computed only if M1's rise / gain exceeds
  2 paired SE; given with a 95% paired-bootstrap CI (the same resampled sequences for every model) and the seed range;
- the replay test is repeated on the 2,313 English sequences never used for the learning-rate choice (128 onwards).
Consecutive sequences of one document are correlated, so the intervals are slightly too narrow (see the proposal).

Run from the repo root (numpy only):  python VariABleS_TrackF/src/stats_ce.py
Writes results/statistics/ce_stats.json and results/statistics/ce_scorecard.md.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

REF_3B = 3.0082439556717873  # course 3B reference: English CE, course protocol
LR_CHOICE_SEQS = 128         # the first 128 English sequences informed the learning-rate choice
ENGLISH_MAX, ITALIAN_MIN = 0.75, 0.90
ROOT = Path(__file__).resolve().parents[1]
PAIRS = {"M1-M0": ("M1", "M0"), "M2-M0": ("M2", "M0"), "M2-M1": ("M2", "M1")}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ce-dir", type=Path, default=ROOT / "results/ce")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results/statistics")
    p.add_argument("--bootstrap", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=1337, help="seed of the bootstrap resampling")
    return p.parse_args(argv)


def load(ce_dir: Path):
    seeds = sorted(int(p.name.split("_")[1][1:]) for p in ce_dir.glob("m1_s*_italian_test.json"))
    if not seeds or seeds != sorted(int(p.name.split("_")[1][1:]) for p in ce_dir.glob("m2_s*_italian_test.json")):
        raise SystemExit("M1 and M2 need results for the same seeds")
    runs = {"M0": ["m0"], "M1": [f"m1_s{s}" for s in seeds], "M2": [f"m2_s{s}" for s in seeds]}
    sets = {}
    for key in ("italian_test", "english_all"):
        arms, ref = {}, None
        for arm, names in runs.items():
            rows = []
            for name in names:
                d = json.loads((ce_dir / f"{name}_{key}.json").read_text())
                ref = ref or d
                if d["data_sha256"] != ref["data_sha256"] or d["per_sequence_bytes"] != ref["per_sequence_bytes"]:
                    raise SystemExit(f"{name}_{key}.json was scored on different data")
                rows.append(np.asarray(d["per_sequence_ce"], dtype=float))
            arms[arm] = np.vstack(rows)  # (runs, sequences)
        bpb = ref["tokens_scored"] / (sum(ref["per_sequence_bytes"]) * math.log(2))  # nats per token -> bits per byte
        sets[key] = {"arms": arms, "bpb": bpb, "data_sha256": ref["data_sha256"], "sequences": arms["M0"].shape[1]}
    course = {arm: [json.loads((ce_dir / f"{n}_english_128_course.json").read_text())["loss"] for n in names]
              for arm, names in runs.items()}
    return seeds, runs, sets, course


def paired(a: np.ndarray, b: np.ndarray, bpb: float) -> dict:
    d = a - b
    mean, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    return {"mean": mean, "se": se, "low": mean - 2 * se, "high": mean + 2 * se,
            "mean_bpb": mean * bpb, "se_bpb": se * bpb}


def run_of(arms, arm, i):
    return arms[arm][0 if arm == "M0" else i]


def compare(arms: dict, bpb: float, cols=slice(None)) -> dict:
    arms = {a: r[:, cols] for a, r in arms.items()}
    avg = {a: r.mean(axis=0) for a, r in arms.items()}
    out = {}
    for name, (a, b) in PAIRS.items():
        c = paired(avg[a], avg[b], bpb)
        per = [paired(run_of(arms, a, i), run_of(arms, b, i), bpb) for i in range(arms["M1"].shape[0])]
        c["per_seed"] = [{"mean": p["mean"], "se": p["se"], "high": p["high"], "low": p["low"]} for p in per]
        c["seed_range"] = [min(p["mean"] for p in per), max(p["mean"] for p in per)]
        out[name] = c
    return out, avg, arms


def ratio(avg, arms, guard_ok: bool, n_boot: int, rng) -> dict | None:
    """(M2 - M0) / (M1 - M0) on seed means, with a paired-bootstrap 95% CI and the range across seed pairs."""
    if not guard_ok:
        return None
    value = float((avg["M2"].mean() - avg["M0"].mean()) / (avg["M1"].mean() - avg["M0"].mean()))
    n, draws = len(avg["M0"]), []
    for start in range(0, n_boot, 500):
        idx = rng.integers(0, n, size=(min(500, n_boot - start), n))
        m0, m1, m2 = (avg[a][idx].mean(axis=1) for a in ("M0", "M1", "M2"))
        draws.append((m2 - m0) / (m1 - m0))
    draws = np.concatenate(draws)
    m0 = arms["M0"][0].mean()
    seeds = [float((arms["M2"][i].mean() - m0) / (arms["M1"][i].mean() - m0)) for i in range(arms["M1"].shape[0])]
    return {"value": value, "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "seed_range": [min(seeds), max(seeds)], "per_seed": seeds}


def replay_test(en, en_avg, en_arms, it, it_avg, it_arms, n_boot, rng) -> dict:
    below = en["M2-M1"]
    r_en = ratio(en_avg, en_arms, en["M1-M0"]["low"] > 0, n_boot, rng)
    r_it = ratio(it_avg, it_arms, it["M1-M0"]["high"] < 0, n_boot, rng)
    t = {"english_m2_below_m1": {"mean": below["mean"], "se": below["se"], "pass": below["high"] < 0,
                                 "per_seed_pass": [p["high"] < 0 for p in below["per_seed"]]},
         "english_rise_kept": {**(r_en or {"value": None}), "threshold": f"<= {ENGLISH_MAX}",
                               "pass": r_en is not None and r_en["value"] <= ENGLISH_MAX},
         "italian_gain_kept": {**(r_it or {"value": None}), "threshold": f">= {ITALIAN_MIN}",
                               "pass": r_it is not None and r_it["value"] >= ITALIAN_MIN}}
    t["supported"] = (t["english_m2_below_m1"]["pass"] and all(t["english_m2_below_m1"]["per_seed_pass"])
                      and t["english_rise_kept"]["pass"] and t["italian_gain_kept"]["pass"])
    return t


def main(argv=None):
    args = parse_args(argv)
    seeds, runs, sets, course = load(args.ce_dir)
    rng = np.random.default_rng(args.seed)
    it_set, en_set = sets["italian_test"], sets["english_all"]
    it, it_avg, it_arms = compare(it_set["arms"], it_set["bpb"])
    en, en_avg, en_arms = compare(en_set["arms"], en_set["bpb"])
    rob, rob_avg, rob_arms = compare(en_set["arms"], en_set["bpb"], slice(LR_CHOICE_SEQS, None))

    means = {}
    for arm in runs:
        means[arm] = {
            "italian_test": {"ce": float(it_avg[arm].mean()), "bpb": float(it_avg[arm].mean() * it_set["bpb"]),
                             "per_seed": [float(r.mean()) for r in it_set["arms"][arm]]},
            "english_all": {"ce": float(en_avg[arm].mean()), "bpb": float(en_avg[arm].mean() * en_set["bpb"]),
                            "per_seed": [float(r.mean()) for r in en_set["arms"][arm]]},
            "english_128_course": {"ce": float(np.mean(course[arm])), "per_seed": course[arm],
                                   "minus_3b_reference": float(np.mean(course[arm]) - REF_3B),
                                   "eval_ce_first_128": [float(r[:LR_CHOICE_SEQS].mean()) for r in en_set["arms"][arm]]}}

    overall = {"italian_drop": {"mean": it["M1-M0"]["mean"], "se": it["M1-M0"]["se"], "pass": it["M1-M0"]["high"] < 0,
                                "seeds_same_direction": all(p["mean"] < 0 for p in it["M1-M0"]["per_seed"])},
               "english_rise": {"mean": en["M1-M0"]["mean"], "se": en["M1-M0"]["se"], "pass": en["M1-M0"]["low"] > 0,
                                "seeds_same_direction": all(p["mean"] > 0 for p in en["M1-M0"]["per_seed"])}}
    overall["supported"] = all(v["pass"] and v["seeds_same_direction"] for v in overall.values())

    report = {"task": 67, "seeds": seeds, "runs": runs, "bootstrap": {"draws": args.bootstrap, "seed": args.seed},
              "sequences": {"italian_test": it_set["sequences"], "english_all": en_set["sequences"],
                            "english_robustness": en_set["sequences"] - LR_CHOICE_SEQS},
              "data_sha256": {"italian_test": it_set["data_sha256"], "english_all": en_set["data_sha256"]},
              "reference_3b": REF_3B, "means": means,
              "differences": {"italian_test": it, "english_all": en, "english_robustness": rob},
              "overall_hypothesis": overall,
              "replay_hypothesis": replay_test(en, en_avg, en_arms, it, it_avg, it_arms, args.bootstrap, rng),
              "replay_robustness": replay_test(rob, rob_avg, rob_arms, it, it_avg, it_arms, args.bootstrap, rng),
              "italian_cost_of_replay": it["M2-M1"]}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ce_stats.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.out_dir / "ce_scorecard.md").write_text(scorecard(report))
    print(scorecard(report))


def scorecard(r: dict) -> str:
    m, d, s = r["means"], r["differences"], r["seeds"]
    f = lambda x: f"{x:.4f}"  # noqa: E731
    seeds = lambda xs: " / ".join(f"{x:.4f}" for x in xs)  # noqa: E731
    pm = lambda c, k="": f"{c['mean' + k]:+.4f} ± {2 * c['se' + k]:.4f}"  # noqa: E731
    ok = lambda b: "pass" if b else "FAIL"  # noqa: E731
    lines = [f"# CE statistics and success criteria (task 67)", "",
             f"Generated by `src/stats_ce.py` from `results/ce/`: M0 and seeds {', '.join(map(str, s))} of M1 and M2. "
             f"Arms are averaged over seeds per sequence, then compared on per-sequence differences: ± values are "
             f"2 paired standard errors (approximate 95% intervals; slightly too narrow, as consecutive sequences of a "
             f"document are correlated). Ratio intervals: 95% paired bootstrap ({r['bootstrap']['draws']:,} draws).", "",
             "## Mean CE (nats per token; bits per byte in brackets)", "",
             "| Model | Italian test (2,441 seq.) | English, all 2,441 seq. | English, course protocol (128 seq.) |",
             "|---|---|---|---|"]
    for arm in ("M0", "M1", "M2"):
        a = m[arm]
        extra = "" if arm == "M0" else f"<br>seeds: {seeds(a['italian_test']['per_seed'])}"
        extra_en = "" if arm == "M0" else f"<br>seeds: {seeds(a['english_all']['per_seed'])}"
        extra_c = "" if arm == "M0" else f"<br>seeds: {seeds(a['english_128_course']['per_seed'])}"
        lines.append(f"| {arm} | {f(a['italian_test']['ce'])} ({a['italian_test']['bpb']:.3f}){extra} | "
                     f"{f(a['english_all']['ce'])} ({a['english_all']['bpb']:.3f}){extra_en} | "
                     f"{f(a['english_128_course']['ce'])}{extra_c} |")
    gap = max(abs(a - b) for arm in ("M0", "M1", "M2") for a, b in
              zip(m[arm]["english_128_course"]["per_seed"], m[arm]["english_128_course"]["eval_ce_first_128"]))
    lines += [f"| course 3B model | — | — | {r['reference_3b']:.4f} |", "",
              f"Check: on the first 128 English sequences, `eval_ce.py` matches the course protocol within {gap:.4f} "
              f"for every run (tolerance 0.001).", "",
              "## Differences (seed-averaged, paired over sequences)", "",
              "| Contrast | Italian Δ CE | Italian Δ bpb | English Δ CE (all) | English Δ bpb | English Δ CE (2,313 seq.) | "
              "Seed range (Italian; English) |", "|---|---|---|---|---|---|---|"]
    for name in ("M1-M0", "M2-M0", "M2-M1"):
        i, e, b = d["italian_test"][name], d["english_all"][name], d["english_robustness"][name]
        lines.append(f"| {name.replace('-', ' − ')} | {pm(i)} | {pm(i, '_bpb')} | {pm(e)} | {pm(e, '_bpb')} | {pm(b)} | "
                     f"{i['seed_range'][0]:+.4f} to {i['seed_range'][1]:+.4f}; "
                     f"{e['seed_range'][0]:+.4f} to {e['seed_range'][1]:+.4f} |")
    o = r["overall_hypothesis"]
    lines += ["", "## Overall hypothesis (M1 vs M0)", "",
              f"- Italian CE lower by more than 2 paired SE: {o['italian_drop']['mean']:+.4f} "
              f"(SE {o['italian_drop']['se']:.4f}): {ok(o['italian_drop']['pass'])}; all seeds lower: "
              f"{ok(o['italian_drop']['seeds_same_direction'])}",
              f"- English CE higher by more than 2 paired SE: {o['english_rise']['mean']:+.4f} "
              f"(SE {o['english_rise']['se']:.4f}): {ok(o['english_rise']['pass'])}; all seeds higher: "
              f"{ok(o['english_rise']['seeds_same_direction'])}",
              f"- **Supported: {'yes' if o['supported'] else 'no'}**", ""]
    for title, key in (("Replay hypothesis (M2 vs M1), all 2,441 English sequences", "replay_hypothesis"),
                       ("Robustness: the 2,313 English sequences not used for the learning-rate choice", "replay_robustness")):
        t = r[key]
        b, en, it = t["english_m2_below_m1"], t["english_rise_kept"], t["italian_gain_kept"]
        fmt = lambda x: "not computed (M1's change is within 2 SE)" if x["value"] is None else (  # noqa: E731
            f"{x['value']:.3f} (95% CI {x['ci95'][0]:.3f}–{x['ci95'][1]:.3f}; seeds {x['seed_range'][0]:.3f}–{x['seed_range'][1]:.3f})")
        note = (["The Italian rows use the full Italian test set, which no decision used.", ""]
                if key == "replay_robustness" else [])
        lines += [f"## {title}", "", *note, "| Condition | Value | Threshold | Result |", "|---|---|---|---|",
                  f"| M2's English CE below M1's (seed means) | {b['mean']:+.4f} (SE {b['se']:.4f}) | more than 2 SE below | {ok(b['pass'])} |",
                  f"| … in each seed pair | {', '.join(ok(x) for x in b['per_seed_pass'])} | more than 2 SE below | {ok(all(b['per_seed_pass']))} |",
                  f"| Share of M1's English rise that M2 keeps | {fmt(en)} | {en['threshold']} | {ok(en['pass'])} |",
                  f"| Share of M1's Italian gain that M2 keeps | {fmt(it)} | {it['threshold']} | {ok(it['pass'])} |",
                  "", f"**Supported: {'yes' if t['supported'] else 'no'}**", ""]

    c = r["italian_cost_of_replay"]
    lines += [f"Italian cost of replay (M2 − M1, Italian test): {c['mean']:+.4f} ± {2 * c['se']:.4f} nats per token "
              f"({c['mean_bpb']:+.4f} ± {2 * c['se_bpb']:.4f} bits per byte).", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
