"""Italian benchmark evaluator (task 32): zero-shot, likelihood-scored, per-question results.

Scores one checkpoint on the suite in italian_suite.py with the course's own MiniPLEHarness
(miniple-challenge_original/scripts/evaluate.py, imported unchanged), the same zero-shot settings and seeds as the
course's English evaluation. Held-out Italian/English CE is a separate tool: eval_ce.py.

Every Hugging Face dataset is pinned to a commit in src/italian_benchmarks.lock.json. The first run with internet uses
--update-lock to record the commits (and each dataset's licence); commit the lock file, and every later run, on every
model, uses exactly those revisions.

Run from the repo root on the GPU box, e.g. for M0:
  python VariABleS_TrackF/src/eval_italian.py \
      --checkpoint miniple-challenge_original/baselines/50b/final_l3_mix.pt \
      --suite proposed+paired --out VariABleS_TrackF/results/m0/italian_benchmarks.json
Pilot (functional check only, never report): add --limit 20 (and --update-lock the very first time).

Writes the JSON (summary, all metrics, revisions, environment) and one JSONL per task with the per-question results
(`<out stem>.<task>.jsonl`), used for paired M1-vs-M0 comparisons and the representative-errors table T4.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

import continue_pretraining as cp  # also puts the course code on sys.path
import italian_suite

SRC = Path(__file__).resolve().parent
TASKS_DIR = SRC / "eval_tasks" / "registered"
DEFAULT_LOCK = SRC / "italian_benchmarks.lock.json"


def load_course_harness():
    """MiniPLEHarness from the unmodified course scripts/evaluate.py (loaded by path: no clash with other `evaluate`s)."""
    spec = importlib.util.spec_from_file_location("course_evaluate", cp.COURSE / "scripts" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MiniPLEHarness


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------------- dataset revision lock
def read_lock(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text())["datasets"] if path.exists() else {}


def write_lock(path: Path, datasets: dict[str, dict]) -> None:
    payload = {"note": "Hugging Face dataset commits used by eval_italian.py. Commit this file; do not edit by hand.",
               "datasets": dict(sorted(datasets.items()))}
    path.write_text(json.dumps(payload, indent=2) + "\n")


def hub_dataset_info(dataset: str) -> dict:
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(dataset)
    card = info.card_data.to_dict() if info.card_data is not None else {}
    return {"revision": info.sha, "license": card.get("license"), "gated": bool(getattr(info, "gated", False))}


def task_configs(tasks: list[str], manager, lock_path: Path, update_lock: bool, lookup=hub_dataset_info):
    """Load each task's YAML and pin its dataset to the locked revision."""
    from lm_eval.tasks._yaml_loader import load_yaml

    lock, changed, configs = read_lock(lock_path), False, {}
    for task in tasks:
        if task not in manager.task_index:
            raise KeyError(f"lm-eval does not know task {task}")
        cfg = load_yaml(manager.task_index[task].yaml_path, resolve_func=True)
        dataset = cfg["dataset_path"]
        if dataset not in lock:
            if not update_lock:
                raise RuntimeError(f"No pinned revision for {dataset}: run once with --update-lock (needs internet), "
                                   f"then commit {lock_path.name}")
            lock[dataset] = lookup(dataset)
            changed = True
            print(f"pinned {dataset} @ {lock[dataset]['revision']} (licence {lock[dataset]['license']})")
        cfg["dataset_kwargs"] = {**(cfg.get("dataset_kwargs") or {}), "revision": lock[dataset]["revision"]}
        configs[task] = cfg
    if changed:
        write_lock(lock_path, lock)
    return configs, {t: {"dataset": c["dataset_path"], **lock[c["dataset_path"]]} for t, c in configs.items()}


# ---------------------------------------------------------------------------------------------------------- scoring
def run_task(model, manager, task: str, cfg: dict, batch_size: int, limit: int | None, per_question: Path) -> dict:
    from lm_eval import simple_evaluate

    spec = italian_suite.spec_for(task)
    truncated_before, start = model.truncated, time.monotonic()
    result = simple_evaluate(
        model=model, tasks=[cfg], task_manager=manager, num_fewshot=0, batch_size=batch_size, limit=limit,
        log_samples=True, random_seed=0, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234,
    )
    metrics = result["results"][task]
    samples = result.get("samples", {}).get(task, [])
    with per_question.open("w") as stream:
        for row in samples:
            stream.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
    value, se = metrics.get(f"{spec.metric},none"), metrics.get(f"{spec.metric}_stderr,none")
    se = se if isinstance(se, (int, float)) and math.isfinite(se) else None
    return {
        "metric": spec.metric, "value": value, "se": se, "higher_is_better": spec.higher_is_better,
        "chance": spec.chance, "n": len(samples), "source": spec.source, "role": spec.role,
        "english_twin": spec.english_twin,
        "all_metrics": {k: v for k, v in metrics.items() if k not in {"alias", "name"}},
        "truncated_requests": model.truncated - truncated_before,
        "seconds": round(time.monotonic() - start, 1), "per_question_file": per_question.name,
    }


def aggregate(results: dict[str, dict]) -> dict[str, dict]:
    """Mean over prompt variants (Evalita-LLM style). Same items under every prompt, so no SE of the mean:
    report the per-prompt values and their range instead."""
    out = {}
    for name, members in italian_suite.AGGREGATES.items():
        values = [results[t]["value"] for t in members if t in results and results[t]["value"] is not None]
        if len(values) == len(members):
            out[name] = {"value": sum(values) / len(values), "min": min(values), "max": max(values),
                         "per_prompt": dict(zip(members, values)), "n_per_prompt": results[members[0]]["n"]}
    return out


# ------------------------------------------------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--suite", choices=sorted(italian_suite.SUITES), default="proposed")
    p.add_argument("--tasks", nargs="+", help="Only these tasks (must be in italian_suite.py)")
    p.add_argument("--out", type=Path, required=True, help="e.g. VariABleS_TrackF/results/m0/italian_benchmarks.json")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, help="Functional check only: first N items per task; never report")
    p.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    p.add_argument("--update-lock", action="store_true", help="Pin datasets missing from the lock (needs internet)")
    args = p.parse_args(argv)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        p.error("--batch-size and --limit must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    tasks = args.tasks or [spec.task for spec in italian_suite.SUITES[args.suite]]
    for task in tasks:
        italian_suite.spec_for(task)  # refuse anything outside the pre-registered suite
    torch.set_float32_matmul_precision("high")

    from lm_eval.tasks import TaskManager

    manager = TaskManager(include_path=str(TASKS_DIR))
    configs, revisions = task_configs(tasks, manager, args.lock, args.update_lock)
    model = load_course_harness()(args.checkpoint, cp.COURSE / "baselines" / "validation", args.batch_size)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_step": model.step, "suite": "custom" if args.tasks else args.suite,
        "suite_status": italian_suite.STATUS, "zero_shot": True, "limit": args.limit,
        "reportable": args.limit is None and italian_suite.STATUS == "frozen",
        "dataset_revisions": revisions,
        "environment": {"code_revision": cp.git_revision(), "torch": torch.__version__,
                        "lm_eval": cp.package_version("lm_eval"), "datasets": cp.package_version("datasets"),
                        "device": str(model.device),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        "batch_size": args.batch_size},
        "results": {}, "aggregates": {}, "errors": {},
    }
    for task in tasks:
        print(f"== {task}", flush=True)
        try:
            report["results"][task] = run_task(model, manager, task, configs[task], args.batch_size, args.limit,
                                               args.out.with_name(f"{args.out.stem}.{task}.jsonl"))
        except Exception as exc:  # keep going, record the failure honestly
            report["errors"][task] = f"{type(exc).__name__}: {exc}"
            print(f"!! {task} failed: {report['errors'][task]}", flush=True)
    report["aggregates"] = aggregate(report["results"])
    args.out.write_text(json.dumps(report, indent=1, default=str, ensure_ascii=False) + "\n")
    print_summary(report)
    print(f"\nwrote {args.out}")
    return report


def print_summary(report: dict) -> None:
    if not report["reportable"]:
        print("\n*** not reportable: --limit used or suite not frozen ***")
    print(f"\n{'task':34s} {'metric':10s} {'value':>8s} {'SE':>7s} {'chance':>7s} {'n':>6s}")
    for task, r in report["results"].items():
        val = "n/a" if r["value"] is None else f"{r['value']:.4f}"
        se = "" if r["se"] is None else f"{r['se']:.4f}"
        chance = "" if r["chance"] is None else f"{r['chance']:.2f}"
        print(f"{task:34s} {r['metric']:10s} {val:>8s} {se:>7s} {chance:>7s} {r['n']:>6d}")
    for name, a in report["aggregates"].items():
        print(f"{name:34s} {'acc mean':10s} {a['value']:>8.4f}  range {a['min']:.4f}-{a['max']:.4f}")
    for task, err in report["errors"].items():
        print(f"FAILED {task}: {err}")


if __name__ == "__main__":
    main()
