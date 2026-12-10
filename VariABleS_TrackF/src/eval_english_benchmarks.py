#!/usr/bin/env python3
"""Save per-question results for the course's original English benchmarks.

This wrapper imports the course's scripts/evaluate.py MiniPLEHarness, DATASETS,
YAML task definitions, and pinned dataset revisions unchanged. The only evaluation
option added is log_samples=True so the course harness writes per-question metrics.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from eval_italian_benchmarks import jsonable, sha256_file, write_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COURSE_DIR = REPO_ROOT / "miniple-challenge_original"
DEFAULT_TASKS = ["hellaswag", "piqa", "arc_easy", "arc_challenge"]
TASK_FAMILIES = {
    "hellaswag": "hellaswag",
    "piqa": "piqa",
    "arc_easy": "arc",
    "arc_challenge": "arc",
}


def load_course_evaluator(course_dir: Path):
    evaluate_file = course_dir / "scripts" / "evaluate.py"
    if not evaluate_file.is_file():
        raise FileNotFoundError(
            f"Course evaluator not found: {evaluate_file}. Initialise the course submodule first."
        )
    course_path = str(course_dir.resolve())
    if course_path not in sys.path:
        sys.path.insert(0, course_path)
    spec = importlib.util.spec_from_file_location("miniple_course_evaluate_for_english_logs", evaluate_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import course evaluator at {evaluate_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def per_question_row(task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    """Keep the harness sample intact; add only identifying metadata.

    Per-question metric fields (e.g. acc and acc_norm) are already emitted by
    lm-evaluation-harness's Task.process_results and are never recomputed here.
    """
    row = dict(sample)
    row["task"] = task_name
    row["benchmark_family"] = TASK_FAMILIES[task_name]
    row["language"] = "en"
    row["example_id"] = (sample.get("doc") or {}).get("id", sample.get("doc_id"))
    return jsonable(row)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Course data dir for the frozen tokenizer")
    parser.add_argument("--course-dir", type=Path, default=DEFAULT_COURSE_DIR)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "VariABleS_TrackF/results/english_benchmarks/m0.json",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Smoke test only; never report limited scores")
    parser.add_argument("--tasks", nargs="+", choices=DEFAULT_TASKS, default=DEFAULT_TASKS)
    return parser.parse_args(argv)


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("--batch-size and --limit must be positive")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.data_dir.is_dir():
        raise FileNotFoundError(args.data_dir)

    course_module = load_course_evaluator(args.course_dir)
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml
    import torch

    manager = TaskManager()
    configs = []
    for task_name in args.tasks:
        entry = manager.task_index.get(task_name)
        if entry is None or entry.yaml_path is None:
            raise KeyError(f"Course-pinned task {task_name!r} is not registered")
        config = load_yaml(entry.yaml_path, resolve_func=True)
        # Preserve the exact course-pinned revisions and task YAML scoring.
        config["dataset_kwargs"] = {"revision": course_module.DATASETS[task_name][1]}
        configs.append(config)

    torch.set_float32_matmul_precision("high")
    model = course_module.MiniPLEHarness(args.checkpoint, args.data_dir, args.batch_size)
    result = simple_evaluate(
        model=model,
        tasks=configs,
        task_manager=manager,
        num_fewshot=0,
        batch_size=args.batch_size,
        limit=args.limit,
        random_seed=0,
        numpy_random_seed=1234,
        torch_random_seed=1234,
        fewshot_random_seed=1234,
        log_samples=True,
    )
    if result is None:
        raise RuntimeError("Evaluation returned no result on this process")

    sample_dir = args.out.parent / f"{args.out.stem}_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    task_summaries: dict[str, Any] = {}
    for task_name in args.tasks:
        rows = [per_question_row(task_name, sample) for sample in result.get("samples", {}).get(task_name, [])]
        sample_path = sample_dir / f"{task_name}.jsonl"
        write_jsonl(sample_path, rows)
        aggregate = result.get("results", {}).get(task_name, {})
        task_summaries[task_name] = {
            "benchmark_family": TASK_FAMILIES[task_name],
            "language": "en",
            "dataset": course_module.DATASETS[task_name][0],
            "dataset_revision": course_module.DATASETS[task_name][1],
            "sample_len": aggregate.get("sample_len", len(rows)),
            "saved_rows": len(rows),
            "metrics": aggregate,
            "samples_file": sample_path.as_posix(),
        }

    report = {
        "checkpoint": args.checkpoint.as_posix(),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "step": model.step,
        "zero_shot": True,
        "fewshot": 0,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "seeds": {
            "random_seed": 0,
            "numpy_random_seed": 1234,
            "torch_random_seed": 1234,
            "fewshot_random_seed": 1234,
        },
        "course_evaluator": "miniple-challenge_original/scripts/evaluate.py",
        "course_evaluator_scoring": "unchanged; only log_samples=True is added",
        "harness_commit": "d6de81643928d653435c431bae19945d41d32520",
        "dataset_revisions": {course_module.DATASETS[t][0]: course_module.DATASETS[t][1] for t in args.tasks},
        "truncated_requests": model.truncated,
        "tasks": task_summaries,
        "sample_dir": sample_dir.as_posix(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(jsonable(report), indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps(jsonable(report), indent=2, ensure_ascii=False, default=str))
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.limit is not None:
        print("SMOKE TEST ONLY: do not report these limited scores.", file=sys.stderr)
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
