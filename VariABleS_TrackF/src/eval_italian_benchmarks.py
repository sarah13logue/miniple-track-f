#!/usr/bin/env python3
"""Evaluate the selected four-family Italian suite and save per-question results.

Uses the course-pinned lm-evaluation-harness and the course MiniPLEHarness.
All selected tasks are Italian, zero-shot, and retain the harness's own metrics.
The separate Task 33 wrapper evaluates the course's original English retention
suite and saves its per-question results without changing its scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

# Paths are resolved from the repository root, not the current working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COURSE_DIR = REPO_ROOT / "miniple-challenge_original"
CUSTOM_TASK_DIR = Path(__file__).resolve().parent / "eval_tasks"

HARNESS_COMMIT = "d6de81643928d653435c431bae19945d41d32520"
ITABENCH_COMMIT = "9e8bcd3cd8f77a81076a8c47f3ff7d67430bc2e9"

# Short Hub commit prefixes are resolved to a unique full SHA before each run;
# the resolved SHA is saved in the run manifest and applied to every task.
DATASET_PINS: dict[str, dict[str, str]] = {
    "multiblimp": {"revision_prefix": "de923ef", "repo_id": "jumelet/multiblimp"},
    "hellaswag": {
        "revision_prefix": "3677daa0f839db629f3f28fd59042970f6f6687c",
        "repo_id": "sapienzanlp/hellaswag_italian",
    },
    "piqa": {"revision_prefix": "6751d4e", "repo_id": "sapienzanlp/piqa_italian"},
    "evalita_faq": {
        "revision_prefix": "c78458ff3e660c06db8175550183cbe3febc39ae",
        "repo_id": "evalitahf/faq",
    },
}

BENCHMARK_FAMILIES: dict[str, dict[str, Any]] = {
    "multiblimp": {
        "description": "Italian grammatical acceptability from minimal pairs",
        "tasks": ["multiblimp_ita"],
        "dataset": "jumelet/multiblimp",
        "split": "train",
        "languages": {"multiblimp_ita": "it"},
        "expected_n": {"multiblimp_ita": 2999},
        "chance": 0.50,
        "primary_metric": "acc_norm",
        "metrics": ["acc", "acc_norm"],
    },
    "hellaswag": {
        "description": "Italian commonsense continuation selection (ITA-Bench)",
        "tasks": ["itabench_hellaswag_it-it"],
        "dataset": "sapienzanlp/hellaswag_italian",
        "split": "validation",
        "languages": {"itabench_hellaswag_it-it": "it"},
        "expected_n": {"itabench_hellaswag_it-it": 10007},
        "chance": 0.25,
        "primary_metric": "acc_norm",
        "metrics": ["acc", "acc_norm"],
    },
    "piqa": {
        "description": "Italian physical commonsense reasoning (ITA-Bench)",
        "tasks": ["itabench_piqa_it-it"],
        "dataset": "sapienzanlp/piqa_italian",
        "split": "validation",
        "languages": {"itabench_piqa_it-it": "it"},
        "expected_n": {"itabench_piqa_it-it": 1830},
        "chance": 0.50,
        "primary_metric": "acc_norm",
        "metrics": ["acc", "acc_norm"],
    },
    "evalita_faq": {
        "description": "Italian FAQ multiple choice, scored as full answer-text continuations",
        "tasks": [
            "evalita-mp_faq_prompt-1",
            "evalita-mp_faq_prompt-2",
            "evalita-mp_faq_prompt-5",
            "evalita-mp_faq_prompt-6",
        ],
        "dataset": "evalitahf/faq",
        "split": "test_1",
        "languages": {
            "evalita-mp_faq_prompt-1": "it",
            "evalita-mp_faq_prompt-2": "it",
            "evalita-mp_faq_prompt-5": "it",
            "evalita-mp_faq_prompt-6": "it",
        },
        "expected_n": {
            "evalita-mp_faq_prompt-1": 401,
            "evalita-mp_faq_prompt-2": 401,
            "evalita-mp_faq_prompt-5": 401,
            "evalita-mp_faq_prompt-6": 401,
        },
        "chance": 0.25,
        "primary_metric": "acc",
        "metrics": ["acc"],
        "prompt_variants": {
            "evalita-mp_faq_prompt-1": 1,
            "evalita-mp_faq_prompt-2": 2,
            "evalita-mp_faq_prompt-5": 5,
            "evalita-mp_faq_prompt-6": 6,
        },
        "scoring_note": (
            "Uses the course-pinned official Evalita FAQ task configs. Each selected prompt sets doc_to_choice to the four full "
            "answer texts in fields A-D and doc_to_target to the correct answer text. The model scores answer-text likelihoods, "
            "not A/B/C/D label continuations."
        ),
    },
}
TASK_ORDER = [task for family in BENCHMARK_FAMILIES.values() for task in family["tasks"]]
FAQ_PROMPT_TASKS = BENCHMARK_FAMILIES["evalita_faq"]["tasks"]
TASK_TO_FAMILY = {
    task: family_name
    for family_name, family in BENCHMARK_FAMILIES.items()
    for task in family["tasks"]
}
TASK_TO_LANGUAGE = {
    task: language
    for family in BENCHMARK_FAMILIES.values()
    for task, language in family["languages"].items()
}


def jsonable(value: Any) -> Any:
    """Convert common Python/numpy/path values to JSON-safe values."""
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "tolist"):
        try:
            return jsonable(value.tolist())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "item"):
        try:
            return jsonable(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(jsonable(row), ensure_ascii=False, default=str) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def target_index(target: Any, choices: list[str] | None = None) -> int | None:
    if hasattr(target, "item"):
        try:
            target = target.item()
        except (TypeError, ValueError):
            pass
    if choices is not None and isinstance(target, str):
        try:
            return choices.index(target)
        except ValueError:
            pass
    if isinstance(target, bool):
        return int(target)
    if isinstance(target, int):
        return target
    if isinstance(target, float) and target.is_integer():
        return int(target)
    if isinstance(target, str):
        stripped = target.strip()
        if stripped.isdigit():
            return int(stripped)
        if len(stripped) == 1 and stripped.upper() in "ABCD":
            return ord(stripped.upper()) - ord("A")
    return None


def choice_scores(responses: Any) -> list[float] | None:
    """Extract raw log-likelihoods from lm-eval multiple-choice responses."""
    if not isinstance(responses, (list, tuple)) or len(responses) < 2:
        return None
    scores: list[float] = []
    for response in responses:
        if not isinstance(response, (list, tuple)) or not response:
            return None
        try:
            scores.append(float(response[0]))
        except (TypeError, ValueError):
            return None
    return scores


def choice_texts(task_name: str, doc: dict[str, Any]) -> list[str]:
    if task_name.startswith("multiblimp_"):
        return [str(doc.get("sen", "")), str(doc.get("wrong_sen", ""))]
    if task_name.startswith("evalita-mp_faq_prompt-"):
        return [str(doc.get(key, "")) for key in "ABCD"]
    choices = doc.get("choices")
    return [str(choice) for choice in choices] if isinstance(choices, (list, tuple)) else []


def add_prediction_fields(task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    """Add readable choice metadata while retaining the harness's own metrics."""
    row = dict(sample)
    doc = sample.get("doc") or {}
    choices = choice_texts(task_name, doc)
    target = target_index(sample.get("target", doc.get("gold")), choices)
    scores = choice_scores(sample.get("filtered_resps"))
    predicted = max(range(len(scores)), key=scores.__getitem__) if scores else None
    row.update(
        {
            "task": task_name,
            "benchmark_family": TASK_TO_FAMILY.get(task_name),
            "language": TASK_TO_LANGUAGE.get(task_name),
            "example_id": doc.get("id", sample.get("doc_id")),
            "gold_choice_index": target,
            "predicted_choice_raw_loglikelihood_index": predicted,
            "gold_choice_text": choices[target] if target is not None and 0 <= target < len(choices) else None,
            "predicted_choice_text_raw_loglikelihood": (
                choices[predicted] if predicted is not None and predicted < len(choices) else None
            ),
            "predicted_choice_raw_loglikelihood_is_correct": (
                predicted == target if predicted is not None and target is not None else None
            ),
        }
    )
    prompt_match = re.search(r"(?:_p|prompt-)(\d+)$", task_name)
    if prompt_match:
        row["prompt_variant"] = int(prompt_match.group(1))
    return jsonable(row)


def metric_value(metrics: dict[str, Any], name: str) -> float | None:
    for key in (name, f"{name},none"):
        if key in metrics:
            try:
                return float(metrics[key])
            except (TypeError, ValueError):
                return None
    return None


def faq_prompt_macro_average(task_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Unweighted average across the four official prompt variants, not a pooled n."""
    per_prompt_acc = {
        task: metric_value(summary.get("metrics", {}), "acc")
        for task, summary in task_summaries.items()
    }
    values = [value for value in per_prompt_acc.values() if value is not None]
    return {
        "prompt_count": len(task_summaries),
        "unique_questions_per_prompt": 401,
        "prompt_evaluations": 401 * len(task_summaries),
        "macro_average_acc": sum(values) / len(values) if values else None,
        "per_prompt_acc": per_prompt_acc,
        "uncertainty_note": (
            "Each prompt variant uses the same 401 questions. Report prompt-specific standard errors; "
            "the prompt evaluations are repeated formulations, not independent samples."
        ),
    }


def resolve_dataset_revision(repo_id: str, revision_prefix: str) -> str:
    """Resolve a recorded short Hub SHA to one unique full dataset commit SHA."""
    if len(revision_prefix) == 40:
        return revision_prefix
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("huggingface_hub is required to resolve pinned dataset revisions") from exc
    matches = [
        commit.commit_id
        for commit in HfApi().list_repo_commits(repo_id=repo_id, repo_type="dataset")
        if commit.commit_id.startswith(revision_prefix)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one commit beginning {revision_prefix!r} for {repo_id}, found {len(matches)}. "
            "Update the pin only after checking the dataset history."
        )
    return matches[0]


def resolve_dataset_revisions(task_names: list[str]) -> dict[str, str]:
    """Resolve only the dataset revisions needed by the selected Italian tasks."""
    selected_families = {TASK_TO_FAMILY[name] for name in task_names}
    return {
        family_name: resolve_dataset_revision(
            DATASET_PINS[family_name]["repo_id"], DATASET_PINS[family_name]["revision_prefix"]
        )
        for family_name in BENCHMARK_FAMILIES
        if family_name in selected_families
    }


def load_course_evaluator(course_dir: Path):
    """Import the course evaluator module without editing the course submodule."""
    evaluate_file = course_dir / "scripts" / "evaluate.py"
    if not evaluate_file.is_file():
        raise FileNotFoundError(
            f"Course evaluator not found: {evaluate_file}. Initialise the course submodule first."
        )
    course_path = str(course_dir.resolve())
    if course_path not in sys.path:
        sys.path.insert(0, course_path)
    spec = importlib.util.spec_from_file_location("miniple_course_evaluate_for_track_f", evaluate_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import course evaluator at {evaluate_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_task_configs(task_names: list[str], manager: Any, revisions: dict[str, str]):
    from lm_eval.tasks._yaml_loader import load_yaml

    configs = []
    for task_name in task_names:
        entry = manager.task_index.get(task_name)
        if entry is None or entry.yaml_path is None:
            raise KeyError(f"Task {task_name!r} is not registered. Check the pinned harness and local task files.")
        config = load_yaml(entry.yaml_path, resolve_func=True)
        family_name = TASK_TO_FAMILY[task_name]
        config["dataset_kwargs"] = {"revision": revisions[family_name]}
        configs.append(config)
    return configs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Course data dir for the frozen tokenizer")
    parser.add_argument("--course-dir", type=Path, default=DEFAULT_COURSE_DIR)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "VariABleS_TrackF/results/italian_benchmarks/m0.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Smoke test only; never report limited scores")
    parser.add_argument("--tasks", nargs="+", choices=TASK_ORDER, default=TASK_ORDER)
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
    import torch

    manager = TaskManager(include_path=[str(CUSTOM_TASK_DIR)])
    missing = [task for task in args.tasks if task not in manager.task_index]
    if missing:
        raise RuntimeError(f"Pinned harness did not register selected tasks: {missing}")

    revisions = resolve_dataset_revisions(args.tasks)
    configs = _build_task_configs(args.tasks, manager, revisions)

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
    task_summaries: dict[str, dict[str, Any]] = {}
    for task_name in args.tasks:
        raw_samples = result.get("samples", {}).get(task_name, [])
        rows = [add_prediction_fields(task_name, sample) for sample in raw_samples]
        sample_path = sample_dir / f"{task_name}.jsonl"
        write_jsonl(sample_path, rows)
        family_name = TASK_TO_FAMILY[task_name]
        family = BENCHMARK_FAMILIES[family_name]
        aggregate = result.get("results", {}).get(task_name, {})
        task_summaries[task_name] = {
            "family": family_name,
            "language": TASK_TO_LANGUAGE[task_name],
            "dataset": family["dataset"],
            "split": family["split"],
            "expected_n": family["expected_n"][task_name],
            "sample_len": aggregate.get("sample_len", len(rows)),
            "saved_rows": len(rows),
            "chance": family["chance"],
            "primary_metric": family["primary_metric"],
            "metrics": aggregate,
            "samples_file": sample_path.as_posix(),
        }
        if task_name in family.get("prompt_variants", {}):
            task_summaries[task_name]["prompt_variant"] = family["prompt_variants"][task_name]

    family_summaries: dict[str, dict[str, Any]] = {}
    for family_name, family in BENCHMARK_FAMILIES.items():
        selected = {task: task_summaries[task] for task in family["tasks"] if task in task_summaries}
        if selected:
            family_summaries[family_name] = {
                "description": family["description"],
                "dataset": family["dataset"],
                "split": family["split"],
                "chance": family["chance"],
                "primary_metric": family["primary_metric"],
                "tasks": selected,
            }
            if "scoring_note" in family:
                family_summaries[family_name]["scoring_note"] = family["scoring_note"]
    if all(task in task_summaries for task in FAQ_PROMPT_TASKS):
        family_summaries["evalita_faq"]["prompt_macro_average"] = faq_prompt_macro_average(
            {task: task_summaries[task] for task in FAQ_PROMPT_TASKS}
        )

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
        "harness_commit": HARNESS_COMMIT,
        "ita_bench_commit": ITABENCH_COMMIT,
        "dataset_revisions": revisions,
        "truncated_requests": model.truncated,
        "tasks": task_summaries,
        "benchmark_families": family_summaries,
        "sample_dir": sample_dir.as_posix(),
        "note": "Task 32 contains only the selected Italian tasks. Use full runs (limit=null) for reported results; Task 33 separately logs the course's English retention benchmarks.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(jsonable(report), indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps(jsonable(report), indent=2, ensure_ascii=False, default=str))
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.limit is not None:
        print("SMOKE TEST ONLY: do not report limited scores.", file=sys.stderr)
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
