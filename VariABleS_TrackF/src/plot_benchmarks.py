"F4 (task 51): benchmark accuracy of M0, M1 and M2, with chance level and error bars."
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_runs import REF, SERIES, TEXT, sha256, style  # noqa: E402

M0_COLOUR = "#4d4d4d"  # the control is neutral; M1, M2 keep their colours from F1-F3
# The course's English tasks: display name, reported metric (as in REPORT.md), chance level.
ENGLISH_TASKS = {"hellaswag": ("HellaSwag", "acc_norm", 0.25), "piqa": ("PIQA", "acc", 0.5),
                 "arc_easy": ("ARC-Easy", "acc", 0.25), "arc_challenge": ("ARC-Challenge", "acc_norm", 0.25)}
ITALIAN_NAMES = {"multiblimp_ita": "MultiBLiMP-ita", "itabench_hellaswag_it-it": "HellaSwag-ita",
                 "itabench_piqa_it-it": "PIQA-ita", "evalita-mp_faq_prompt-1": "FAQ P1",
                 "evalita-mp_faq_prompt-2": "FAQ P2", "evalita-mp_faq_prompt-5": "FAQ P5",
                 "evalita-mp_faq_prompt-6": "FAQ P6"}
LANGUAGES = {"english": "English benchmarks (course tasks)", "italian": "Italian benchmarks"}


def task_scores(path: Path, language: str) -> dict[str, dict]:
    """task -> name, metric, chance, n, value, se for one evaluated checkpoint."""
    tasks = json.loads(path.read_text())["tasks"]
    out = {}
    for task, info in tasks.items():
        if language == "english":
            if task not in ENGLISH_TASKS:
                raise SystemExit(f"{path}: unknown English task {task!r}")
            name, metric, chance = ENGLISH_TASKS[task]
        else:
            name, metric, chance = ITALIAN_NAMES.get(task, task), info["primary_metric"], info["chance"]
        m = info["metrics"]
        out[task] = {"name": name, "metric": metric, "chance": chance, "n": m["sample_len"],
                     "value": m[f"{metric},none"], "se": m[f"{metric}_stderr,none"]}
    return out


def parse_specs(specs: list[str], language: str) -> list[tuple[str, Path, dict]]:
    runs = []
    for spec in specs or []:
        label, sep, path = spec.partition("=")
        if not sep or not label or not path:
            raise SystemExit(f"--{language} expects LABEL=PATH, got {spec!r}")
        runs.append((label, Path(path), task_scores(Path(path), language)))
    return runs


def arm_means(runs: list[tuple[str, Path, dict]]) -> dict[str, dict[str, dict]]:
    """label -> task -> mean over seeds, mean SE, seed values. Every file of an arm must hold the same tasks."""
    grouped: dict[str, list[dict]] = {}
    for label, _, scores in runs:
        grouped.setdefault(label, []).append(scores)
    means = {}
    for label, members in grouped.items():
        tasks = list(members[0])
        if any(list(m) != tasks for m in members):
            raise SystemExit(f"the files of {label!r} do not hold the same tasks")
        means[label] = {}
        for task in tasks:
            vals = [m[task]["value"] for m in members]
            info = members[0][task]
            means[label][task] = {**info, "n_runs": len(vals), "values": vals, "value": sum(vals) / len(vals),
                                  "se": sum(m[task]["se"] for m in members) / len(members)}
    return means


def colours(labels: list[str]) -> dict[str, str]:
    others = [label for label in labels if label != "M0"]
    if len(others) > len(SERIES):
        raise SystemExit(f"{len(others)} labels; at most {len(SERIES)}")
    return {label: (M0_COLOUR if label == "M0" else SERIES[others.index(label)]) for label in labels}


def draw_panel(ax, means: dict[str, dict[str, dict]], col: dict[str, str], title: str) -> None:
    labels = list(means)
    tasks = list(means[labels[0]])
    width = 0.8 / len(labels)
    for i, task in enumerate(tasks):
        for j, label in enumerate(labels):
            s = means[label][task]
            x = i - 0.4 + width * (j + 0.5)
            ax.bar(x, 100 * s["value"], width * 0.9, color=col[label], zorder=2)
            ax.errorbar(x, 100 * s["value"], yerr=200 * s["se"], color=TEXT, linewidth=1, capsize=2.5, zorder=3)
            if s["n_runs"] > 1:
                offsets = [width * 0.25 * (k - (s["n_runs"] - 1) / 2) for k in range(s["n_runs"])]
                ax.scatter([x + o for o in offsets], [100 * v for v in s["values"]], s=9, color="white",
                           edgecolor=TEXT, linewidth=0.6, zorder=4)
        chance = means[labels[0]][task]["chance"]
        ax.hlines(100 * chance, i - 0.45, i + 0.45, color=REF, linestyle="--", linewidth=1.2, zorder=5)
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([f"{means[labels[0]][t]['name']}\n{means[labels[0]][t]['metric']}, n={means[labels[0]][t]['n']:,}"
                        for t in tasks], fontsize=8)
    ax.set_ylim(0, 100)
    style(ax, "", "accuracy (%)")
    ax.grid(False, axis="x")
    ax.set_title(title, color=TEXT, loc="left", fontsize=10)


def write_points(per_language, out_dir: Path) -> Path:
    path = out_dir / "benchmark_points.csv"
    with path.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["language", "label", "file", "task", "name", "metric", "n", "chance", "value", "se"])
        for language, (runs, _) in per_language.items():
            for label, file, scores in runs:
                for task, s in scores.items():
                    w.writerow([language, label, str(file), task, s["name"], s["metric"], s["n"], s["chance"],
                                s["value"], s["se"]])
    return path


def write_means(per_language, out_dir: Path) -> Path:
    path = out_dir / "benchmark_means.csv"
    with path.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["language", "label", "task", "name", "metric", "n", "chance", "n_runs", "mean", "se_mean_of_runs",
                    "low_2se", "high_2se", "seed_values"])
        for language, (_, means) in per_language.items():
            for label, tasks in means.items():
                for task, s in tasks.items():
                    w.writerow([language, label, task, s["name"], s["metric"], s["n"], s["chance"], s["n_runs"],
                                s["value"], s["se"], s["value"] - 2 * s["se"], s["value"] + 2 * s["se"],
                                " ".join(f"{v:.6f}" for v in s["values"])])
    return path


def main(argv=None) -> list[Path]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--english", action="append", metavar="LABEL=PATH", help="eval_english_benchmarks.py JSON; repeat")
    p.add_argument("--italian", action="append", metavar="LABEL=PATH", help="eval_italian_benchmarks.py JSON; repeat")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--title-note", default="", help="Appended to the title")
    args = p.parse_args(argv)
    per_language = {}
    for language in LANGUAGES:
        runs = parse_specs(getattr(args, language), language)
        if runs:
            per_language[language] = (runs, arm_means(runs))
    if not per_language:
        raise SystemExit("give at least one --english or --italian file")
    labels = list(dict.fromkeys(label for runs, _ in per_language.values() for label, _, _ in runs))
    col = colours(labels)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    n_tasks = [len(next(iter(means.values()))) for _, means in per_language.values()]
    fig, axes = plt.subplots(len(per_language), 1, figsize=(max(7.0, 1.25 * max(n_tasks) + 1.5), 3.6 * len(per_language)),
                             squeeze=False)
    for ax, (language, (_, means)) in zip(axes[:, 0], per_language.items()):
        draw_panel(ax, means, col, LANGUAGES[language])
    handles = [plt.Rectangle((0, 0), 1, 1, color=col[label], label=label) for label in labels]
    handles += [plt.Line2D([], [], color=TEXT, linewidth=1, label="±2 standard errors"),
                plt.Line2D([], [], linestyle="none", marker="o", markersize=4, markerfacecolor="white",
                           markeredgecolor=TEXT, label="single seeds"),
                plt.Line2D([], [], color=REF, linestyle="--", linewidth=1.2, label="chance")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False,
               labelcolor=TEXT, fontsize=9)
    fig.suptitle(f"F4. Benchmark accuracy{args.title_note} (bars: mean over seeds)", color=TEXT, x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout()
    figures = [args.out_dir / "F4_benchmarks.png", args.out_dir / "F4_benchmarks.svg"]
    fig.savefig(figures[0], dpi=200, bbox_inches="tight")
    fig.savefig(figures[1], bbox_inches="tight")
    plt.close(fig)

    data = [write_points(per_language, args.out_dir), write_means(per_language, args.out_dir)]
    manifest = args.out_dir / "figures_benchmarks.json"
    manifest.write_text(json.dumps({
        "script": "VariABleS_TrackF/src/plot_benchmarks.py",
        "error_bars": "±2 standard errors over questions (lm-eval stderr; for an arm, the mean of its seeds' SEs)",
        "inputs": [{"language": language, "label": label, "file": str(file), "sha256": sha256(file)}
                   for language, (runs, _) in per_language.items() for label, file, _ in runs],
        "figures": {"F4_benchmarks": {"files": [f.name for f in figures], "data": [d.name for d in data]}},
    }, indent=1) + "\n")
    written = figures + data + [manifest]
    for path in written:
        print(path)
    return written


if __name__ == "__main__":
    main()