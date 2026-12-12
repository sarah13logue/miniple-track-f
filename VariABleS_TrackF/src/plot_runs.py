from __future__ import annotations
import csv
import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ENGLISH_3B_REFERENCE = 3.0082439556717873  # course 3B control, frozen English validation CE (docs/BASELINE.md)

# Categorical slots in fixed order (validated reference palette); text and axes in neutral inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
METRICS = {"ce": ("ce", "cross-entropy (nats/token)"), "bpb": ("bits_per_byte", "bits per byte")}
SPLITS = {"italian_dev": "Italian dev", "english_val": "English validation"}


@dataclass 
class Run:
        label: str
        path: Path
        evals: list[dict] = field(default_factory=list)
        trains: list[dict] = field(default_factory=list)
        start: dict = field(default_factory=dict)
        complete: dict | None = None

        @property
        def args(self) -> dict:
            return self.start.get("args",{})

        @property
        def tokens_per_update(self) -> int | None:
            a = self.args
            if all(k in a for k in ("micro_batch", "seq_len", "grad_accum")):
                return a["micro_batch"] * a["seq_len"] * a["grad_accum"]
            return None


        def schedule_updates(self) -> tuple[int, int] | None:
            """(end of warmup, start of cooldown) in updates, computed exactly as continue_pretraining.py does."""
            tpu, a = self.tokens_per_update, self.args
            if not tpu or not all(k in a for k in ("total_tokens", "warmup_tokens", "decay_tokens")):
                return None
            total = a["total_tokens"] // tpu
            warmup = max(1, math.ceil(a["warmup_tokens"] / tpu))
            return warmup, total - a["decay_tokens"] // tpu

        @property
        def eval_sequences(self) -> int | None:
             return self.args.get("eval_sequences")


def load_run(label: str, path: Path) -> Run:
    run = Run(label, path)
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            event = row.get("event")
            if event == "eval":
                run.evals.append(row)
            elif event == "train":
                run.trains.append(row)
            elif event == "start":
                run.start = row
            elif event == "complete":
                run.complete = row
    if not run.evals:
        raise ValueError(f"{path} has no eval events")
    run.evals.sort(key=lambda r: r["tokens"])
    run.trains.sort(key=lambda r: r["tokens"])
    return run


def parse_run_args(specs: list[str]) -> list[Run]:
    runs = []
    for spec in specs:
        label, sep, path = spec.partition("=")
        if not sep or not label or not path:
            raise SystemExit(f"--run expects LABEL=PATH, got {spec!r}")
        runs.append(load_run(label, Path(path)))
    return runs


def arms(runs: list[Run]) -> dict[str, list[Run]]:
    """Runs grouped by label, in first-appearance order (stable colours across figures)."""
    grouped: dict[str, list[Run]] = {}
    for run in runs:
        grouped.setdefault(run.label, []).append(run)
    if len(grouped) > len(SERIES):
        raise SystemExit(f"{len(grouped)} labels; at most {len(SERIES)} (give seeds of one arm the same label)")
    return grouped


def colours(runs: list[Run]) -> dict[str, str]:
    return {label: SERIES[i] for i, label in enumerate(arms(runs))}


def arm_name(label: str, members: list[Run]) -> str:
    return label if len(members) == 1 else f"{label} (mean of {len(members)} runs)"


# --------------------------------------------------------------------------------------------- data extraction
def series(run: Run, split: str, key: str) -> dict[int, float]:
    """tokens -> value for one evaluated set."""
    return {row["tokens"]: row[split][key] for row in run.evals
            if split in row and row[split].get(key) is not None}


def train_series(run: Run, key: str) -> dict[int, float]:
    return {row["tokens"]: row[key] for row in run.trains if row.get(key) is not None}


def mean_series(per_run: list[dict[int, float]]) -> dict[int, float]:
    """Mean over runs at the token counts every run has (seeds of one arm share their evaluation points)."""
    common = set.intersection(*(set(s) for s in per_run)) if per_run else set()
    return {t: sum(s[t] for s in per_run) / len(per_run) for t in sorted(common)}


def shared(values: list):
    values = set(values)
    return values.pop() if len(values) == 1 and None not in values else None


def m0_value(runs: list[Run], split: str, key: str) -> float | None:
    """Step-0 evaluation (= M0) if all runs agree on it to 1e-4 (GPU rounding), else None. Returns their mean."""
    starts = [series(r, split, key).get(0) for r in runs]
    if None in starts or max(starts) - min(starts) > 1e-4:
        return None
    return sum(starts) / len(starts)


# ----------------------------------------------------------------------------------------------------- drawing
def style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2)


def legend_below(fig, grouped: dict[str, list[Run]], col: dict[str, str], schedule=None) -> None:
    """One legend under the panels, so it never covers a curve; names the schedule lines too."""
    handles = [plt.Line2D([], [], color=col[label], linewidth=2.5, label=arm_name(label, members))
               for label, members in grouped.items()]
    if any(len(m) > 1 for m in grouped.values()):
        handles.append(plt.Line2D([], [], color=REF, linewidth=1, alpha=0.6, label="single runs (thin)"))
    if schedule:
        handles.append(plt.Line2D([], [], color=REF, linestyle=":", linewidth=1.2,
                                  label=f"end of warmup (update {schedule[0]:,})"))
        handles.append(plt.Line2D([], [], color=REF, linestyle="-.", linewidth=1.2,
                                  label=f"start of cooldown (update {schedule[1]:,})"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), 3),
               frameon=False, labelcolor=TEXT)


def draw_arm_curves(ax, grouped, col, getter, markers: bool) -> None:
    """Thin line per run, thick mean per arm (or one normal line when an arm has a single run)."""
    for label, members in grouped.items():
        per_run = [getter(r) for r in members]
        if len(members) == 1:
            s = per_run[0]
            ax.plot([t / 1e6 for t in s], list(s.values()), color=col[label], linewidth=2,
                    marker="o" if markers else None, markersize=3.5, markeredgecolor="white", markeredgewidth=0.8)
            continue
        for s in per_run:
            ax.plot([t / 1e6 for t in s], list(s.values()), color=col[label], linewidth=1, alpha=0.45)
        mean = mean_series(per_run)
        ax.plot([t / 1e6 for t in mean], list(mean.values()), color=col[label], linewidth=2.5)


def mark_schedule(ax, runs: list[Run]) -> tuple[int, int] | None:
    """Vertical lines at the end of warmup and the start of cooldown; the legend names them (no text over the data)."""
    updates = shared([r.schedule_updates() for r in runs])
    tpu = shared([r.tokens_per_update for r in runs])
    if not updates or not tpu:
        return None
    ax.axvline(updates[0] * tpu / 1e6, color=REF, linestyle=":", linewidth=1.2)
    ax.axvline(updates[1] * tpu / 1e6, color=REF, linestyle="-.", linewidth=1.2)
    return updates


def protocol(runs: list[Run]) -> str:
    n = shared([r.eval_sequences for r in runs])
    return f"first {n} sequences" if n else "in-run evaluation"


def save(fig, out_dir: Path, name: str) -> list[Path]:
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.svg"]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def figure_f1(runs, col, metric, out_dir, title_note) -> list[Path]:
    """P3: English CE on x, Italian dev CE on y (layout of fixed_context.md)."""
    key, unit = METRICS[metric]
    grouped = arms(runs)
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    for label, members in grouped.items():
        thin = len(members) > 1
        for run in members:
            it, en = series(run, "italian_dev", key), series(run, "english_val", key)
            common = sorted(set(it) & set(en))
            xs, ys = [en[t] for t in common], [it[t] for t in common]
            ax.plot(xs, ys, color=col[label], linewidth=1 if thin else 2, alpha=0.55 if thin else 1, zorder=3)
            ax.scatter([xs[-1]], [ys[-1]], s=40, color=col[label], edgecolor="white", linewidth=1, zorder=4)
    ax.margins(x=0.08, y=0.08)
    x0, y0 = m0_value(runs, "english_val", key), m0_value(runs, "italian_dev", key)
    if x0 is not None and y0 is not None:
        ax.scatter([x0], [y0], s=70, color=TEXT, zorder=5)
        ax.annotate("M0 (start)", (x0, y0), xytext=(10, 0), textcoords="offset points", va="center", color=TEXT)
    if metric == "ce":
        ax.axvline(ENGLISH_3B_REFERENCE, color=REF, linestyle="--", linewidth=1)
        ax.annotate("English 3B reference (3.008)", (ENGLISH_3B_REFERENCE, 0), xycoords=("data", "axes fraction"),
                    xytext=(4, 4), textcoords="offset points", va="bottom", color=TEXT_2, fontsize=8)
    proto = protocol(runs)
    style(ax, f"English validation {unit}", f"Italian dev {unit}")
    ax.set_title(f"F1 / P3. Italian gain vs English forgetting{title_note}\n{proto}; lower is better on both axes",
                 color=TEXT, loc="left", fontsize=10.5)
    handles = [plt.Line2D([], [], color=col[l], marker="o", linewidth=2, label=l + ("" if len(m) == 1 else f" ({len(m)} runs)"))
               for l, m in grouped.items()]
    ax.legend(handles=handles, frameon=False, labelcolor=TEXT, loc="upper right")
    return save(fig, out_dir, "F1_P3_tradeoff")


def figure_f2(runs, col, metric, out_dir, title_note) -> list[Path]:
    """P1 and P2: Italian dev and English validation CE against consumed tokens."""
    key, unit = METRICS[metric]
    grouped = arms(runs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    proto = protocol(runs)
    marked = None
    for ax, split in zip(axes, SPLITS):
        draw_arm_curves(ax, grouped, col, lambda r, s=split: series(r, s, key), markers=True)
        start = m0_value(runs, split, key)
        if start is not None:
            ax.scatter([0], [start], s=55, color=TEXT, zorder=5)
            ax.annotate("M0", (0, start), xytext=(6, 6), textcoords="offset points", color=TEXT, fontsize=8)
        ax.set_xscale("symlog", linthresh=10)
        marked = mark_schedule(ax, runs)
        style(ax, "consumed training tokens (millions; linear below 10M, log above)", f"{SPLITS[split]} {unit}")
        ax.set_title(f"{'P1' if split == 'italian_dev' else 'P2'}. {SPLITS[split]} ({proto})", color=TEXT,
                     loc="left", fontsize=10)
    if metric == "ce":
        en_start = m0_value(runs, "english_val", key)
        axes[1].axhline(ENGLISH_3B_REFERENCE, color=REF, linestyle="--", linewidth=1)
        axes[1].annotate("3B reference 3.008", (0, ENGLISH_3B_REFERENCE), xycoords=("axes fraction", "data"),
                         xytext=(4, 4), textcoords="offset points", ha="left", fontsize=8, color=TEXT_2)
        if en_start is not None:
            axes[1].axhline(en_start, color=TEXT, linestyle=(0, (1, 3)), linewidth=1)
            axes[1].annotate(f"M0 {en_start:.3f}", (1, en_start), xycoords=("axes fraction", "data"),
                             xytext=(-4, -10), textcoords="offset points", ha="right", fontsize=8, color=TEXT_2)
    legend_below(fig, grouped, col, schedule=marked)
    note = "" if marked else " (runs differ in schedule: phases not marked)"
    fig.suptitle(f"F2 / P1-P2. Learning curves{title_note}{note}", color=TEXT, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return save(fig, out_dir, "F2_P1_P2_learning_curves")


def figure_f3(runs, col, out_dir, title_note) -> list[Path]:
    """P4: training loss on Italian and on English replay micro-batches."""
    grouped = arms(runs)
    has_english = any(row.get("loss_english") is not None for run in runs for row in run.trains)
    panels = [("loss_italian", "Italian micro-batches")]
    if has_english:
        panels.append(("loss_english", "English replay micro-batches"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.0), sharex=True, squeeze=False)
    marked = None
    for ax, (key, name) in zip(axes[0], panels):
        with_data = {label: [r for r in members if train_series(r, key)] for label, members in grouped.items()}
        with_data = {label: members for label, members in with_data.items() if members}
        draw_arm_curves(ax, with_data, col, lambda r, k=key: train_series(r, k), markers=False)
        marked = mark_schedule(ax, [r for members in with_data.values() for r in members]) or marked
        style(ax, "consumed training tokens (millions)", "training loss (nats/token)")
        ax.set_title(name, color=TEXT, loc="left", fontsize=10)
    legend_below(fig, grouped, col, schedule=marked)
    fig.suptitle(f"F3 / P4. Training objective by data type{title_note}"
                 + ("" if has_english else " (no English replay in these runs)"),
                 color=TEXT, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return save(fig, out_dir, "F3_P4_training_loss_by_language")


# -------------------------------------------------------------------------------------------- underlying data
def write_eval_points(runs, out_dir: Path) -> Path:
    path = out_dir / "eval_points.csv"
    with path.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["label", "metrics_file", "step", "tokens", "italian_tokens", "english_tokens", "italian_dev_ce",
                    "italian_dev_bpb", "english_val_ce", "english_val_bpb"])
        for run in runs:
            for row in run.evals:
                it, en = row.get("italian_dev", {}), row.get("english_val", {})
                w.writerow([run.label, str(run.path), row.get("step"), row["tokens"], row.get("italian_tokens"),
                            row.get("english_tokens"), it.get("ce"), it.get("bits_per_byte"), en.get("ce"),
                            en.get("bits_per_byte")])
    return path


def write_arm_means(runs, metric, out_dir: Path) -> Path:
    key = METRICS[metric][0]
    path = out_dir / "arm_means.csv"
    with path.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["label", "n_runs", "tokens", f"italian_dev_{metric}_mean", f"english_val_{metric}_mean"])
        for label, members in arms(runs).items():
            it = mean_series([series(r, "italian_dev", key) for r in members])
            en = mean_series([series(r, "english_val", key) for r in members])
            for t in sorted(set(it) & set(en)):
                w.writerow([label, len(members), t, it[t], en[t]])
    return path


def write_train_points(runs, out_dir: Path) -> Path:
    path = out_dir / "train_points.csv"
    with path.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["label", "metrics_file", "step", "tokens", "loss_italian", "loss_english"])
        for run in runs:
            for row in run.trains:
                w.writerow([run.label, str(run.path), row.get("step"), row["tokens"], row.get("loss_italian"),
                            row.get("loss_english")])
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(runs, figures: dict[str, list[Path]], data: dict[str, Path], metric, out_dir: Path) -> Path:
    path = out_dir / "figures.json"
    payload = {
        "script": "VariABleS_TrackF/src/plot_runs.py",
        "metric": metric,
        "inputs": [{"label": r.label, "metrics_file": str(r.path), "sha256": sha256(r.path),
                    "complete": r.complete is not None, "evaluations": len(r.evals)} for r in runs],
        "figures": {name: {"files": [p.name for p in files], "data": [data[d].name for d in deps]}
                    for name, (files, deps) in figures.items()},
    }
    path.write_text(json.dumps(payload, indent=1) + "\n")
    return path


def main(argv=None) -> list[Path]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="LABEL=PATH",
                   help="A run's metrics.jsonl; repeat. Same LABEL = same arm (e.g. the seeds of M1)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--metric", choices=sorted(METRICS), default="ce", help="F1/F2 metric (default: ce)")
    p.add_argument("--title-note", default="", help="Appended to titles, e.g. ' (pilots, 40M tokens)'")
    args = p.parse_args(argv)
    runs = parse_run_args(args.run)
    col = colours(runs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = {"eval": write_eval_points(runs, args.out_dir), "means": write_arm_means(runs, args.metric, args.out_dir),
            "train": write_train_points(runs, args.out_dir)}
    figures = {
        "F1_P3_tradeoff": (figure_f1(runs, col, args.metric, args.out_dir, args.title_note), ["eval"]),
        "F2_P1_P2_learning_curves": (figure_f2(runs, col, args.metric, args.out_dir, args.title_note),
                                     ["eval", "means"]),
        "F3_P4_training_loss_by_language": (figure_f3(runs, col, args.out_dir, args.title_note), ["train"]),
    }
    manifest = write_manifest(runs, figures, data, args.metric, args.out_dir)
    written = [p for files, _ in figures.values() for p in files] + list(data.values()) + [manifest]
    for path in written:
        print(path)
    return written

if __name__ == "__main__":
    main()