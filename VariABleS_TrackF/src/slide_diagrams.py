"""Slide graphics: the experiment design, the Italian data pipeline and the LR pilots.

Numbers come from data/italian_v1/metadata.json and planning/dynamic_context.md (decisions of 8 and 10 Dec).
Run from the repo root: python VariABleS_TrackF/src/slide_diagrams.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "diagrams"
plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]

INK, MUTED = "#1F2937", "#6B7280"
GREY, GREY_BG = "#6B7280", "#F3F4F6"
BLUE, BLUE_BG = "#2563EB", "#DBEAFE"
ORANGE, ORANGE_BG = "#EA580C", "#FFEDD5"


def canvas():
    fig = plt.figure(figsize=(16, 9), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    return fig, ax


def card(ax, x, y, w, h, face, edge, lw=2.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                facecolor=face, edgecolor=edge, linewidth=lw))


def arrow(ax, a, b, color=MUTED, rad=0.0, lw=3, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=28, color=color, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def experiment():
    fig, ax = canvas()
    # M0
    card(ax, 0.7, 3.4, 3.4, 2.4, GREY_BG, GREY)
    ax.text(2.4, 5.0, "M0", ha="center", va="center", fontsize=44, weight="bold", color=INK)
    ax.text(2.4, 4.05, "English model", ha="center", va="center", fontsize=20, color=MUTED)
    # fork
    arrow(ax, (4.25, 4.9), (6.35, 6.55), rad=-0.15)
    arrow(ax, (4.25, 4.3), (6.35, 2.65), rad=0.15)
    ax.text(5.05, 4.6, "+500M\ntokens", ha="center", va="center", fontsize=17, color=MUTED, linespacing=1.3)

    def run(y, name, sub, italian_share):
        card(ax, 6.5, y, 5.2, 2.2, "white", BLUE)
        ax.text(6.95, y + 1.5, name, ha="left", va="center", fontsize=40, weight="bold", color=INK)
        ax.text(8.45, y + 1.5, sub, ha="left", va="center", fontsize=20, color=MUTED)
        bx, by, bw, bh = 6.95, y + 0.4, 4.3, 0.5
        ax.add_patch(FancyBboxPatch((bx, by), bw * italian_share, bh, boxstyle="square,pad=0",
                                    facecolor=BLUE, edgecolor="none"))
        if italian_share < 1:
            ax.add_patch(FancyBboxPatch((bx + bw * italian_share, by), bw * (1 - italian_share), bh,
                                        boxstyle="square,pad=0", facecolor=ORANGE, edgecolor="none"))
        ax.text(bx + 0.15, by + bh / 2, f"Italian {int(italian_share * 100)}%", ha="left", va="center",
                fontsize=15, color="white", weight="bold")
        if italian_share < 1:
            ax.text(bx + bw - 0.12, by + bh / 2, f"{int(round((1 - italian_share) * 100))}%", ha="right",
                    va="center", fontsize=15, color="white", weight="bold")

    run(5.6, "M1", "Italian only", 1.0)
    run(1.5, "M2", "+ English replay", 0.8)

    # tests
    ax.text(14.15, 7.95, "Same 4 tests\non M0, M1, M2", ha="center", va="center", fontsize=18,
            color=INK, weight="bold", linespacing=1.3)
    tests = [("Italian", "loss", BLUE, BLUE_BG), ("Italian", "benchmarks", BLUE, BLUE_BG),
             ("English", "loss", ORANGE, ORANGE_BG), ("English", "benchmarks", ORANGE, ORANGE_BG)]
    for i, (lang, what, c, bg) in enumerate(tests):
        y = 6.2 - i * 1.45
        card(ax, 12.75, y, 2.8, 1.1, bg, bg, lw=0)
        ax.text(14.15, y + 0.72, lang, ha="center", va="center", fontsize=15, color=c, weight="bold")
        ax.text(14.15, y + 0.32, what, ha="center", va="center", fontsize=17, color=INK)
    ax.plot([12.45, 12.45], [1.85, 7.3], color="#D1D5DB", linewidth=2)
    fig.savefig(OUT / "slide_experiment.png", facecolor="white")
    plt.close(fig)


def pipeline():
    fig, ax = canvas()
    steps = [("FineWeb-2", "Italian web text", "700k documents"),
             ("Deduplicate", "exact copies", "0 found"),
             ("Split", "by whole document", "no overlap"),
             ("Tokenize", "course tokenizer", "32k vocabulary")]
    xs = [2.0, 6.0, 10.0, 14.0]
    for i, (x, (head, sub, stat)) in enumerate(zip(xs, steps)):
        ax.add_patch(Circle((x, 6.6), 0.75, facecolor=BLUE, edgecolor="none"))
        ax.text(x, 6.6, str(i + 1), ha="center", va="center", fontsize=30, color="white", weight="bold")
        ax.text(x, 5.35, head, ha="center", va="center", fontsize=24, color=INK, weight="bold")
        ax.text(x, 4.8, sub, ha="center", va="center", fontsize=16, color=MUTED)
        ax.text(x, 4.3, stat, ha="center", va="center", fontsize=16, color=BLUE, weight="bold")
        if i < 3:
            arrow(ax, (x + 1.0, 6.6), (xs[i + 1] - 1.0, 6.6), color="#9CA3AF", lw=3)

    # output split, drawn to scale: train 831M, dev 5.0M, test 5.0M tokens
    train, dev, test = 831.4, 5.0, 5.0
    x0, w, y, h = 1.0, 14.0, 1.7, 1.0
    total = train + dev + test
    tw = w * train / total
    sliver = max(w * dev / total, 0.12)  # shortcut: dev/test widened to stay visible (true width ~0.08)
    ax.add_patch(FancyBboxPatch((x0, y), tw - 2 * sliver, h, boxstyle="square,pad=0", facecolor=BLUE, edgecolor="none"))
    ax.add_patch(FancyBboxPatch((x0 + tw - 2 * sliver, y), 2 * sliver, h, boxstyle="square,pad=0",
                                facecolor="#F59E0B", edgecolor="none"))
    ax.add_patch(FancyBboxPatch((x0 + tw, y), 2 * sliver, h, boxstyle="square,pad=0",
                                facecolor="#DC2626", edgecolor="none"))
    ax.text(x0 + 0.3, y + h / 2, "train  ·  831M tokens", ha="left", va="center", fontsize=22,
            color="white", weight="bold")
    ax.annotate("dev  5M\nfor decisions", xy=(x0 + tw - sliver, y + h), xytext=(12.2, 3.35), ha="center",
                va="center", fontsize=15, color="#B45309", weight="bold", linespacing=1.3,
                arrowprops=dict(arrowstyle="-", color="#B45309", lw=1.5))
    ax.annotate("test  5M\nused once", xy=(x0 + tw + sliver, y + h), xytext=(14.6, 3.35), ha="center",
                va="center", fontsize=15, color="#B91C1C", weight="bold", linespacing=1.3,
                arrowprops=dict(arrowstyle="-", color="#B91C1C", lw=1.5))
    fig.savefig(OUT / "slide_data_pipeline.png", facecolor="white")
    plt.close(fig)


def pilots():
    """LR pilots, ledger rows 11-14: 40M Italian tokens each, seed 1337. Sized for a one-third-width slide card."""
    pts = [("Start", 4.161, 2.800, GREY), ("1×", 2.382, 4.034, MUTED),
           ("0.3×", 2.547, 3.315, BLUE), ("0.1×", 2.857, 3.033, MUTED)]
    fig, ax = plt.subplots(figsize=(6, 6.4), dpi=200)
    ax.axhline(3.008, color=ORANGE, lw=2.5, ls="--", zorder=1)
    ax.text(2.2, 2.98, "3B model", color=ORANGE, fontsize=20, ha="right", va="top")
    for name, it, en, c in pts:
        big = c == BLUE
        ax.scatter(it, en, s=650 if big else 330, color=c, zorder=3, edgecolor="white", linewidth=2)
        ax.annotate(name, (it, en), xytext=(0, 22), textcoords="offset points", ha="center",
                    fontsize=26 if big else 22, color=c if big else INK, weight="bold")
    ax.set_xlim(4.4, 2.1)  # reversed: right = Italian learned more
    ax.set_ylim(2.65, 4.3)
    ax.set_xticks([4.0, 3.0, 2.5])
    ax.set_yticks([3.0, 3.5, 4.0])
    ax.set_xlabel("Italian loss (lower = better)", fontsize=21, color=INK, labelpad=8)
    ax.set_ylabel("English loss (lower = better)", fontsize=21, color=INK, labelpad=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=18)
    ax.set_facecolor("none")
    fig.tight_layout()
    fig.savefig(OUT / "slide_lr_pilots.png", transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    experiment()
    pipeline()
    pilots()
    print(f"saved to {OUT}")
