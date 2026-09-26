#!/usr/bin/env python
"""Teaser figure: learning-rate tuning cost across the three-stage pipeline.

Schematic (no run data is read): optimal learning rate against model width for
pretraining, SFT and RL (GRPO), under standard parameterization ("Standard") and
CompleteP ("Scaled"). Standard needs a learning-rate sweep at every width in every
stage; Scaled sweeps the smallest width once per stage and transfers the optimum.

Usage:
    python src/plot_teaser_pipeline.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import FancyArrowPatch

from plot_grpo_wide_lr_transfer import PAPER_STYLE

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "results/teaser"

WIDTHS = [512, 1024, 2048]
STAGES = ["Pretraining", "SFT", "RL (GRPO)"]

SWEEP_GRID = np.arange(-2, 3) * 0.8
BAND_HALF_HEIGHT = 2.05
BAND_COLOR = "#ebeae5"
GRID_POINT_EDGE = "0.5"
ARROW_COLOR = "0.45"
TEXT_COLOR = "0.2"
YLIM = (-3.6, 3.6)

ROWS = [
    {
        "title": "Standard",
        "subtitle": "parameterization",
        "description": "optimal LR shifts with width:\nre-tune every width\nat every stage",
        "color": "#c8553d",
        "optima": [1.0, 0.0, -1.0],
        "tuned": [0, 1, 2],
        "sweep_tag": None,
        "count": "9",
        "count_note": "3 stages × 3 widths\n(incl. the largest)",
    },
    {
        "title": "Scaled",
        "subtitle": "parameterization",
        "description": "optimal LR transfers across width:\ntune the smallest width once,\nreuse it at every stage",
        "color": "#2c7bb6",
        "optima": [0.0, 0.0, 0.0],
        "tuned": [0],
        "sweep_tag": "cheapest",
        "count": "3",
        "count_note": "3 stages × smallest\nwidth only",
    },
]


def draw_sweep(ax, x, y_opt, color):
    """Grid of candidate learning rates that had to be tried, plus the chosen optimum."""
    ax.plot([x, x], [y_opt - BAND_HALF_HEIGHT, y_opt + BAND_HALF_HEIGHT],
            color=BAND_COLOR, lw=13, solid_capstyle="round", zorder=1)
    ax.plot(np.full_like(SWEEP_GRID, x), y_opt + SWEEP_GRID, "o",
            mfc="white", mec=GRID_POINT_EDGE, ms=3.4, mew=0.7, zorder=3)
    ax.plot(x, y_opt, "o", color=color, ms=7.5, mec="white", mew=0.9, zorder=6)


def draw_transfer(ax, x_from, x_to, y, color):
    ax.annotate("", xy=(x_to, y), xytext=(x_from, y),
                arrowprops=dict(arrowstyle="-|>", ls="--", color=color, lw=1.2,
                                shrinkA=6, shrinkB=6, mutation_scale=10), zorder=4)
    ax.plot(x_to, y, "o", mfc="white", mec=color, ms=7.5, mew=1.5, zorder=6)


def draw_cell(ax, row, show_width_labels):
    xs = np.arange(len(WIDTHS))
    optima = row["optima"]
    tuned = set(row["tuned"])

    if len(tuned) == len(WIDTHS):
        ax.plot(xs, optima, ls=":", color=row["color"], lw=1.3, alpha=0.8, zorder=2)
    for i, x in enumerate(xs):
        if i in tuned:
            draw_sweep(ax, x, optima[i], row["color"])
            if row["sweep_tag"]:
                ax.text(x, optima[i] + BAND_HALF_HEIGHT + 0.45, row["sweep_tag"],
                        ha="center", va="bottom", fontsize=7, style="italic",
                        color=row["color"], zorder=7)
        else:
            draw_transfer(ax, xs[i - 1], x, optima[i], row["color"])

    ax.set_xlim(-0.7, len(WIDTHS) - 0.4)
    ax.set_ylim(*YLIM)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(w) for w in WIDTHS] if show_width_labels else [])
    ax.set_yticks(np.arange(-3, 4))
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.tick_params(axis="x", length=0, pad=4, labelsize=8)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_row_label(ax, row):
    ax.axis("off")
    ax.text(0.0, 0.66, row["title"], transform=ax.transAxes, ha="left", va="bottom",
            fontsize=12, fontweight="bold", color=row["color"])
    ax.text(0.0, 0.62, row["subtitle"], transform=ax.transAxes, ha="left", va="top",
            fontsize=9, color=row["color"])
    ax.text(0.0, 0.36, row["description"], transform=ax.transAxes, ha="left", va="top",
            fontsize=7.6, color=TEXT_COLOR, linespacing=1.35)


def draw_tally(ax, row):
    ax.axis("off")
    ax.text(0.5, 0.64, row["count"], transform=ax.transAxes, ha="center", va="center",
            fontsize=26, fontweight="bold", color=row["color"])
    ax.text(0.5, 0.39, "LR sweeps", transform=ax.transAxes, ha="center", va="center",
            fontsize=9.5, color=row["color"])
    ax.text(0.5, 0.26, row["count_note"], transform=ax.transAxes, ha="center", va="top",
            fontsize=7.5, color=TEXT_COLOR, linespacing=1.3)


def draw_pipeline_arrows(fig, cells):
    """Checkpoint hand-off between consecutive stages, once per row."""
    for row_cells in cells:
        for left, right in zip(row_cells[:-1], row_cells[1:]):
            lpos, rpos = left.get_position(), right.get_position()
            y = (lpos.y0 + lpos.y1) / 2
            fig.add_artist(FancyArrowPatch(
                (lpos.x1 + 0.006, y), (rpos.x0 - 0.004, y), transform=fig.transFigure,
                arrowstyle="-|>", mutation_scale=9, color=ARROW_COLOR, lw=1.0))


def legend_handles():
    swept = (Line2D([], [], color=BAND_COLOR, lw=9, solid_capstyle="round"),
             Line2D([], [], marker="o", ls="", mfc="white", mec=GRID_POINT_EDGE, ms=3.4, mew=0.7))
    optimum = Line2D([], [], marker="o", ls="", color="0.3", ms=7, mec="white", mew=0.9)
    transferred = (Line2D([], [], ls="--", color="0.3", lw=1.2),
                   Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", ms=7, mew=1.5))
    return ([swept, optimum, transferred],
            ["LR sweep (tuning cost)", "selected optimum $\\eta^*$",
             "transferred from smallest width (no tuning)"])


def build_figure():
    fig = plt.figure(figsize=(7.6, 4.05))
    grid = fig.add_gridspec(2, 5, width_ratios=[1.75, 1, 1, 1, 0.9],
                            left=0.01, right=0.99, top=0.885, bottom=0.26,
                            wspace=0.3, hspace=0.32)

    cells = []
    for r, row in enumerate(ROWS):
        draw_row_label(fig.add_subplot(grid[r, 0]), row)
        row_cells = []
        for c, stage in enumerate(STAGES):
            ax = fig.add_subplot(grid[r, c + 1])
            draw_cell(ax, row, show_width_labels=(r == len(ROWS) - 1))
            if r == 0:
                ax.set_title(stage, pad=8, fontsize=11)
            if c == 0:
                ax.set_ylabel("optimal LR $\\eta^*$", fontsize=9, labelpad=4)
            row_cells.append(ax)
        cells.append(row_cells)
        draw_tally(fig.add_subplot(grid[r, 4]), row)

    draw_pipeline_arrows(fig, cells)

    first, last = cells[-1][0].get_position(), cells[-1][-1].get_position()
    x_mid = (first.x0 + last.x1) / 2
    fig.text(x_mid, 0.175, "model width", ha="center", va="center", fontsize=10)
    fig.text(x_mid, 0.13, "cost of one LR sweep grows with width  \u27f6",
             ha="center", va="center", fontsize=7.5, color=TEXT_COLOR)

    handles, labels = legend_handles()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
               handlelength=2.4, columnspacing=1.6, fontsize=8)
    return fig


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PAPER_STYLE):
        fig = build_figure()
        for extension in ("pdf", "png", "svg"):
            fig.savefig(OUTPUT_DIR / f"teaser_pipeline.{extension}", dpi=300)
        plt.close(fig)
    print(f"saved {OUTPUT_DIR / 'teaser_pipeline'}.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()
