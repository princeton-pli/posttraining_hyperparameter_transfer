#!/usr/bin/env python
"""Paper-style GRPO clip-coefficient (epsilon) transfer panels.

Clip analogue of the width LR-transfer figures (plot_grpo_wide_lr_transfer.py /
plot_grpo_gsm8k_depth_transfer_panels.py): evaluation reward against the GRPO clip
coefficient epsilon, one curve per width, "Standard" and "Scaled" panels side by
side, viridis palette, log2 axis.  The GRPO learning rate is fixed per width at
the LR-sweep optimum (see plot_grpo_clip_transfer.py, which builds the CSVs).

Data sources (no run logs are reprocessed):
  - results/grpo_gsm8k_aug_clip_transfer/summary.csv
  - results/grpo_numina_clip_transfer/summary.csv
  - results/grpo_{kodcode,wikisql,if}_clip_transfer/summary.csv
    one row per (parameterization, width, series, epsilon).  NuminaMath-CoT width
    2048 under CompleteP has two series: the LR-sweep optimum 2^-12 (main) and a
    matched-lr control at 2^-13.  Only the 2^-13 series is drawn, so every
    properly scaled width shares the same learning rate.

A task may zoom the shared y axis ("ylim"); a run whose reward falls below the
floor (a collapse) is drawn at the floor with an "x", as are runs the summary
flags as collapsed.

Usage:
    python src/plot_grpo_clip_transfer_panels.py [--metric late|final|best] [--task gsm8k|numina|kodcode|wikisql|if]
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator, NullLocator

from plot_grpo_wide_lr_transfer import PAPER_STYLE

REPO_ROOT = Path(__file__).resolve().parents[1]
PANELS = [("baseline", "Standard"), ("completep", "Scaled")]
METRIC_COLUMN = {"late": "late_eval_reward", "final": "final_eval_reward", "best": "best_eval_reward"}
METRIC_LABEL = {"late": "mean of last two evals", "final": "final eval", "best": "best eval"}
TASKS = {
    "gsm8k": {
        "title": "GSM8k-Aug",
        "summary": REPO_ROOT / "results/grpo_gsm8k_aug_clip_transfer/summary.csv",
        "series": {},                      # main series everywhere
        "legend_loc": "lower left",
        "ylim": (0.2, 0.4),                # curves sit in a narrow band; zoom the shared y axis
    },
    "numina": {
        "title": "NuminaMath-CoT",
        "summary": REPO_ROOT / "results/grpo_numina_clip_transfer/summary.csv",
        # (parameterization, width) -> series label to draw instead of the main series.
        "series": {("completep", 2048): "lr 2^-13 (matched)"},
        "legend_loc": "upper right",
    },
    "kodcode": {
        "title": "KodCode",
        "summary": REPO_ROOT / "results/grpo_kodcode_clip_transfer/summary.csv",
        "series": {},
        "legend_loc": "lower left",
    },
    "wikisql": {
        "title": "WikiSQL",
        "summary": REPO_ROOT / "results/grpo_wikisql_clip_transfer/summary.csv",
        "series": {},
        "legend_loc": "lower left",
        "ylim": (0.5, 0.7),                # 1-4 pp effects; the collapsed CompleteP 512 eps = 1 run sits at the floor
    },
    "if": {
        "title": "Instruction following",
        "summary": REPO_ROOT / "results/grpo_if_clip_transfer/summary.csv",
        "series": {},
        "legend_loc": "lower left",
        "ylim": (0.3, 0.62),
    },
}


def load_points(task, metric):
    """One row per (arm, width, epsilon) using the series the task config selects."""
    df = pd.read_csv(task["summary"])
    df["series"] = df["series"].fillna("").astype(str)
    df["hidden_size"] = df["hidden_size"].astype(int)
    keep = []
    for (arm, width), group in df.groupby(["parameterization", "hidden_size"]):
        wanted = task["series"].get((arm, width), "")
        selected = group[group["series"] == wanted]
        if selected.empty:
            raise ValueError(f"no rows for {arm} width {width} series {wanted!r} in {task['summary']}")
        keep.append(selected)
    df = pd.concat(keep)
    return pd.DataFrame({
        "arm": df["parameterization"],
        "width": df["hidden_size"],
        "lr": df["grpo_lr"].astype(float),
        "eps": df["epsilon"].astype(float),
        "reward": df[METRIC_COLUMN[metric]].astype(float),
        "collapsed": df["collapsed"].astype(str).str.lower().eq("true"),
    }).sort_values(["arm", "width", "eps"]).reset_index(drop=True)


def log2_ticks(values):
    """Powers-of-two ticks anchored at the top exponent, every other power."""
    min_exponent = math.floor(math.log2(min(values)))
    max_exponent = math.ceil(math.log2(max(values)))
    stride = 2 if max_exponent - min_exponent > 4 else 1
    exponents = sorted(range(max_exponent, min_exponent - 1, -stride))
    return {
        "xlim": (2.0 ** (min_exponent - 0.25), 2.0 ** (max_exponent + 0.25)),
        "xticks": [2.0 ** e for e in exponents],
    }


def style_axis(ax, limits, ylim):
    ax.set_xscale("log", base=2)
    ax.set_xlim(limits["xlim"])
    ax.set_ylim(ylim)
    ax.xaxis.set_major_locator(FixedLocator(limits["xticks"]))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=2))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=5, steps=[1, 2, 2.5, 5, 10]))


def width_legend(ax, widths, colors, loc):
    handles = [Line2D([], [], color=colors[w], marker="o", label=str(w)) for w in widths]
    ax.legend(handles=handles, title="Width", loc=loc)


def draw_curves(ax, rows, widths, colors, floor):
    """One curve per width; collapsed runs and runs below the y floor are clamped to the floor and crossed."""
    for width in widths:
        g = rows[rows["width"] == width].sort_values("eps")
        if g.empty:
            continue
        y = g["reward"].to_numpy(dtype=float)
        flagged = g["collapsed"].to_numpy(dtype=bool) | (y < floor)
        y = np.where(y < floor, floor, y)
        ax.plot(g["eps"], y, color=colors[width], marker="o")
        if flagged.any():
            ax.plot(g["eps"].to_numpy()[flagged], y[flagged], linestyle="none", marker="x", markersize=8,
                    markeredgewidth=1.6, color=colors[width], clip_on=False, zorder=5)


def save(fig, out_dir, stem):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{extension}", dpi=300)
    plt.close(fig)
    print(f"saved {out_dir / stem}.{{png,pdf,svg}}")


def plot_task(name, task, points, widths, colors, metric):
    """Standard | Scaled panels, one curve per width, shared axes."""
    limits = log2_ticks(list(points["eps"]))
    ymax = points["reward"].max() * 1.12
    ylim = task.get("ylim", (-ymax * 0.025, ymax))   # default: zero-based, like the LR figures

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.21, top=0.82, wspace=0.08)
    for ax, (arm, title) in zip(axes, PANELS):
        draw_curves(ax, points[points["arm"] == arm], widths, colors, floor=ylim[0])
        ax.set_title(title, pad=7)
        style_axis(ax, limits, ylim)
    axes[0].set_ylabel("Evaluation Reward")
    width_legend(axes[0], widths, colors, task["legend_loc"])
    fig.supxlabel(r"GRPO Clip Coefficient $\epsilon$", fontsize=10, y=0.03)
    fig.suptitle(task["title"], y=0.97)
    stem = "clip_transfer_panels" if metric == "late" else f"clip_transfer_panels_{metric}"
    save(fig, task["summary"].parent, stem)


def report_optima(name, points, metric):
    print(f"\n{name}: best epsilon per curve ({METRIC_LABEL[metric]}):")
    for (arm, width), g in points.groupby(["arm", "width"]):
        best = g.loc[g["reward"].idxmax()]
        print(f"  {arm:<9} width {width:<5} lr 2^{math.log2(best['lr']):.0f}: "
              f"eps 2^{math.log2(best['eps']):.0f}  (reward {best['reward']:.4f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=sorted(METRIC_LABEL), default="late")
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="task to plot (repeatable); defaults to every task")
    args = parser.parse_args()

    cmap = plt.get_cmap("viridis")
    for name in args.task or sorted(TASKS):
        task = TASKS[name]
        points = load_points(task, args.metric)
        widths = sorted(points["width"].unique())
        colors = {w: cmap(0.06 + 0.79 * i / max(1, len(widths) - 1)) for i, w in enumerate(widths)}
        with plt.rc_context(PAPER_STYLE):
            plot_task(name, task, points, widths, colors, args.metric)
        report_optima(name, points, args.metric)


if __name__ == "__main__":
    main()
