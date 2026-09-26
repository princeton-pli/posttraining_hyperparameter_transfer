#!/usr/bin/env python
"""Paper-style GRPO depth-transfer panels for GSM8k-Aug at width 2048.

Depth analogue of the width figures (plot_grpo_wide_lr_transfer.py): evaluation
reward against the GRPO learning rate, one curve per depth, "Standard" and
"Scaled" panels side by side, viridis palette, log2 axis.

Data sources (no run logs are reprocessed):
  - main figure: results/grpo_gsm8k_depth_lr_transfer/depth_transfer_2048_points.csv
    one row per (arm, depth, lr) with final / late / best eval reward and a
    status column; runs still in progress are drawn with hollow markers
  - by-width figure: results/grpo_gsm8k_depth_lr_transfer/eval_trajectories.csv
    (properly scaled arm, SFT lr 3e-4 recipe, widths 512/1024/2048)

Usage:
    python src/plot_grpo_gsm8k_depth_transfer_panels.py [--metric late|final|best]
                                                        [--exclude-partial]
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator, NullLocator

from plot_grpo_wide_lr_transfer import PAPER_STYLE

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results/grpo_gsm8k_depth_lr_transfer"
POINTS_CSV = RESULTS_DIR / "depth_transfer_2048_points.csv"
DEPTH_TRAJECTORIES = RESULTS_DIR / "eval_trajectories.csv"
OUTPUT_DIR = RESULTS_DIR
MATCHED_SFT_LR = 3e-4
MAIN_WIDTH = 2048
PANELS = [("baseline", "Standard"), ("scaled", "Scaled")]
METRIC_LABEL = {"late": "mean of last two evals", "final": "final eval", "best": "best eval"}


def load_points(metric, include_partial):
    df = pd.read_csv(POINTS_CSV)
    if not include_partial:
        df = df[df["status"] == "done"]
    return pd.DataFrame({
        "arm": df["arm"],
        "depth": df["depth"].astype(int),
        "lr": df["lr"].astype(float),
        "reward": df[metric].astype(float),
        "partial": df["status"] != "done",
    }).sort_values(["arm", "depth", "lr"])


def load_properly_scaled_by_width():
    """Late reward (mean of last two evals) per depth/width/lr, matched SFT only."""
    df = pd.read_csv(DEPTH_TRAJECTORIES)
    df = df[df["sft_lr"].astype(float) == MATCHED_SFT_LR]
    return (df.sort_values("step")
              .groupby(["depth", "width", "lr"])["eval_reward"]
              .apply(lambda s: s.tail(2).mean())
              .reset_index(name="reward"))


def log2_ticks(lrs):
    """Powers-of-two ticks anchored at the top exponent, every other power."""
    min_exponent = math.floor(math.log2(min(lrs)))
    max_exponent = math.ceil(math.log2(max(lrs)))
    stride = 2 if max_exponent - min_exponent > 6 else 1
    exponents = sorted(range(max_exponent, min_exponent - 1, -stride))
    return {
        "xlim": (2.0 ** (min_exponent - 0.25), 2.0 ** (max_exponent + 0.25)),
        "xticks": [2.0 ** e for e in exponents],
    }


def style_axis(ax, limits, ymax):
    ax.set_xscale("log", base=2)
    ax.set_xlim(limits["xlim"])
    ax.set_ylim(-ymax * 0.025, ymax)
    ax.xaxis.set_major_locator(FixedLocator(limits["xticks"]))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=2))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=5, steps=[1, 2, 2.5, 5, 10]))


def depth_legend(ax, depths, colors, loc="lower left"):
    handles = [Line2D([], [], color=colors[d], marker="o", label=str(d)) for d in depths]
    ax.legend(handles=handles, title="Depth", loc=loc)


def draw_depth_curves(ax, rows, depths, colors):
    """One line per depth; runs still in progress get hollow markers."""
    for depth in depths:
        g = rows[rows["depth"] == depth].sort_values("lr")
        if g.empty:
            continue
        ax.plot(g["lr"], g["reward"], color=colors[depth], marker="")
        done, partial = g[~g["partial"]], g[g["partial"]]
        ax.plot(done["lr"], done["reward"], color=colors[depth], marker="o", ls="")
        if not partial.empty:
            ax.plot(partial["lr"], partial["reward"], color=colors[depth], marker="o", ls="",
                    markerfacecolor="white")


def save(fig, stem):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT_DIR / f"{stem}.{extension}", dpi=300)
    plt.close(fig)
    print(f"saved {OUTPUT_DIR / stem}.{{png,pdf,svg}}")


def plot_main(points, depths, colors, metric):
    """Standard | Scaled panels at width 2048, one curve per depth."""
    limits = log2_ticks(list(points["lr"]))
    ymax = points["reward"].max() * 1.12

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.21, top=0.82, wspace=0.08)
    for ax, (arm, title) in zip(axes, PANELS):
        draw_depth_curves(ax, points[points["arm"] == arm], depths, colors)
        ax.set_title(title, pad=7)
        style_axis(ax, limits, ymax)
    axes[0].set_ylabel("Evaluation Reward")
    depth_legend(axes[0], depths, colors)
    fig.supxlabel(r"GRPO Learning Rate $\eta$", fontsize=10, y=0.03)
    fig.suptitle(f"GSM8k-Aug (width {MAIN_WIDTH})", y=0.97)
    stem = "depth_transfer_panels" if metric == "late" else f"depth_transfer_panels_{metric}"
    save(fig, stem)


def plot_by_width(scaled, depths, colors):
    """Properly scaled arm across all widths that share the SFT recipe."""
    widths = sorted(scaled["width"].unique())
    limits = log2_ticks(list(scaled["lr"]))
    ymax = scaled["reward"].max() * 1.12

    fig, axes = plt.subplots(1, len(widths), figsize=(3.4 * len(widths), 3.2), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.21, top=0.82, wspace=0.08)
    for ax, width in zip(axes, widths):
        sub = scaled[scaled["width"] == width]
        for depth in depths:
            rows = sub[sub["depth"] == depth].sort_values("lr")
            if rows.empty:
                continue
            ax.plot(rows["lr"], rows["reward"], marker="o", color=colors[depth])
        style_axis(ax, limits, ymax)
        ax.set_title(f"Width {width}", pad=7)
    axes[0].set_ylabel("Evaluation Reward")
    depth_legend(axes[0], depths, colors)
    fig.supxlabel(r"GRPO Learning Rate $\eta$", fontsize=10, y=0.03)
    fig.suptitle("GSM8k-Aug · depth transfer · properly scaled", y=0.97)
    save(fig, "depth_transfer_by_width_paper")


def report_optima(points, metric):
    print(f"\nBest GRPO lr per curve ({METRIC_LABEL[metric]}, finished runs only):")
    finished = points[~points["partial"]]
    for (arm, depth), g in finished.groupby(["arm", "depth"]):
        best = g.loc[g["reward"].idxmax()]
        print(f"  {arm:<9} depth {depth:<3}: 2^{math.log2(best['lr']):.2f}  "
              f"({best['lr']:.3g}, reward {best['reward']:.4f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=sorted(METRIC_LABEL), default="late")
    parser.add_argument("--exclude-partial", action="store_true",
                        help="Drop runs whose status is not 'done' instead of drawing them hollow.")
    parser.add_argument("--skip-by-width", action="store_true",
                        help="Only draw the width-2048 Standard | Scaled panels.")
    args = parser.parse_args()

    points = load_points(args.metric, include_partial=not args.exclude_partial)
    depths = sorted(points["depth"].unique())
    cmap = plt.get_cmap("viridis")
    colors = {d: cmap(0.06 + 0.79 * i / max(1, len(depths) - 1))
              for i, d in enumerate(depths)}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PAPER_STYLE):
        plot_main(points, depths, colors, args.metric)
        if not args.skip_by_width and DEPTH_TRAJECTORIES.exists():
            plot_by_width(load_properly_scaled_by_width(), depths, colors)
    report_optima(points, args.metric)


if __name__ == "__main__":
    main()
