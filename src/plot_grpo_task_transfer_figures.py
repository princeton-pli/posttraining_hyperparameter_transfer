#!/usr/bin/env python
"""Figures for analyze_grpo_task_transfer.py (imported from there; not a CLI).

  lr_curves_normalized.{png,pdf}   peak-normalised lr -> reward curve per task and
                                   parameterization, one line per width
  optimum_vs_width.{png,pdf}       continuous optimum (log2 lr, ±1σ) against width,
                                   one line per task, with slope-0 / slope-1 guides
  transfer_vs_difficulty.{png,pdf} |optimum shift|, regret and basin width against
                                   SFT completion length and SFT eval reward
"""

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PARAMS = ("completep", "baseline")
PARAM_LABEL = {"completep": "CompleteP", "baseline": "baseline (SP)"}
TASK_ORDER = ["wikisql", "gsm8k", "kodcode", "if", "numina"]
TASK_TITLE = {"wikisql": "WikiSQL", "gsm8k": "GSM8k-Aug", "kodcode": "KodCode",
              "if": "Instr. following", "numina": "NuminaMath"}
WIDTHS = (512, 1024, 2048)
# First three categorical slots of the reference palette (validated all-pairs).
WIDTH_COLORS = {512: "#2a78d6", 1024: "#eb6834", 2048: "#1baf7a"}
# Slots 1-5 in fixed order (validated on the adjacent pairlist); tasks are also
# direct-labelled, so identity never rests on colour alone.
TASK_COLORS = {"wikisql": "#2a78d6", "gsm8k": "#eb6834", "kodcode": "#1baf7a",
               "if": "#eda100", "numina": "#e87ba4"}
PARAM_MARKERS = {"completep": "o", "baseline": "s"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdbd6"

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.linewidth": 0.6, "axes.edgecolor": "0.72", "axes.axisbelow": True, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.5, "lines.markersize": 4.5, "lines.markeredgewidth": 0.8,
    "legend.fontsize": 8, "legend.framealpha": 0.95, "legend.edgecolor": "0.88", "legend.fancybox": False,
    "pdf.fonttype": 42, "savefig.facecolor": "white", "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
}


def _save(fig, out_dir, stem):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=200)
    plt.close(fig)
    print(f"saved {out_dir / stem}.png")


def _spread(ys, min_gap):
    """Greedily push label positions apart (in data units) while keeping their order."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for k in range(1, len(order)):
        i, j = order[k - 1], order[k]
        if out[j] - out[i] < min_gap:
            out[j] = out[i] + min_gap
    # recentre so the block is not pushed only upwards
    out -= (out[order].mean() - np.mean(ys))
    return out


def _pow2_ticks(ax, lo, hi, stride=1):
    ticks = list(range(math.floor(lo), math.ceil(hi) + 1, stride))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"$2^{{{t}}}$" for t in ticks])


def fig_curves(sweeps, sweep_rows, out_dir):
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.2), sharey=True)
    for col, task in enumerate(TASK_ORDER):
        for row, param in enumerate(PARAMS):
            ax = axes[row, col]
            by_width = sweeps.get((task, param), {})
            xs_all = []
            for w in WIDTHS:
                sw = by_width.get(w)
                if sw is None:
                    continue
                peak = sw["best"]["r"]
                hs = sw["healthy"]
                x = [p["x"] for p in hs]
                y = [p["r"] / peak for p in hs]
                xs_all += [p["x"] for p in sw["pts"]]
                ax.plot(x, y, color=WIDTH_COLORS[w], marker="o", markeredgecolor="white",
                        label=f"width {w}", zorder=3)
                col_x = [p["x"] for p in sw["pts"] if p["collapsed"]]
                ax.plot(col_x, [0.0] * len(col_x), linestyle="none", marker="x", color=WIDTH_COLORS[w],
                        markersize=5, markeredgewidth=1.2, zorder=3)
                ax.plot([sw["peak_x"]], [1.06], marker="v", color=WIDTH_COLORS[w], markersize=5,
                        linestyle="none", markeredgecolor="white", zorder=4, clip_on=False)
            if xs_all:
                _pow2_ticks(ax, min(xs_all), max(xs_all), stride=2 if max(xs_all) - min(xs_all) > 6 else 1)
                ax.set_xlim(min(xs_all) - 0.3, max(xs_all) + 0.3)
            ax.set_ylim(-0.04, 1.1)
            ax.axhline(0.95, color=GRID, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
            desc = next((s for s in sweep_rows if s["task"] == task and s["parameterization"] == param
                         and s["hidden_size"] == 512), None)
            if row == 0:
                ax.set_title(f"{TASK_TITLE[task]}  ·  {desc['sft_train_len']:.0f} tok" if desc else TASK_TITLE[task])
            if col == 0:
                ax.set_ylabel(f"{PARAM_LABEL[param]}\nreward / peak reward")
            if row == 1:
                ax.set_xlabel("GRPO learning rate")
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
    handles = [Line2D([], [], color=WIDTH_COLORS[w], marker="o", markeredgecolor="white", label=f"width {w}")
               for w in WIDTHS]
    handles += [Line2D([], [], linestyle="none", marker="x", color=INK2, markersize=5, label="collapsed (< 0.05)"),
                Line2D([], [], linestyle="none", marker="v", color=INK2, markersize=5, label="parabola optimum"),
                Line2D([], [], color=GRID, linestyle=(0, (3, 2)), label="95% of peak")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("GRPO lr sweeps, peak-normalised per width (tasks ordered by SFT completion length)", y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    _save(fig, out_dir, "lr_curves_normalized")


def fig_optimum(sweep_rows, task_rows, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, param in zip(axes, PARAMS):
        ends, labels = [], []
        for task in TASK_ORDER:
            rows = sorted((s for s in sweep_rows if s["task"] == task and s["parameterization"] == param),
                          key=lambda s: s["hidden_size"])
            if not rows:
                continue
            w = np.array([s["hidden_size"] for s in rows], dtype=float)
            y = np.array([s["peak_log2lr"] for s in rows])
            # a clipped, skewed bootstrap can put the point estimate outside the 16-84 band
            err = np.maximum(np.array([[s["peak_log2lr"] - s["peak_log2lr_lo"] for s in rows],
                                       [s["peak_log2lr_hi"] - s["peak_log2lr"] for s in rows]]), 0)
            ax.errorbar(np.log2(w), y, yerr=err, color=TASK_COLORS[task], marker=PARAM_MARKERS[param],
                        markeredgecolor="white", capsize=2, elinewidth=1, zorder=3)
            t = next(t for t in task_rows if t["task"] == task and t["parameterization"] == param)
            ends.append((np.log2(w[-1]), y[-1]))
            labels.append((task, f"{TASK_TITLE[task]}  {t['slope_cont']:+.2f}"))
        # direct labels at the right edge, spread apart with leader lines
        label_y = _spread([e[1] for e in ends], 0.22)
        for (x_end, y_end), ly, (task, text) in zip(ends, label_y, labels):
            ax.plot([x_end + 0.04, 11.22], [y_end, ly], color=TASK_COLORS[task], linewidth=0.6, alpha=0.8, zorder=2)
            ax.text(11.26, ly, text, va="center", fontsize=7.5, color=INK)
        # guides from the mean 512 optimum
        y0 = np.mean([s["peak_log2lr"] for s in sweep_rows if s["parameterization"] == param and s["hidden_size"] == 512])
        xg = np.array([9.0, 11.0])
        ax.plot(xg, [y0, y0], color=INK2, linewidth=0.8, linestyle=(0, (4, 2)), zorder=1)
        ax.plot(xg, y0 - (xg - 9.0), color=INK2, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
        ax.text(10.05, y0 + 0.08, "slope 0 (perfect transfer)", fontsize=7, color=INK2, va="bottom")
        ax.text(10.55, y0 - 1.55, "slope −1", fontsize=7, color=INK2, va="top", rotation=-38)
        ax.set_xticks([9, 10, 11])
        ax.set_xticklabels(["512", "1024", "2048"])
        ax.set_xlim(8.8, 12.4)
        ax.set_xlabel("hidden size")
        ax.set_title(f"{PARAM_LABEL[param]}   (labels: slope in octaves per doubling)")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    yt = list(range(-16, -10))
    axes[0].set_yticks(yt)
    axes[0].set_yticklabels([f"$2^{{{t}}}$" for t in yt])
    axes[0].set_ylabel("optimal GRPO learning rate (parabola vertex, ±1σ)")
    fig.tight_layout()
    _save(fig, out_dir, "optimum_vs_width")


def fig_transfer_vs_difficulty(task_rows, out_dir):
    ys = [("abs_shift", "|optimum shift| 512→2048 (octaves)"),
          ("regret", "regret reusing the 512 lr at 2048"),
          ("drop", "reward lost 1 octave off the optimum")]
    xs = [("sft_len_median", "SFT completion length (tokens)", True),
          ("sft_eval_reward_median", "SFT-policy eval reward", False)]
    fig, axes = plt.subplots(3, 2, figsize=(8.2, 8.6))
    for i, (ykey, ylab) in enumerate(ys):
        for j, (xkey, xlab, logx) in enumerate(xs):
            ax = axes[i, j]
            for t in task_rows:
                x = t[xkey]
                y = {"abs_shift": abs(t["shift_cont_512_to_max"]),
                     "regret": 100 * t["regret_from_512_at_max"],
                     "drop": 100 * t["drop_1oct_median"]}[ykey]
                if y is None or (isinstance(y, float) and math.isnan(y)):
                    continue
                ax.plot([x], [y], marker=PARAM_MARKERS[t["parameterization"]], color=TASK_COLORS[t["task"]],
                        markersize=7, markeredgecolor="white", linestyle="none", zorder=3)
                dy = 4 if t["parameterization"] == "completep" else -10
                ax.annotate(TASK_TITLE[t["task"]].split()[0], (x, y), xytext=(5, dy), textcoords="offset points",
                            fontsize=7, color=INK2)
            if logx:
                ax.set_xscale("log", base=2)
                ax.set_xticks([16, 32, 64, 128, 256, 512])
                ax.set_xticklabels(["16", "32", "64", "128", "256", "512"])
            if ykey in ("regret", "drop"):
                ax.set_ylim(-2, 50 if ykey == "regret" else 65)
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
            if i == 2:
                ax.set_xlabel(xlab)
            if j == 0:
                ax.set_ylabel(ylab)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
    handles = [Line2D([], [], linestyle="none", marker=PARAM_MARKERS[p], color=INK2, markeredgecolor="white",
                      markersize=7, label=PARAM_LABEL[p]) for p in PARAMS]
    handles += [Line2D([], [], linestyle="none", marker="o", color=TASK_COLORS[t], markeredgecolor="white",
                       markersize=7, label=TASK_TITLE[t]) for t in TASK_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Learning-rate transfer versus task difficulty (one point per task × parameterization)", y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    _save(fig, out_dir, "transfer_vs_difficulty")


def make_figures(runs, sweeps, sweep_rows, transfer_rows, task_rows, out_dir):
    with plt.rc_context(STYLE):
        fig_curves(sweeps, sweep_rows, out_dir)
        fig_optimum(sweep_rows, task_rows, out_dir)
        fig_transfer_vs_difficulty(task_rows, out_dir)
