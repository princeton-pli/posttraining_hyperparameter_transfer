#!/usr/bin/env python
"""Figures for analyze_grpo_gsm8k_depth_transfer.py (imported from there; not a CLI).

  depth_curves_panels        reward vs GRPO lr, one line per depth, one panel per chain
  depth_curves_normalized    the same, peak-normalised per depth (transfer + basin shape)
  optimum_vs_depth           parabola optimum (±1σ) against depth for every chain
  trajectories_at_optimum    eval reward vs step at each depth's best lr
"""

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_grpo_task_transfer_figures import STYLE, INK, INK2, GRID, _pow2_ticks, _save, _spread

DEPTH_COLORS = {8: "#2a78d6", 12: "#eb6834", 16: "#1baf7a"}   # reference palette slots 1-3
CHAIN_MARKERS = {"completep_sft3e-3": "o", "baseline_sft5e-4": "s", "completep_sft3e-4": "^",
                 "completep_sft3e-3_3000steps": "D"}
CHAIN_COLORS = {"completep_sft3e-3": "#2a78d6", "baseline_sft5e-4": "#eb6834", "completep_sft3e-4": "#1baf7a",
                "completep_sft3e-3_3000steps": "#eda100"}


def _panel_curves(ax, by_depth, normalise):
    xs_all = []
    for depth in sorted(by_depth):
        sw = by_depth[depth]
        peak = sw["best"]["r"] if normalise else 1.0
        hs = sw["healthy"]
        ax.plot([p["x"] for p in hs], [p["r"] / peak for p in hs], color=DEPTH_COLORS[depth], marker="o",
                markeredgecolor="white", zorder=3)
        col = [p["x"] for p in sw["pts"] if p["collapsed"]]
        ax.plot(col, [0.0] * len(col), linestyle="none", marker="x", color=DEPTH_COLORS[depth], markersize=5,
                markeredgewidth=1.2, zorder=3)
        ytop = 1.06 if normalise else None
        if normalise:
            ax.plot([sw["peak_x"]], [ytop], marker="v", color=DEPTH_COLORS[depth], markersize=5, linestyle="none",
                    markeredgecolor="white", zorder=4, clip_on=False)
        xs_all += [p["x"] for p in sw["pts"]]
    if xs_all:
        _pow2_ticks(ax, min(xs_all), max(xs_all), stride=1)
        ax.set_xlim(min(xs_all) - 0.3, max(xs_all) + 0.3)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def fig_panels(sweeps, chains, main_chains, out_dir, normalise):
    fig, axes = plt.subplots(1, len(main_chains), figsize=(4.2 * len(main_chains), 3.6), sharey=True)
    for ax, chain in zip(axes, main_chains):
        _panel_curves(ax, sweeps[chain], normalise)
        ax.set_title(chains[chain]["label"], fontsize=9)
        ax.set_xlabel("GRPO learning rate")
        if normalise:
            ax.set_ylim(-0.04, 1.1)
            ax.axhline(0.95, color=GRID, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    axes[0].set_ylabel("reward / peak reward of that depth" if normalise else "GSM8k eval reward (mean of last 2 evals)")
    if not normalise:
        axes[0].set_ylim(-0.015, 0.52)
    handles = [Line2D([], [], color=DEPTH_COLORS[d], marker="o", markeredgecolor="white", label=f"depth {d}") for d in (8, 12, 16)]
    handles.append(Line2D([], [], linestyle="none", marker="x", color=INK2, markersize=5, label="collapsed (< 0.05)"))
    if normalise:
        handles.append(Line2D([], [], linestyle="none", marker="v", color=INK2, markersize=5, label="parabola optimum"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("GSM8k-Aug · width 2048 · GRPO lr sweeps by depth", y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    _save(fig, out_dir, "depth_curves_normalized" if normalise else "depth_curves_panels")


def fig_optimum(sweep_rows, chains, main_chains, out_dir):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ends, labels = [], []
    for chain in main_chains:
        rows = sorted((s for s in sweep_rows if s["chain"] == chain), key=lambda s: s["depth"])
        d = np.array([s["depth"] for s in rows], dtype=float)
        y = np.array([s["peak_log2lr"] for s in rows])
        err = np.maximum(np.array([[s["peak_log2lr"] - s["peak_log2lr_lo"] for s in rows],
                                   [s["peak_log2lr_hi"] - s["peak_log2lr"] for s in rows]]), 0)
        ax.errorbar(np.log2(d), y, yerr=err, color=CHAIN_COLORS[chain], marker=CHAIN_MARKERS[chain],
                    markeredgecolor="white", capsize=2, elinewidth=1, zorder=3)
        ends.append((np.log2(d[-1]), y[-1]))
        labels.append((chain, chains[chain]["short"]))
    label_y = _spread([e[1] for e in ends], 0.22)
    for (x_end, y_end), ly, (chain, text) in zip(ends, label_y, labels):
        ax.plot([x_end + 0.03, 4.12], [y_end, ly], color=CHAIN_COLORS[chain], linewidth=0.6, alpha=0.8, zorder=2)
        ax.text(4.15, ly, text, va="center", fontsize=8, color=INK)
    ax.set_xticks([3, math.log2(12), 4])
    ax.set_xticklabels(["8", "12", "16"])
    ax.set_xlim(2.9, 4.9)
    yt = list(range(-16, -11))
    ax.set_yticks(yt)
    ax.set_yticklabels([f"$2^{{{t}}}$" for t in yt])
    ax.set_ylim(-16.2, -11.8)
    ax.set_xlabel("depth (number of layers)")
    ax.set_ylabel("optimal GRPO learning rate (parabola vertex, ±1σ)")
    ax.set_title("GSM8k-Aug · width 2048 · optimum vs depth", fontsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    _save(fig, out_dir, "optimum_vs_depth")


def fig_trajectories(runs, sweeps, chains, out_dir):
    panels = [("baseline_sft5e-4", "Standard param. (SFT lr 5e-4)"), ("completep_sft3e-3", "CompleteP (SFT lr 3e-3)")]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), sharey=True)
    for ax, (chain, title) in zip(axes, panels):
        for depth in sorted(sweeps[chain]):
            best = sweeps[chain][depth]["best"]
            steps, rewards = zip(*best["eval_curve"])
            ax.plot(steps, rewards, color=DEPTH_COLORS[depth], marker="o", markersize=3, markeredgecolor="white",
                    label=f"depth {depth} @ {best['lr_label']}")
        if chain == "completep_sft3e-3" and "completep_sft3e-3_3000steps" in sweeps:
            best = sweeps["completep_sft3e-3_3000steps"][8]["best"]
            steps, rewards = zip(*best["eval_curve"])
            ax.plot(steps, rewards, color=DEPTH_COLORS[8], linestyle=(0, (3, 2)), marker="o", markersize=3,
                    markerfacecolor="white", label=f"depth 8, 3000-step run @ {best['lr_label']}")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("GRPO step")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("GSM8k eval reward")
    fig.suptitle("Eval reward during GRPO at each depth's best lr", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out_dir, "trajectories_at_optimum")


def make_figures(runs, sweeps, sweep_rows, chains, main_chains, out_dir):
    with plt.rc_context(STYLE):
        fig_panels(sweeps, chains, main_chains, out_dir, normalise=False)
        fig_panels(sweeps, chains, main_chains, out_dir, normalise=True)
        fig_optimum(sweep_rows, chains, main_chains, out_dir)
        fig_trajectories(runs, sweeps, chains, out_dir)
