#!/usr/bin/env python3
"""Plot GRPO learning-rate transfer across DEPTH on GSM8k-Aug.

Reads the ``outputs/grpo_finetune_checkpoint-*_GSM8k-Aug_*_gsm8k_aug_gen8_*``
runs, pulls GSM8k test accuracy (``eval_reward``) out of each run's
``trainer_state.json`` and draws one curve per depth against the GRPO learning
rate. LR transfer across depth shows up as every depth peaking at the same LR.

Only runs that share an SFT recipe are comparable: a run's starting point is the
SFT checkpoint it was initialized from, so a curve built on a different SFT
recipe is offset by an amount that has nothing to do with the GRPO LR. The SFT
recipe is recovered from the run name ("GSM8k-Aug_lr<sft_lr>") and runs outside
the majority recipe are dropped unless --include-mismatched-sft is passed.

Usage:
  python src/plot_grpo_gsm8k_depth_lr_transfer.py \
      --output-dir results/grpo_gsm8k_depth_lr_transfer
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# "_<width>_depth<D>_lr<grpo_lr>_ng" pins width, depth and the GRPO LR.
_RUN_RE = re.compile(r"_(\d+)_depth(\d+)_lr([0-9.eE+\-]+)_ng")
# The SFT recipe the run was initialized from.
_SFT_RE = re.compile(r"GSM8k-Aug_lr([0-9.eE+\-]+)_")
_CKPT_RE = re.compile(r"checkpoint-(\d+)_")

_LINESTYLES = ["-", "--", ":", "-."]
_MARKERS = ["o", "s", "^", "D"]


def parse_args():
    p = argparse.ArgumentParser(description="Plot GRPO LR transfer across depth (GSM8k).")
    p.add_argument("--runs-glob",
                   default="outputs/grpo_finetune_checkpoint-*_GSM8k-Aug_*_gsm8k_aug_gen8_*")
    p.add_argument("--output-dir", type=Path,
                   default=Path("results/grpo_gsm8k_depth_lr_transfer"))
    p.add_argument("--metric", default="eval_reward")
    p.add_argument("--point", choices=["final", "best", "late"], default="final",
                   help="final = last eval, best = max over evals, "
                        "late = mean of the last two evals.")
    p.add_argument("--include-mismatched-sft", action="store_true",
                   help="Keep runs whose SFT recipe differs from the majority.")
    return p.parse_args()


def _richest_trainer_state(run_dir: str) -> str | None:
    """trainer_state.json with the longest log_history under run_dir."""
    best, best_len = None, -1
    for c in set(glob.glob(os.path.join(run_dir, "**", "trainer_state.json"), recursive=True)):
        try:
            n = len(json.load(open(c)).get("log_history", []))
        except Exception:
            n = -1
        if n > best_len:
            best, best_len = c, n
    return best


def _summarize(vals: np.ndarray, point: str) -> float:
    if point == "best":
        return float(np.nanmax(vals))
    if point == "late":
        return float(np.nanmean(vals[-2:]))
    return float(vals[-1])


def collect(run_dirs, metric, point) -> pd.DataFrame:
    rows = []
    for run_dir in sorted(run_dirs):
        base = os.path.basename(run_dir)
        m, sft, ckpt = _RUN_RE.search(base), _SFT_RE.search(base), _CKPT_RE.search(base)
        ts = _richest_trainer_state(run_dir)
        if not (m and sft and ts):
            print(f"[skip] {base}  (parsed={bool(m and sft)} state={ts is not None})")
            continue
        log = json.load(open(ts)).get("log_history", [])
        evals = [(e["step"], e[metric]) for e in log if metric in e]
        if not evals:
            print(f"[skip] {base}  (no {metric})")
            continue
        steps, vals = (np.asarray(x, dtype=float) for x in zip(*evals))
        rows.append({
            "depth": int(m.group(2)),
            "width": int(m.group(1)),
            "lr": float(m.group(3)),
            "sft_lr": sft.group(1),
            "sft_ckpt": int(ckpt.group(1)) if ckpt else -1,
            "performance": _summarize(vals, point),
            "final_step": int(steps[-1]),
            "n_evals": len(vals),
            "run_dir": run_dir,
        })
    return pd.DataFrame(rows)


def filter_consistent_sft(df: pd.DataFrame, keep_all: bool):
    """Drop runs outside the majority SFT recipe so curves share a starting point."""
    majority = Counter(df["sft_lr"]).most_common(1)[0][0]
    mismatched = df[df["sft_lr"] != majority]
    if not mismatched.empty:
        print(f"\nMajority SFT recipe: GSM8k-Aug lr={majority} "
              f"({len(df) - len(mismatched)} runs)")
        print(f"{'Keeping' if keep_all else 'Dropping'} {len(mismatched)} run(s) on "
              f"a different SFT recipe (not comparable on the same axes):")
        for _, r in mismatched.sort_values(["depth", "width", "lr"]).iterrows():
            print(f"  depth={r.depth:<3} width={r.width:<5} lr={r.lr:<8g} "
                  f"sft_lr={r.sft_lr} ckpt={r.sft_ckpt} "
                  f"{'':2}{r.performance:.4f} @ step {r.final_step}")
    return (df if keep_all else df[df["sft_lr"] == majority].copy()), mismatched, majority


def _depth_curves(ax, df, depths, colors):
    """One curve per depth on a single axes; star marks each depth's best LR."""
    for depth in depths:
        g = df[df["depth"] == depth].groupby("lr")["performance"].mean().sort_index()
        if g.empty:
            continue
        lr, y = g.index.to_numpy(float), g.to_numpy(float)
        ax.plot(lr, y, marker="o", lw=1.8, color=colors[depth], label=f"depth {depth}")
        bi = int(np.nanargmax(y))
        ax.scatter([lr[bi]], [y[bi]], s=200, marker="*", color=colors[depth],
                   zorder=5, edgecolors="black", linewidths=0.6)
    ax.set_xscale("log")
    ax.grid(True, which="both", alpha=0.25)


def _ylabel(point: str) -> str:
    label = {"final": "final", "best": "best", "late": "mean of last two"}[point]
    return f"GSM8k test accuracy ({label} eval_reward)"


def plot_per_width(df, depths, colors, output_dir, point, sft_lr):
    widths = sorted(df["width"].unique())
    fig, axes = plt.subplots(1, len(widths), figsize=(4.6 * len(widths), 4.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, width in zip(axes, widths):
        sub = df[df["width"] == width]
        _depth_curves(ax, sub, depths, colors)
        ax.set_title(f"width {width}")
        ax.set_xlabel(r"GRPO learning rate  $\eta$")
        ax.legend(fontsize=9)
    axes[0].set_ylabel(_ylabel(point))
    fig.suptitle(
        f"GRPO LR transfer across depth — GSM8k-Aug (SFT lr {sft_lr})\n"
        "★ = best LR for that depth", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = output_dir / "depth_lr_transfer_by_width.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_all_curves(df, depths, colors, output_dir, point, sft_lr):
    """Every (depth, width) run as its own curve: color = depth, style = width."""
    widths = sorted(df["width"].unique())
    styles = {w: _LINESTYLES[i % len(_LINESTYLES)] for i, w in enumerate(widths)}
    markers = {w: _MARKERS[i % len(_MARKERS)] for i, w in enumerate(widths)}
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for depth in depths:
        for width in widths:
            g = (df[(df["depth"] == depth) & (df["width"] == width)]
                 .groupby("lr")["performance"].mean().sort_index())
            if g.empty:
                continue
            ax.plot(g.index.to_numpy(float), g.to_numpy(float), lw=1.6,
                    color=colors[depth], linestyle=styles[width],
                    marker=markers[width], ms=5,
                    label=f"depth {depth}, width {width}")
    ax.set_xscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.set_xlabel(r"GRPO learning rate  $\eta$")
    ax.set_ylabel(_ylabel(point))
    ax.set_title(f"GRPO LR transfer across depth — GSM8k-Aug (SFT lr {sft_lr})\n"
                 "colour = depth, line style = width")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out = output_dir / "depth_lr_transfer_all_runs.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_with_mismatched(df, mismatched, depths, colors, output_dir, point, sft_lr):
    """Main curves plus the off-recipe runs, drawn faded so the offset is visible."""
    widths = sorted(set(df["width"]) | set(mismatched["width"]))
    fig, axes = plt.subplots(1, len(widths), figsize=(4.6 * len(widths), 4.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, width in zip(axes, widths):
        _depth_curves(ax, df[df["width"] == width], depths, colors)
        for depth in depths:
            g = (mismatched[(mismatched["width"] == width) & (mismatched["depth"] == depth)]
                 .groupby("lr")["performance"].mean().sort_index())
            if g.empty:
                continue
            ax.plot(g.index.to_numpy(float), g.to_numpy(float), lw=1.6, ls="--",
                    marker="x", ms=7, color=colors[depth], alpha=0.55,
                    label=f"depth {depth} (other SFT)")
        ax.set_title(f"width {width}")
        ax.set_xlabel(r"GRPO learning rate  $\eta$")
        ax.legend(fontsize=8)
    axes[0].set_ylabel(_ylabel(point))
    fig.suptitle(
        "GRPO LR transfer across depth — GSM8k-Aug, all runs\n"
        f"solid = SFT lr {sft_lr}; dashed = different SFT recipe (offset, not comparable)",
        fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = output_dir / "depth_lr_transfer_with_mismatched_sft.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved: {out}")


def report_optima(df):
    print("\nBest GRPO LR per (depth, width):")
    optima = {}
    for (depth, width), g in df.groupby(["depth", "width"]):
        g = g.sort_values("lr")
        lr, y = g["lr"].to_numpy(float), g["performance"].to_numpy(float)
        bi = int(np.nanargmax(y))
        optima[(depth, width)] = lr[bi]
        print(f"  depth={depth:<3} width={width:<5} argmax LR = {lr[bi]:<9g} "
              f"(acc={y[bi]:.4f}, {len(lr)} LRs)")
    best_per_depth = {
        depth: sorted({optima[k] for k in optima if k[0] == depth})
        for depth in sorted({k[0] for k in optima})
    }
    print("\nOptimal LR by depth (across widths):")
    for depth, lrs in best_per_depth.items():
        print(f"  depth={depth:<3} -> {', '.join(format(x, 'g') for x in lrs)}")
    all_optima = set(optima.values())
    if len(all_optima) == 1:
        print(f"  => TRANSFER: every depth x width peaks at LR "
              f"{next(iter(all_optima)):g}.")
    else:
        print("  => optima differ across the grid; inspect the curves.")


def main():
    args = parse_args()
    run_dirs = [d for d in glob.glob(args.runs_glob) if os.path.isdir(d)]
    if not run_dirs:
        raise SystemExit(f"No run directories matched: {args.runs_glob}")
    df = collect(run_dirs, args.metric, args.point)
    if df.empty:
        raise SystemExit("No runs with usable eval metrics found.")

    df, mismatched, sft_lr = filter_consistent_sft(df, args.include_mismatched_sft)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = args.output_dir / "depth_lr_transfer_summary.csv"
    df.sort_values(["depth", "width", "lr"]).to_csv(summary, index=False)
    print(f"\n{len(df)} runs plotted -> {summary}")

    depths = sorted(df["depth"].unique())
    cmap = plt.get_cmap("viridis")
    colors = dict(zip(depths, cmap(np.linspace(0.0, 0.8, len(depths)))))

    plot_per_width(df, depths, colors, args.output_dir, args.point, sft_lr)
    plot_all_curves(df, depths, colors, args.output_dir, args.point, sft_lr)
    if not mismatched.empty and not args.include_mismatched_sft:
        plot_with_mismatched(df, mismatched, depths, colors, args.output_dir,
                             args.point, sft_lr)
    report_optima(df)


if __name__ == "__main__":
    main()
