#!/usr/bin/env python3
"""Plot GRPO fine-tune learning-rate transfer across depth and width.

Reads the 27 GSM8k-Aug GRPO fine-tune runs (a 3x3x3 grid of
depth {8,12,16} x width {512,1024,2048} x fine-tune LR {1e-5,5e-5,1e-4}),
pulls the final ``eval_reward`` (test GSM8k accuracy) from each run's
``trainer_state.json`` and produces two learning-rate-transfer panels:

  * left  : one curve per depth  (averaged over the three widths)
  * right : one curve per width  (averaged over the three depths)

Learning-rate transfer shows up as every curve peaking at the same LR.

Usage:
  python src/plot_grpo_finetune_lr_transfer.py \
      --runs-glob 'outputs/grpo_finetune_checkpoint-*_GSM8k-Aug_*_gsm8k_aug_gen8_*' \
      --output-dir results/grpo_finetune_lr_transfer
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# "_<width>_depth<D>_lr<ft_lr>_ng" uniquely identifies width, depth, fine-tune LR.
_RUN_RE = re.compile(r"_(\d+)_depth(\d+)_lr([0-9.eE+\-]+)_ng")


def parse_args():
    p = argparse.ArgumentParser(description="Plot GRPO fine-tune LR transfer.")
    p.add_argument(
        "--runs-glob",
        default="outputs/grpo_finetune_checkpoint-*_GSM8k-Aug_*_gsm8k_aug_gen8_*",
    )
    p.add_argument("--output-dir", type=Path, default=Path("results/grpo_finetune_lr_transfer"))
    p.add_argument("--metric", default="eval_reward")
    p.add_argument("--point", choices=["final", "best"], default="final",
                   help="Use the final eval point or the best-ever eval point.")
    return p.parse_args()


def _latest_trainer_state(run_dir: str) -> str | None:
    candidates = set(
        glob.glob(os.path.join(run_dir, "**", "trainer_state.json"), recursive=True)
    )
    best, best_len = None, -1
    for c in candidates:
        try:
            n = len(json.load(open(c)).get("log_history", []))
        except Exception:
            n = -1
        if n > best_len:
            best, best_len = c, n
    return best


def collect(run_dirs, metric, point) -> pd.DataFrame:
    rows = []
    for run_dir in sorted(run_dirs):
        m = _RUN_RE.search(os.path.basename(run_dir))
        ts = _latest_trainer_state(run_dir)
        if not m or ts is None:
            print(f"[skip] {run_dir}  (match={bool(m)} state={ts is not None})")
            continue
        width, depth, lr = int(m.group(1)), int(m.group(2)), float(m.group(3))
        log = json.load(open(ts)).get("log_history", [])
        evals = [e[metric] for e in log if metric in e]
        if not evals:
            print(f"[skip] {run_dir}  (no {metric})")
            continue
        vals = np.asarray(evals, dtype=float)
        perf = float(vals[-1]) if point == "final" else float(np.nanmax(vals))
        rows.append({"depth": depth, "width": width, "lr": lr,
                     "performance": perf, "n_evals": len(vals)})
        print(f"[ok] depth={depth:<3} width={width:<5} lr={lr:<8g} "
              f"{point}={perf:.4f}  ({len(vals)} evals)")
    return pd.DataFrame(rows)


def _panel(ax, df, group_col, title):
    keys = sorted(df[group_col].unique())
    cmap = plt.get_cmap("viridis")
    colors = cmap(np.linspace(0.0, 0.85, len(keys)))
    for color, key in zip(colors, keys):
        g = df[df[group_col] == key].groupby("lr")["performance"].mean()
        g = g.sort_index()
        ax.plot(g.index.to_numpy(), g.to_numpy(), marker="o", lw=1.8,
                color=color, label=f"{group_col}={key}")
    ax.set_xscale("log")
    ax.set_xlabel(r"fine-tune learning rate  $\eta$")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(title=group_col)


_LINESTYLES = ["-", "--", ":"]


def _panel_all(ax, df, color_col, style_col, title):
    """All (depth, width) combos: color encodes color_col, style encodes style_col."""
    color_keys = sorted(df[color_col].unique())
    style_keys = sorted(df[style_col].unique())
    cmap = plt.get_cmap("viridis")
    colors = {k: c for k, c in zip(color_keys, cmap(np.linspace(0.0, 0.85, len(color_keys))))}
    styles = {k: _LINESTYLES[i % len(_LINESTYLES)] for i, k in enumerate(style_keys)}
    for ck in color_keys:
        for sk in style_keys:
            g = df[(df[color_col] == ck) & (df[style_col] == sk)]
            g = g.groupby("lr")["performance"].mean().sort_index()
            if g.empty:
                continue
            ax.plot(g.index.to_numpy(), g.to_numpy(), marker="o", lw=1.6,
                    color=colors[ck], linestyle=styles[sk],
                    label=f"{color_col[0]}{ck} {style_col[0]}{sk}")
    ax.set_xscale("log")
    ax.set_xlabel(r"fine-tune learning rate  $\eta$")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(ncol=len(color_keys), fontsize=8)


def plot(df: pd.DataFrame, output_dir: Path, point: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax_d, ax_w) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    _panel(ax_d, df, "depth", "LR transfer across depth\n(mean over widths)")
    _panel(ax_w, df, "width", "LR transfer across width\n(mean over depths)")
    ax_d.set_ylabel(f"GSM8k test accuracy ({point} eval_reward)")
    fig.suptitle("GRPO fine-tune learning-rate transfer (GSM8k-Aug)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = output_dir / "finetune_lr_transfer.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"\nSaved combined plot: {out}")

    for group_col, name in [("depth", "depth"), ("width", "width")]:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        _panel(ax, df, group_col, f"LR transfer across {name}")
        ax.set_ylabel(f"GSM8k test accuracy ({point} eval_reward)")
        fig.tight_layout()
        out = output_dir / f"finetune_lr_transfer_{name}.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        print(f"Saved {name} plot: {out}")

    # All 9 (depth, width) combos as separate curves.
    fig, (ax_d, ax_w) = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    _panel_all(ax_d, df, "depth", "width",
               "All 9 combos (color = depth, style = width)")
    _panel_all(ax_w, df, "width", "depth",
               "All 9 combos (color = width, style = depth)")
    ax_d.set_ylabel(f"GSM8k test accuracy ({point} eval_reward)")
    fig.suptitle("GRPO fine-tune LR transfer, all depth x width combos (GSM8k-Aug)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = output_dir / "finetune_lr_transfer_all_combos.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved all-combos plot: {out}")


def main():
    args = parse_args()
    run_dirs = [d for d in glob.glob(args.runs_glob) if os.path.isdir(d)]
    if not run_dirs:
        raise SystemExit(f"No run directories matched: {args.runs_glob}")
    df = collect(run_dirs, args.metric, args.point)
    if df.empty:
        raise SystemExit("No runs with usable eval metrics found.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df.sort_values(["depth", "width", "lr"]).to_csv(
        args.output_dir / "finetune_summary.csv", index=False)
    print(f"\nCollected {len(df)} runs -> {args.output_dir / 'finetune_summary.csv'}")
    plot(df, args.output_dir, args.point)


if __name__ == "__main__":
    main()
