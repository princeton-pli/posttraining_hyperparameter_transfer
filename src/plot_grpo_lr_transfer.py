#!/usr/bin/env python3
"""Summarize and plot the GRPO learning-rate-transfer sweep.

Reads each run directory produced by sweep_params_grpo_lr_transfer.yaml, pulls
the eval_reward (= test proof-accuracy under the graph_path reward) curve from
trainer_state.json, and produces:

  * <output-dir>/summary.csv         one row per (width, eta0) run
  * <output-dir>/lr_transfer.png     eval_reward vs eta0, one curve per width

Learning-rate transfer is demonstrated when the per-width curves peak at the
same base learning rate eta0.

Usage:
  python src/plot_grpo_lr_transfer.py \
      --runs-glob 'outputs/grpo_*lrt_w*' \
      --output-dir results/grpo_lr_transfer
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

# Capture the GRPO base LR (eta0): the "_lr<val>_ng<N>" token in the run name.
# Pretrain-lr tokens like "_lr5e-4_256" are not followed by "_ng" so they don't match.
_ETA_RE = re.compile(r"_lr([0-9.eE+\-]+)_ng\d+")


def parse_args():
    p = argparse.ArgumentParser(description="Plot GRPO learning-rate transfer.")
    p.add_argument("--runs-glob", default="outputs/grpo_*lrt_w*",
                   help="Glob for run output directories.")
    p.add_argument("--output-dir", type=Path, default=Path("results/grpo_lr_transfer"))
    p.add_argument("--metric", default="eval_reward",
                   help="log_history key to summarize (default: eval_reward).")
    return p.parse_args()


def _latest_trainer_state(run_dir: str) -> str | None:
    """Most-complete trainer_state.json under run_dir (final dir or latest ckpt)."""
    candidates = glob.glob(os.path.join(run_dir, "**", "trainer_state.json"), recursive=True)
    candidates += glob.glob(os.path.join(run_dir, "trainer_state.json"))
    if not candidates:
        return None
    best, best_len = None, -1
    for c in set(candidates):
        try:
            n = len(json.load(open(c)).get("log_history", []))
        except Exception:
            n = -1
        if n > best_len:
            best, best_len = c, n
    return best


def _hidden_size(run_dir: str) -> int | None:
    for cfg in [os.path.join(run_dir, "config.json")] + sorted(
        glob.glob(os.path.join(run_dir, "checkpoint-*", "config.json"))
    ):
        if os.path.exists(cfg):
            try:
                return int(json.load(open(cfg))["hidden_size"])
            except Exception:
                continue
    # Fallback: parse the "_w256"/"_w512" postfix from the dir name.
    m = re.search(r"_w(\d+)", os.path.basename(run_dir))
    return int(m.group(1)) if m else None


def _eta0(run_dir: str) -> float | None:
    m = _ETA_RE.search(os.path.basename(run_dir))
    return float(m.group(1)) if m else None


def collect(run_dirs, metric):
    rows = []
    for run_dir in sorted(run_dirs):
        ts = _latest_trainer_state(run_dir)
        eta0 = _eta0(run_dir)
        hidden = _hidden_size(run_dir)
        if ts is None or eta0 is None or hidden is None:
            print(f"[skip] {run_dir}  (state={ts is not None} eta0={eta0} hidden={hidden})")
            continue
        log = json.load(open(ts)).get("log_history", [])
        evals = [(e.get("step"), e[metric]) for e in log if metric in e]
        if not evals:
            print(f"[skip] {run_dir}  (no {metric} in log_history)")
            continue
        steps, vals = zip(*evals)
        vals = np.array(vals, dtype=float)
        best_i = int(np.nanargmax(vals))
        rows.append({
            "run_dir": run_dir,
            "hidden_size": hidden,
            "eta0": eta0,
            "best_eval_reward": float(vals[best_i]),
            "best_step": int(steps[best_i]),
            "final_eval_reward": float(vals[-1]),
            "n_evals": len(vals),
            "trainer_state": ts,
        })
        print(f"[ok]  w={hidden:<4} eta0={eta0:<8g} best={vals[best_i]:.3f}@{steps[best_i]} "
              f"final={vals[-1]:.3f}  ({len(vals)} evals)")
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, output_dir: Path, metric_col="final_eval_reward"):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for idx, (hidden, g) in enumerate(df.groupby("hidden_size")):
        g = g.sort_values("eta0")
        eta = g["eta0"].to_numpy(float)
        y = g[metric_col].to_numpy(float)
        color = colors[idx % len(colors)]
        ax.plot(eta, y, marker="o", lw=1.8, color=color, label=f"hidden={hidden}")
        # Highlight the optimum for this width.
        bi = int(np.nanargmax(y))
        ax.scatter([eta[bi]], [y[bi]], s=180, marker="*", color=color, zorder=5,
                   edgecolors="black", linewidths=0.6)
        ax.axvline(eta[bi], color=color, ls="--", alpha=0.35)

    ax.set_xscale("log")
    ax.set_xlabel("GRPO base learning rate  $\\eta_0$  (CompleteP)")
    ax.set_ylabel("test proof-accuracy (final eval_reward)")
    ax.set_title("GRPO learning-rate transfer across width\n(★ = best $\\eta_0$ per width)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    out = output_dir / "lr_transfer.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"\nSaved plot: {out}")


def main():
    args = parse_args()
    run_dirs = [d for d in glob.glob(args.runs_glob) if os.path.isdir(d)]
    if not run_dirs:
        raise SystemExit(f"No run directories matched: {args.runs_glob}")
    df = collect(run_dirs, args.metric)
    if df.empty:
        raise SystemExit("No runs with usable eval metrics found yet.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.csv"
    df.sort_values(["hidden_size", "eta0"]).to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")

    # Report the best eta0 per width and whether they agree. Transfer is judged
    # on the FINAL evaluation point of each run (final_eval_reward), i.e. the
    # accuracy each LR reaches at the end of training, not the best-ever value.
    print("\nBest eta0 by width (transfer check, on final eval point):")
    best_by_width = {}
    for hidden, g in df.groupby("hidden_size"):
        g = g.sort_values("eta0")
        bi = int(np.nanargmax(g["final_eval_reward"].to_numpy(float)))
        best_eta = float(g["eta0"].to_numpy(float)[bi])
        best_by_width[int(hidden)] = best_eta
        print(f"  hidden={hidden}: argmax eta0 = {best_eta:g}  "
              f"(final acc={g['final_eval_reward'].to_numpy(float)[bi]:.3f})")
    if len(set(best_by_width.values())) == 1 and len(best_by_width) > 1:
        print("  => TRANSFER: all widths share the same optimal eta0.")
    elif len(best_by_width) > 1:
        print("  => optima differ; inspect the curve (adjacent grid points / noise).")

    plot(df, args.output_dir)


if __name__ == "__main__":
    main()
