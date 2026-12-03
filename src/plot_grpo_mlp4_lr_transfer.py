#!/usr/bin/env python
"""Paper-style GRPO learning-rate transfer panels for the mlp4_10B chain.

The mlp4_10B chain re-pretrains every width on the same 10B tokens with the MLP
width tied to the hidden size (intermediate = 4 x hidden) after the constant-8192
intermediate-size bug.  This draws evaluation reward against the GRPO learning
rate, one curve per width, "Standard" (baseline) and "Scaled" (CompleteP) panels
side by side, viridis palette, log2 axis: the layout of
plot_grpo_clip_transfer_panels.py with the axes of plot_grpo_wide_lr_transfer.py.

Data: the GRPO run directories
    outputs/grpo_sft_best_mlp4_10B_<task>_<width>_<arm>_lr<lr>_ng8_*
(trainer_state.json at the top level or in the newest checkpoint).  Only
finished runs (train_results.json present) are drawn unless --include-running.
Those runs start from the SFT run picked per width (lowest eval loss).  Where an
arm was rerun from one pinned SFT rate, directories
    outputs/grpo_sft_best_mlp4_10B_sft<rate>_<task>_<width>_<arm>_lr<lr>_ng8_*
(WikiSQL Scaled at 1024 / 2048 from the 1e-3 SFT run, the width-512 optimum), the
pinned runs replace the picked ones of that task, arm and width: see
prefer_pinned_sft.  The `sft_chain` column of run_metrics.csv says which is which.
Writes results/grpo_mlp4_10B_lr_transfer/run_metrics.csv (one row per run),
results_wide.csv (the plot_grpo_wide_lr_transfer.py input format) and
<task>_baseline_vs_scaled.{png,pdf,svg}.

Usage:
    python src/plot_grpo_mlp4_lr_transfer.py [--task gsm8k ...] [--metric late|final|best] [--include-running] [--seeds 42|1,2|all]

Seed replicates (dir names carrying `mlp4_10B_s<seed>`) get a `seed` column; the chain's own runs are seed 42.
With several seeds selected, each width is drawn as a bold mean curve plus one thin line per seed.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator, NullLocator

from plot_grpo_wide_lr_transfer import PAPER_STYLE

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"
OUT_DIR = REPO_ROOT / "results/grpo_mlp4_10B_lr_transfer"
RUN_RE = re.compile(r"grpo_sft_best_mlp4_10B_(?:(?P<sft>sft[0-9.e-]+)_)?(?P<task>gsm8k|numina|kodcode|wikisql|if)_(?P<width>\d+)"
                    r"_(?P<arm>[a-z]+)_lr(?P<lr>[0-9.e-]+)_ng8_")
SEED_RE = re.compile(r"_mlp4_10B(?:_sft[0-9.e-]+)?_s(?P<seed>\d+)_lr")   # seed replicates (launcher profiles *_seeds / *_seed1)
CHAIN_SEED = 42                                       # the chain's own runs use run_grpo.sh's default seed
# Clip-coefficient sweep runs (launch_mlp4_chain.py --profile width_sweep_clip) share the LR sweep's name prefix but run
# mu > 1 at one lr per width: they are not LR-sweep points and are skipped here.
CLIP_RE = re.compile(r"_mu\d+_eps")
PANELS = [("baseline", "Standard"), ("completep", "Scaled")]
TASKS = {
    "gsm8k": {"title": "GSM8k-Aug", "legend_loc": "lower left"},
    "numina": {"title": "NuminaMath-CoT", "legend_loc": "upper right"},
    "kodcode": {"title": "KodCode", "legend_loc": "lower left"},
    "wikisql": {"title": "WikiSQL", "legend_loc": "lower left"},
    "if": {"title": "Instruction following", "legend_loc": "lower left"},
}
METRIC_COLUMN = {"late": "late_eval_reward", "final": "final_eval_reward", "best": "best_eval_reward"}
METRIC_LABEL = {"late": "mean of last two evals", "final": "final eval", "best": "best eval"}


def find_trainer_state(run_dir):
    top = run_dir / "trainer_state.json"
    if top.exists():
        return top
    checkpoints = sorted(run_dir.glob("checkpoint-*/trainer_state.json"),
                         key=lambda p: int(p.parent.name.split("-")[1]))
    return checkpoints[-1] if checkpoints else None


def load_run(run_dir):
    """Metrics of one GRPO run: the reward statistics used by analyze_grpo_task_transfer.py."""
    m = RUN_RE.search(run_dir.name)
    if not m or CLIP_RE.search(run_dir.name):
        return None
    sm = SEED_RE.search(run_dir.name)
    row = {"task": m["task"], "hidden_size": int(m["width"]), "parameterization": m["arm"],
           "seed": int(sm["seed"]) if sm else CHAIN_SEED,
           "grpo_lr": float(m["lr"]), "log2_lr": round(math.log2(float(m["lr"]))),
           "sft_chain": m["sft"] or "",   # "" = the SFT run picked per width, "sft1e-3" = pinned to that SFT rate
           "complete": (run_dir / "train_results.json").exists(), "run_dir": run_dir.name}
    state_path = find_trainer_state(run_dir)
    if state_path is None:
        return row
    state = json.loads(state_path.read_text())
    history = state["log_history"]
    evals = sorted((e for e in history if "eval_reward" in e), key=lambda e: e["step"])
    row.update(last_step=state["global_step"], max_steps=state["max_steps"], n_evals=len(evals))
    if evals:
        late = [e["eval_reward"] for e in evals[-2:]]
        row.update(
            n_eval_prompts=round(evals[0]["eval_runtime"] * evals[0]["eval_samples_per_second"]),
            first_eval_step=evals[0]["step"], first_eval_reward=evals[0]["eval_reward"],
            late_eval_reward=sum(late) / len(late), final_eval_reward=evals[-1]["eval_reward"],
            best_eval_reward=max(e["eval_reward"] for e in evals),
            late_eval_len=sum(e.get("eval_completions/mean_length", float("nan")) for e in evals[-2:]) / len(late),
        )
    return row


def prefer_pinned_sft(df):
    """Where a task, arm and width has runs started from one pinned SFT rate, keep those and drop the runs started
    from the per-width SFT pick. The Scaled arm reuses the width-512 SFT optimum at every width; WikiSQL's pick at
    1024 / 2048 was another rate (5e-4), so those widths were rerun from the 1e-3 SFT run with both seeds."""
    pinned = df["sft_chain"] != ""
    has_pinned = pinned.groupby([df[c] for c in ("task", "parameterization", "hidden_size")]).transform("any")
    return df[pinned | ~has_pinned]


def collect(include_running, seeds):
    rows = [load_run(Path(p)) for p in sorted(glob.glob(str(OUTPUTS / "grpo_sft_best_mlp4_10B_*")))]
    rows = [r for r in rows if r is not None and "late_eval_reward" in r]
    df = pd.DataFrame(rows).sort_values(["task", "parameterization", "hidden_size", "seed", "grpo_lr"])
    if not include_running:
        df = df[df["complete"]]
    df = prefer_pinned_sft(df)
    if seeds != "all":
        df = df[df["seed"].isin(seeds)]
    return df.reset_index(drop=True)


def write_tables(df):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "run_metrics.csv", index=False)
    exponents = sorted(df["log2_lr"].unique())
    columns = ["task", "parameterization", "hidden_size", "series"] + [f"2^{e}" for e in exponents]
    with (OUT_DIR / "results_wide.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for (task, arm, width), g in df[df["seed"] == CHAIN_SEED].groupby(["task", "parameterization", "hidden_size"]):
            by_exp = dict(zip(g["log2_lr"], g["late_eval_reward"]))   # results_wide.csv: chain seed only (series "")
            writer.writerow([task, arm, width, ""] + [f"{by_exp[e]:.6f}" if e in by_exp else "" for e in exponents])


def log2_ticks(values):
    """Powers-of-two ticks, every other power for wide sweeps (as in plot_grpo_wide_lr_transfer.py)."""
    min_exponent = math.floor(math.log2(min(values)))
    max_exponent = math.ceil(math.log2(max(values)))
    stride = 2 if max_exponent - min_exponent > 6 else 1
    exponents = list(range(min_exponent, max_exponent + 1, stride))
    if exponents[-1] != max_exponent:
        exponents.append(max_exponent)
    return {"xlim": (2.0 ** (min_exponent - 0.18), 2.0 ** (max_exponent + 0.18)),
            "xticks": [2.0 ** e for e in exponents]}


def style_axis(ax, limits, ylim):
    ax.set_xscale("log", base=2)
    ax.set_xlim(limits["xlim"])
    ax.set_ylim(ylim)
    ax.xaxis.set_major_locator(FixedLocator(limits["xticks"]))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=2))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=5, steps=[1, 2, 2.5, 5, 10]))


def plot_task(name, points, metric):
    task = TASKS[name]
    widths = sorted(points["hidden_size"].unique())
    cmap = plt.get_cmap("viridis")
    colors = {w: cmap(0.06 + 0.79 * i / max(1, len(widths) - 1)) for i, w in enumerate(widths)}
    column = METRIC_COLUMN[metric]
    limits = log2_ticks(list(points["grpo_lr"]))
    ymax = max(0.05, points[column].max() * 1.12)
    ylim = (-ymax * 0.025, ymax)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.21, top=0.82, wspace=0.08)
    for ax, (arm, title) in zip(axes, PANELS):
        for width in widths:
            sel = points[(points["parameterization"] == arm) & (points["hidden_size"] == width)]
            if sel.empty:
                continue
            seeds = sorted(sel["seed"].unique())
            if len(seeds) > 1:   # thin line per seed, bold mean over the seeds available at each lr
                curve_lrs = sorted(sel["grpo_lr"].unique())
                for seed in seeds:
                    g = sel[sel["seed"] == seed].set_index("grpo_lr")[column]
                    # NaN at an lr this seed is missing (failed / pending run) breaks the line instead of interpolating across it
                    g = g.reindex([lr for lr in curve_lrs if g.index.min() <= lr <= g.index.max()])
                    ax.plot(g.index, g.to_numpy(), color=colors[width], linewidth=0.6, alpha=0.45, marker="none")
                g = sel.groupby("grpo_lr")[column].mean().reset_index()
                ax.plot(g["grpo_lr"], g[column], color=colors[width], marker="o")
                continue
            g = sel.sort_values("grpo_lr")
            running = ~g["complete"].to_numpy()
            ax.plot(g["grpo_lr"], g[column], color=colors[width], marker="o")
            if running.any():   # open markers for runs that are still training
                ax.plot(g["grpo_lr"].to_numpy()[running], g[column].to_numpy()[running], linestyle="none",
                        marker="o", markerfacecolor="white", color=colors[width], zorder=5)
        ax.set_title(title, pad=7)
        style_axis(ax, limits, ylim)
    axes[0].set_ylabel("Evaluation reward")
    handles = [Line2D([], [], color=colors[w], marker="o", label=str(w)) for w in widths]
    axes[0].legend(handles=handles, title="Width", loc=task["legend_loc"])
    fig.supxlabel(r"GRPO learning rate $\eta$", fontsize=10, y=0.03)
    fig.suptitle(task["title"], y=0.97)
    stem = f"{name}_baseline_vs_scaled" + ("" if metric == "late" else f"_{metric}")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{extension}", dpi=300)
    plt.close(fig)
    print(f"saved {OUT_DIR / stem}.{{png,pdf,svg}}")


def report(name, points, metric):
    column = METRIC_COLUMN[metric]
    print(f"\n{TASKS[name]['title']}: best GRPO lr per curve ({METRIC_LABEL[metric]}); "
          f"{int(points['complete'].sum())} finished runs, {int((~points['complete']).sum())} still running")
    for (arm, width), g0 in points.groupby(["parameterization", "hidden_size"]):
        n_seeds = g0["seed"].nunique()
        g = g0.groupby(["log2_lr", "grpo_lr"], as_index=False).agg({column: "mean", "n_eval_prompts": "first"}) if n_seeds > 1 else g0
        best = g.loc[g[column].idxmax()]
        se = math.sqrt(max(best[column] * (1 - best[column]), 1e-4) / max(best["n_eval_prompts"], 1))
        near = ",".join(f"2^{int(e)}" for e in g[g[column] >= best[column] - se].sort_values("grpo_lr")["log2_lr"])
        spread = ""
        if n_seeds > 1:
            at_best = g0[g0["log2_lr"] == best["log2_lr"]][column]
            spread = f"; {n_seeds} seeds, range at best lr {at_best.min():.3f}-{at_best.max():.3f}"
        print(f"  {arm:<9} width {width:<5} lr 2^{int(best['log2_lr'])}: reward {best[column]:.3f} "
              f"(se {se:.3f}; within 1 se: {near}; {len(g)} lrs{spread})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=sorted(METRIC_LABEL), default="late")
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="task to plot (repeatable); defaults to every task with finished runs")
    parser.add_argument("--seeds", default="42",
                        help="comma-separated seeds to draw, or 'all' (default 42 = the chain's own runs; seed replicates are "
                             "averaged into a bold line with one thin line per seed)")
    parser.add_argument("--include-running", action="store_true",
                        help="also draw unfinished runs (open markers) from their latest checkpoint")
    args = parser.parse_args()

    seeds = "all" if args.seeds == "all" else [int(x) for x in args.seeds.split(",")]
    df = collect(args.include_running, seeds)
    write_tables(df)
    print(f"{len(df)} runs -> {OUT_DIR / 'run_metrics.csv'}")
    for name in args.task or [t for t in TASKS if (df["task"] == t).any()]:
        points = df[df["task"] == name]
        if points.empty:
            print(f"{name}: no runs")
            continue
        with plt.rc_context(PAPER_STYLE):
            plot_task(name, points, args.metric)
        report(name, points, args.metric)


if __name__ == "__main__":
    main()
