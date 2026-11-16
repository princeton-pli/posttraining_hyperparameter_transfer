#!/usr/bin/env python
"""Paper-style GRPO learning-rate panels for the 3B model (llama3b_pli GRPO sweeps).

Evaluation reward against the GRPO learning rate for the 3B runs (width 3072, depth 28), "Standard" (baseline) and
"Scaled" (CompleteP) panels side by side, in the layout and style of plot_grpo_mlp4_lr_transfer.py. There is a single
model size, so the curves are the seeds: 42 is the sweep (launcher profile llama3b_pli_grpo), 1 the comparison set
(llama3b_pli_grpo_seeds).

Data: the GRPO run directories
    outputs/grpo_sft_best_mlp4_10B_pli_<task>_3072_<arm>_lr<lr>_ng8_*      (seed replicates carry mlp4_10B_pli_s<seed>)
The 3B runs keep no checkpoints, so a run that is still training has no trainer_state.json: its evals are read from
the log dicts the trainer prints to train.log. A finished run is read from its top-level trainer_state.json, whose eval
history ends at the last periodic eval (the end-of-training eval is only in W&B), as for every other GRPO figure.
Run status and markers are those of plot_grpo_mlp4_depth_lr_transfer.py: done (filled), stopped (cross), running
(open, --include-running only), pending (not drawn).

Writes results/grpo_llama3b_lr_transfer/run_metrics.csv (one row per run directory, all statuses) and
<task>_baseline_vs_scaled.{png,pdf,svg} (suffix _with_running under --include-running).

Usage:
    python src/plot_grpo_llama3b_lr_transfer.py [--task gsm8k ...] [--metric late|final|best] [--include-running]
"""

import argparse
import json
import math
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from plot_grpo_mlp4_depth_lr_transfer import MARKER_KEY, MARKERS, run_status
from plot_grpo_mlp4_lr_transfer import METRIC_COLUMN, METRIC_LABEL, PANELS, TASKS, log2_ticks, style_axis
from plot_grpo_wide_lr_transfer import PAPER_STYLE

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"
OUT_DIR = REPO_ROOT / "results/grpo_llama3b_lr_transfer"
RUN_RE = re.compile(r"grpo_sft_best_mlp4_10B_pli_(?P<task>gsm8k|numina|kodcode|wikisql|if)_(?P<width>\d+)"
                    r"_(?P<arm>baseline|completep)_lr(?P<lr>[0-9.e-]+)_ng8_")
SEED_RE = re.compile(r"_mlp4_10B_pli_s(?P<seed>\d+)_lr")
CHAIN_SEED = 42
EVAL_LOG_RE = re.compile(r"\{[^{}]*'eval_reward':[^{}]*\}")   # the trainer's printed eval log dict
# One colour per seed, fixed by the seed itself (colourblind-safe categorical order: blue, orange, aqua).
SEED_COLORS = {42: "#2a78d6", 1: "#eb6834", 2: "#1baf7a"}


def load_evals(run_dir):
    """Eval log entries in training order: trainer_state.json once it exists, else the dicts printed to train.log."""
    state = run_dir / "trainer_state.json"
    if state.exists():
        history = json.loads(state.read_text())["log_history"]
        return sorted((e for e in history if "eval_reward" in e), key=lambda e: e["step"])
    log = run_dir / "train.log"
    if not log.exists():
        return []
    text = log.read_text(errors="replace")
    return [json.loads(m.group(0).replace("'", '"').replace("nan", "NaN")) for m in EVAL_LOG_RE.finditer(text)]


def eval_columns(evals):
    """Reward columns of one run from its eval log entries in training order (only n_evals when it has none)."""
    row = {"n_evals": len(evals)}
    if evals:
        late = evals[-2:]
        row.update(
            n_eval_prompts=round(evals[0]["eval_runtime"] * evals[0]["eval_samples_per_second"]),
            first_eval_reward=evals[0]["eval_reward"],
            late_eval_reward=sum(e["eval_reward"] for e in late) / len(late), final_eval_reward=evals[-1]["eval_reward"],
            best_eval_reward=max(e["eval_reward"] for e in evals),
            late_eval_len=sum(e.get("eval_completions/mean_length", float("nan")) for e in late) / len(late),
            late_eval_truncated=sum(e.get("eval_completions/clipped_ratio", float("nan")) for e in late) / len(late),
        )
    return row


def load_run(run_dir, now):
    m = RUN_RE.search(run_dir.name)
    if not m:
        return None
    sm = SEED_RE.search(run_dir.name)
    row = {"task": m["task"], "hidden_size": int(m["width"]), "parameterization": m["arm"],
           "seed": int(sm["seed"]) if sm else CHAIN_SEED,
           "grpo_lr": float(m["lr"]), "log2_lr": round(math.log2(float(m["lr"]))),
           "status": run_status(run_dir, now), "run_dir": run_dir.name}
    row.update(eval_columns(load_evals(run_dir)))
    return row


def collect():
    now = time.time()
    rows = [load_run(p, now) for p in sorted(OUTPUTS.glob("grpo_sft_best_mlp4_10B_pli_*"))]
    df = pd.DataFrame([r for r in rows if r is not None])
    # evals of a full run per (task, arm): the count the group's finished runs reached
    full = df[df["status"] == "done"].groupby(["task", "parameterization"])["n_evals"].max().rename("full_n_evals")
    df = df.join(full, on=["task", "parameterization"])
    return df.sort_values(["task", "parameterization", "seed", "grpo_lr"]).reset_index(drop=True)


def plot_task(name, points, drawn, metric, stem):
    """`points`: every run directory of the task (fixes the x range); `drawn`: the runs to plot."""
    seeds = sorted(drawn["seed"].unique(), key=lambda s: (s != CHAIN_SEED, s))
    column = METRIC_COLUMN[metric]
    limits = log2_ticks(list(points["grpo_lr"]))
    ymax = max(0.05, drawn[column].max() * 1.12)
    ylim = (-ymax * 0.025, ymax)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.21, top=0.82, wspace=0.08)
    for ax, (arm, title) in zip(axes, PANELS):
        for seed in seeds:
            g = drawn[(drawn["parameterization"] == arm) & (drawn["seed"] == seed)].sort_values("grpo_lr")
            ax.plot(g["grpo_lr"], g[column], color=SEED_COLORS[seed])
            for status, marker in MARKERS.items():
                sel = g[g["status"] == status]
                ax.plot(sel["grpo_lr"], sel[column], linestyle="none", color=SEED_COLORS[seed], zorder=5, **marker)
        ax.set_title(title, pad=7)
        style_axis(ax, limits, ylim)
    axes[0].set_ylabel("Evaluation reward")
    loc = TASKS[name]["legend_loc"]
    handles = [Line2D([], [], color=SEED_COLORS[s], marker="o", label=str(s)) for s in seeds]
    axes[0].legend(handles=handles, title="Seed", loc=loc)
    key = [Line2D([], [], color="0.3", linestyle="none", label=label, **MARKERS[status])
           for status, label in MARKER_KEY.items() if (drawn["status"] == status).any()]
    if key:
        axes[1].legend(handles=key, loc=loc)
    fig.supxlabel(r"GRPO learning rate $\eta$", fontsize=10, y=0.03)
    fig.suptitle(f"{TASKS[name]['title']} (3B)", y=0.97)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{extension}", dpi=300)
    plt.close(fig)
    print(f"saved {OUT_DIR / stem}.{{png,pdf,svg}}")


def report(name, points, drawn, metric):
    column = METRIC_COLUMN[metric]
    counts = points["status"].value_counts()
    print(f"\n{TASKS[name]['title']} (3B): " + ", ".join(f"{counts.get(s, 0)} {s}" for s in ("done", "stopped", "running", "pending"))
          + f"; reward = {METRIC_LABEL[metric]}")
    for (arm, seed), g in drawn.groupby(["parameterization", "seed"]):
        cells = []
        for r in g.sort_values("grpo_lr").itertuples():
            full = "?" if pd.isna(r.full_n_evals) else int(r.full_n_evals)
            progress = "" if r.status == "done" else f" [{r.status}, {r.n_evals}/{full} evals]"
            cells.append(f"2^{r.log2_lr} {getattr(r, column):.3f}{progress}")
        print(f"  {arm:<9} seed {seed:<3} " + "; ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=sorted(METRIC_LABEL), default="late")
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="task to plot (repeatable); defaults to every task with runs to draw")
    parser.add_argument("--include-running", action="store_true",
                        help="also draw runs that are still training (open markers) from the evals in their train.log")
    args = parser.parse_args()

    df = collect()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "run_metrics.csv", index=False)
    print(f"{len(df)} runs -> {OUT_DIR / 'run_metrics.csv'}")
    shown = ["done", "stopped"] + (["running"] if args.include_running else [])
    column = METRIC_COLUMN[args.metric]
    for name in args.task or [t for t in TASKS if (df["task"] == t).any()]:
        points = df[df["task"] == name]
        drawn = points[points["status"].isin(shown) & points[column].notna()] if column in points else points.iloc[:0]
        if drawn.empty:
            print(f"{name}: no runs to draw")
            continue
        stem = (f"{name}_baseline_vs_scaled" + ("" if args.metric == "late" else f"_{args.metric}")
                + ("_with_running" if args.include_running else ""))
        with plt.rc_context(PAPER_STYLE):
            plot_task(name, points, drawn, args.metric, stem)
        report(name, points, drawn, args.metric)


if __name__ == "__main__":
    main()
