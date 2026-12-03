#!/usr/bin/env python
"""Paper-style GRPO learning-rate transfer panels: the mlp4_10B width sweep plus the 3B model.

The width figure of plot_grpo_mlp4_lr_transfer.py (evaluation reward against the GRPO learning rate, one curve per
width, "Standard" and "Scaled" panels, viridis, log2 axis) with the 3B runs of plot_grpo_llama3b_lr_transfer.py added
as a fourth curve. Note that 3072 is not a pure width point: the width sweep is 512 / 1024 / 2048 at depth 8 with the
Llama-3.2-1B template and MLP ratio 4, the 3B model is 3072 at depth 28 with the Llama-3.2-3B template (MLP 8192).

Each curve is, per learning rate, the mean over the selected seeds that have FINISHED (filled marker, thin lines for
the individual seeds as in the width figure). Where no seed has finished yet the point is the mean over the runs still
training, at their latest evals (--include-running only; only 3B runs are ever in that state, their evals come from
train.log). Such a point is drawn like a finished one, with no marker or legend entry of its own; the printed report
and the `status` column of curve_points.csv still say which points are not finished. Stopped runs (wall-time kill)
rank between the two and are drawn as crosses.

--seed-style band replaces the thin per-seed lines by a light band of the curve's colour spanning the mean +- one
standard deviation across seeds at each learning rate (sample SD, n - 1, over the seeds the mean is taken over; the
lower edge is clipped at zero reward), which shows the mean and the seed-to-seed spread without overlapping lines. A
rate with a single seed has no band: its spread is unknown, not zero.

Tasks: by default every task that has 3B runs to draw; with --seed-style band also every task with seed replicates,
whether or not it has 3B results yet (its 3B curve appears once those runs exist). The colour of a width is fixed
over the four sizes, so it is the same in every figure of the set.

Instruction following (task `if`) is drawn like every other task since its width sweeps ran on the mlp4_10B chain
(November 2026, seeds 42 and 1). --if-earlier-chain redraws the stop-gap figure made before those runs existed, written
to if_baseline_vs_scaled_earlier_chain*: the 512 / 1024 / 2048 curves are then the 1000-step sweeps of the EARLIER chain
(September 2026, before the MLP fix: MLP width 8192 at every hidden size, per-width pretraining budgets, Scaled 2048
from the eta0 = 1e-3 pretrain; run names from the registry of plot_grpo_task_lr_transfer.py), next to the 3B runs of
the new chain. Every finished run of those sweeps is drawn, on its own grid: powers of two plus the decade grid 1e-5 /
5e-5 / 1e-4 / 5e-4 at 512 and 1024, so 2^-11 and 5e-4 are two separate runs 0.03 octaves apart. --if-grid pow2 keeps
only the powers of two; --if-drop-blanked leaves out the two collapsed Scaled 2^-11 runs (512, 1024) that are blank in
the September figure table results/grpo_all_tasks/results_wide.csv. The `source` column of curve_points.csv says which
chain a curve is from; the earlier-chain variant is not written to it.

Excluded runs: EXCLUDED_RUNS lists single runs the user has ruled out as outliers. They are left out of this figure and
of everything else built on this collector (regret scatters, regret tables); --keep-excluded puts them back. The
learning rate of an excluded run is then the mean over its remaining seeds.

Writes results/grpo_mlp4_10B_with_3b_lr_transfer/<task>_baseline_vs_scaled[_band][_with_running].{png,pdf,svg} and
curve_points.csv (the plotted points with the seed SD, minimum and maximum).

Usage:
    python src/plot_grpo_mlp4_with_3b_lr_transfer.py [--task gsm8k ...] [--metric late|final|best] [--seeds all|42|42,1]
                                                     [--seed-style lines|band] [--include-running]
                                                     [--if-earlier-chain [--if-grid all|pow2] [--if-drop-blanked]]
                                                     [--keep-excluded]
"""

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from plot_grpo_llama3b_lr_transfer import CHAIN_SEED, collect as collect_3b, eval_columns
from plot_grpo_mlp4_depth_lr_transfer import MARKER_KEY, MARKERS, run_status
from plot_grpo_mlp4_lr_transfer import (METRIC_COLUMN, METRIC_LABEL, PANELS, TASKS, collect as collect_widths, find_trainer_state,
                                        log2_ticks, style_axis)
from plot_grpo_task_lr_transfer import OUTPUTS, TASKS as EARLIER_TASKS
from plot_grpo_wide_lr_transfer import PAPER_STYLE

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results/grpo_mlp4_10B_with_3b_lr_transfer"
WIDTH_3B = 3072
ALL_WIDTHS = (512, 1024, 2048, WIDTH_3B)   # fixes each width's colour, also in a figure where one of them has no runs yet
WIDTH_LABEL = {WIDTH_3B: "3072 (3B)"}
STATUS_RANK = ["done", "stopped", "running"]   # a learning rate is drawn from the best-ranked status any of its seeds has
KEYS = ["task", "hidden_size", "parameterization", "seed", "grpo_lr", "log2_lr", "status", "n_eval_prompts", "source"]
# Instruction following under --if-earlier-chain: the width curves come from the earlier chain (see the module docstring).
IF_TASK = "if"
IF_SERIES = "1000 steps"   # the series of the earlier registry with the 3B runs' step budget
# Blank in the September figure table (results/grpo_all_tasks/results_wide.csv): both runs collapsed while their 5e-4
# neighbours, 0.03 octaves away, did not. Drawn by default; --if-drop-blanked reproduces that table.
IF_BLANKED = {("completep", 512, "0.00048828125"), ("completep", 1024, "0.00048828125")}
# Runs left out of every figure and table built on collect(), keyed by (task, parameterization, width, seed, log2 lr).
EXCLUDED_RUNS = {
    (IF_TASK, "completep", WIDTH_3B, 1, -13): "collapsed (late reward 0.204, every completion truncated) while seed 42 "
                                              "reached 0.742; discarded as an outlier at the user's request, 2026-11-30",
}
BAND_ALPHA = 0.22
# Points from runs that are still training look like finished points in this figure (same filled marker, no key entry).
POINT_MARKERS = {"done": MARKERS["done"], "stopped": MARKERS["stopped"], "running": MARKERS["done"]}


def is_pow2(lr):
    return abs(math.log2(lr) - round(math.log2(lr))) < 1e-9


def lr_label(lr):
    """2^k for a power of two, the decimal otherwise (the earlier chain also ran a decade grid)."""
    return f"2^{round(math.log2(lr))}" if is_pow2(lr) else f"{lr:g}"


def collect_earlier_if(grid="all", drop_blanked=False):
    """The instruction-following width sweeps of the earlier chain, one row per finished run, in the columns of
    plot_grpo_llama3b_lr_transfer.load_run. Those runs used run_grpo.sh's default seed."""
    now = time.time()
    task = EARLIER_TASKS[IF_TASK]
    rows = []
    for arm, by_width in task["runs"].items():
        for width, entry in by_width.items():
            for lr in task["lrs"]:
                run_dir = OUTPUTS / entry[IF_SERIES].format(lr=lr)
                if not run_dir.is_dir() or (grid == "pow2" and not is_pow2(float(lr))):
                    continue
                if drop_blanked and (arm, width, lr) in IF_BLANKED:
                    continue
                state = find_trainer_state(run_dir)
                history = json.loads(state.read_text())["log_history"] if state else []
                evals = sorted((e for e in history if "eval_reward" in e), key=lambda e: e["step"])
                rows.append({"task": IF_TASK, "hidden_size": width, "parameterization": arm, "seed": CHAIN_SEED,
                             "grpo_lr": float(lr), "log2_lr": round(math.log2(float(lr))),
                             "status": run_status(run_dir, now), "run_dir": run_dir.name, **eval_columns(evals)})
    return pd.DataFrame(rows)


def excluded_mask(df):
    keys = zip(df["task"], df["parameterization"], df["hidden_size"], df["seed"], df["log2_lr"])
    return pd.Series([key in EXCLUDED_RUNS for key in keys], index=df.index, dtype=bool)


def excluded_note(tasks):
    """One line per excluded run of the given tasks, for the report and the table files."""
    return [f"Excluded run: {TASKS[task]['title']}, {dict(PANELS)[arm]}, width {WIDTH_LABEL.get(width, width)}, seed {seed}, "
            f"lr 2^{exp}: {reason}." for (task, arm, width, seed, exp), reason in EXCLUDED_RUNS.items() if task in tasks]


def collect(seeds, include_running, if_earlier_chain=False, if_grid="all", if_drop_blanked=False, keep_excluded=False):
    """Width-sweep and 3B runs in one frame. `if_earlier_chain` swaps the instruction-following width runs of the
    mlp4_10B chain for the earlier chain's (the stop-gap figure; `if_grid` / `if_drop_blanked` select among them).
    The runs of EXCLUDED_RUNS are dropped unless `keep_excluded`."""
    widths = collect_widths(include_running=False, seeds=seeds).assign(status="done", source="mlp4_10B")
    big = collect_3b().assign(source="mlp4_10B_pli")
    shown = ["done", "stopped"] + (["running"] if include_running else [])
    big = big[big["status"].isin(shown) & big["late_eval_reward"].notna()]
    frames = [widths, big]
    if if_earlier_chain:
        frames[0] = widths[widths["task"] != IF_TASK]
        earlier = collect_earlier_if(if_grid, if_drop_blanked).assign(source="pre_mlp_fix")
        frames.append(earlier[(earlier["status"] == "done") & earlier["late_eval_reward"].notna()])
    columns = KEYS + list(METRIC_COLUMN.values())
    df = pd.concat([f[columns] for f in frames], ignore_index=True)
    if seeds != "all":
        df = df[(df["source"] == "mlp4_10B") | df["seed"].isin(seeds)]   # collect_widths has already applied the filter
    if not keep_excluded:
        df = df[~excluded_mask(df)]
    return df.reset_index(drop=True)


def curve(sel, column):
    """One point per learning rate: the mean over the seeds in the best-ranked status present at that rate."""
    rows = []
    for lr, g in sel.groupby("grpo_lr"):
        status = next(s for s in STATUS_RANK if (g["status"] == s).any())
        use = g[g["status"] == status]
        rows.append({"grpo_lr": lr, "log2_lr": int(use["log2_lr"].iloc[0]), "lr_label": lr_label(lr),
                     "source": use["source"].iloc[0], column: use[column].mean(), "status": status,
                     "seed_sd": use[column].std() if len(use) > 1 else float("nan"),   # sample SD (n - 1)
                     "seed_min": use[column].min(), "seed_max": use[column].max(),
                     "n_seeds": len(use), "seeds": " ".join(str(s) for s in sorted(use["seed"]))})
    return pd.DataFrame(rows)


def band_edges(c, column):
    """Mean -+ one seed SD (NaN where a rate has a single seed); a reward cannot be negative, so the lower edge stops at 0."""
    return (c[column] - c["seed_sd"]).clip(lower=0.0), c[column] + c["seed_sd"]


def draw_seed_band(ax, c, column, color):
    """Mean +- one SD across seeds, over consecutive learning rates that have at least two seeds; a multi-seed rate
    whose neighbours are single-seed gets a vertical bar instead (a band needs two points)."""
    lo, hi = band_edges(c, column)
    multi = (c["n_seeds"] >= 2).to_numpy()
    ax.fill_between(c["grpo_lr"], lo, hi, where=multi, color=color, alpha=BAND_ALPHA, linewidth=0)
    lone = multi & ~np.r_[False, multi[:-1]] & ~np.r_[multi[1:], False]
    ax.vlines(c["grpo_lr"][lone], lo[lone], hi[lone], color=color, alpha=2 * BAND_ALPHA, linewidth=2.5)


def plot_task(name, points, metric, stem, seed_style):
    widths = sorted(points["hidden_size"].unique())
    cmap = plt.get_cmap("viridis")
    colors = {w: cmap(0.06 + 0.79 * i / (len(ALL_WIDTHS) - 1)) for i, w in enumerate(ALL_WIDTHS)}
    column = METRIC_COLUMN[metric]
    limits = log2_ticks(list(points["grpo_lr"]))
    curves = []

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.21, top=0.82, wspace=0.08)
    for ax, (arm, _) in zip(axes, PANELS):
        for width in widths:
            sel = points[(points["parameterization"] == arm) & (points["hidden_size"] == width)]
            if sel.empty:
                continue
            seeds = sorted(sel["seed"].unique())
            c = curve(sel, column)
            if seed_style == "band":
                draw_seed_band(ax, c, column, colors[width])
            elif len(seeds) > 1:   # thin line per seed; NaN at a rate the seed is missing breaks the line instead of bridging it
                curve_lrs = sorted(sel["grpo_lr"].unique())
                for seed in seeds:
                    g = sel[sel["seed"] == seed].set_index("grpo_lr")[column]
                    g = g.reindex([lr for lr in curve_lrs if g.index.min() <= lr <= g.index.max()])
                    ax.plot(g.index, g.to_numpy(), color=colors[width], linewidth=0.6, alpha=0.45)
            ax.plot(c["grpo_lr"], c[column], color=colors[width])
            for status, marker in POINT_MARKERS.items():
                s = c[c["status"] == status]
                ax.plot(s["grpo_lr"], s[column], linestyle="none", color=colors[width], zorder=5, **marker)
            curves.append(c.assign(task=name, parameterization=arm, hidden_size=width))
    curves = pd.concat(curves, ignore_index=True)
    top = max(points[column].max(), curves[column].max())
    if seed_style == "band":   # mean + SD can exceed the highest single seed
        top = max(top, band_edges(curves, column)[1].max())
    ymax = max(0.05, top * 1.12)
    for ax, (_, title) in zip(axes, PANELS):
        ax.set_title(title, pad=7)
        style_axis(ax, limits, (-ymax * 0.025, ymax))
    axes[0].set_ylabel("Evaluation reward")
    # four entries no longer fit the width figure's fixed corner on every task (kodcode: the 1024 curve starts at 0.10),
    # so matplotlib places both legends where they cover the least data
    loc = "best"
    handles = [Line2D([], [], color=colors[w], marker="o", label=WIDTH_LABEL.get(w, str(w))) for w in widths]
    axes[0].legend(handles=handles, title="Width", loc=loc)
    key = [Line2D([], [], color="0.3", linestyle="none", label=label, **MARKERS[status])
           for status, label in MARKER_KEY.items() if status != "running" and (curves["status"] == status).any()]
    if seed_style == "band":
        key.insert(0, Patch(facecolor="0.3", edgecolor="none", alpha=1.5 * BAND_ALPHA, label=r"$\pm$1 SD over seeds"))
    if key:
        axes[1].legend(handles=key, loc=loc)
    fig.supxlabel(r"GRPO learning rate $\eta$", fontsize=10, y=0.03)
    fig.suptitle(TASKS[name]["title"], y=0.97)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{extension}", dpi=300)
    plt.close(fig)
    print(f"saved {OUT_DIR / stem}.{{png,pdf,svg}}")
    return curves


def tasks_with_seed_replicates(df):
    """Tasks in which some curve has at least two learning rates run with more than one seed. A single stray replicate
    run (wikisql has one left from a cancelled seed sweep) does not make a seed band."""
    seeds = df.groupby(["task", "parameterization", "hidden_size", "log2_lr"])["seed"].nunique()
    per_curve = (seeds >= 2).groupby(["task", "parameterization", "hidden_size"]).sum()
    return set(per_curve[per_curve >= 2].index.get_level_values("task"))


def report(name, curves, metric):
    column = METRIC_COLUMN[metric]
    print(f"\n{TASKS[name]['title']}: best GRPO lr per curve ({METRIC_LABEL[metric]})")
    for (arm, width), g in curves.groupby(["parameterization", "hidden_size"]):
        g = g.sort_values("grpo_lr")
        best = g.loc[g[column].idxmax()]
        partial = g[g["status"] != "done"]
        note = "" if partial.empty else "; not finished: " + ", ".join(partial["lr_label"])
        if best["source"] == "pre_mlp_fix":
            note += "; earlier chain (pre MLP fix)"
        print(f"  {arm:<9} width {width:<5} lr {best['lr_label']}: reward {best[column]:.3f} ({best['status']}, "
              f"{best['n_seeds']} seed(s)); lrs {g['lr_label'].iloc[0]}..{g['lr_label'].iloc[-1]} ({len(g)}){note}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=sorted(METRIC_LABEL), default="late")
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="task to plot (repeatable); defaults to every task with 3B runs to draw, plus, with "
                             "--seed-style band, every task that has seed replicates")
    parser.add_argument("--seeds", default="all", help="comma-separated seeds to use, or 'all' (default)")
    parser.add_argument("--seed-style", choices=["lines", "band"], default="lines",
                        help="show the individual seeds as thin lines (default) or as a +-1 SD band around the mean")
    parser.add_argument("--include-running", action="store_true",
                        help="also use 3B runs that are still training, at their latest evals (drawn like finished points)")
    parser.add_argument("--if-earlier-chain", action="store_true",
                        help="instruction following: take the 512 / 1024 / 2048 curves from the earlier chain (before the MLP "
                             "fix) instead of the mlp4_10B chain; writes if_baseline_vs_scaled_earlier_chain*")
    parser.add_argument("--if-grid", choices=["all", "pow2"], default="all",
                        help="with --if-earlier-chain: every finished run (default) or powers of two only")
    parser.add_argument("--if-drop-blanked", action="store_true",
                        help="with --if-earlier-chain: leave out the two collapsed Scaled 2^-11 runs (512, 1024) that are "
                             "blank in the September figure table")
    parser.add_argument("--keep-excluded", action="store_true", help="also use the runs listed in EXCLUDED_RUNS")
    args = parser.parse_args()
    if (args.if_grid != "all" or args.if_drop_blanked) and not args.if_earlier_chain:
        parser.error("--if-grid / --if-drop-blanked select among the earlier chain's runs: add --if-earlier-chain")

    seeds = "all" if args.seeds == "all" else [int(x) for x in args.seeds.split(",")]
    df = collect(seeds, args.include_running, if_earlier_chain=args.if_earlier_chain, if_grid=args.if_grid,
                 if_drop_blanked=args.if_drop_blanked, keep_excluded=args.keep_excluded)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected = set(df[df["hidden_size"] == WIDTH_3B]["task"])
    if args.seed_style == "band":
        selected |= tasks_with_seed_replicates(df)
    all_curves = []
    for name in args.task or [t for t in TASKS if t in selected]:
        points = df[df["task"] == name]
        if points.empty:
            print(f"{name}: no runs")
            continue
        stem = (f"{name}_baseline_vs_scaled" + ("" if args.metric == "late" else f"_{args.metric}")
                + ("_band" if args.seed_style == "band" else "") + ("_with_running" if args.include_running else ""))
        earlier = name == IF_TASK and args.if_earlier_chain
        if earlier:
            stem += ("_earlier_chain" + ("_pow2" if args.if_grid == "pow2" else "")
                     + ("_blanked_dropped" if args.if_drop_blanked else ""))
        with plt.rc_context(PAPER_STYLE):
            curves = plot_task(name, points, args.metric, stem, args.seed_style)
        report(name, curves, args.metric)
        if not args.keep_excluded:
            print("".join(f"  {line}\n" for line in excluded_note([name])), end="")
        if not earlier:   # curve_points.csv holds the mlp4_10B chain only
            all_curves.append(curves)
    if all_curves:
        out, path = pd.concat(all_curves, ignore_index=True), OUT_DIR / "curve_points.csv"
        if args.task and path.exists():   # a --task run replaces its own tasks' rows and keeps the other tasks'
            kept = pd.read_csv(path)
            out = pd.concat([kept[~kept["task"].isin(out["task"])], out], ignore_index=True)
        out.to_csv(path, index=False)
        print(f"\nplotted points -> {path}")


if __name__ == "__main__":
    main()
