#!/usr/bin/env python
"""Paper-style GRPO learning-rate transfer panels across depth (mlp4_5B_depth chain).

Depth analogue of plot_grpo_mlp4_lr_transfer.py, same layout and style: reward against the GRPO learning rate, one
curve per depth at a fixed width, "Standard" (baseline) and "Scaled" (CompleteP) panels side by side, viridis
palette, log2 axis.

Data: the GRPO run directories
    outputs/grpo_sft_best_mlp4_5B_depth[_pre4e-4|_relr]_<task>_<width>_depth<depth>_<arm>_lr<lr>_ng8_*
(trainer_state.json at the top level or in the newest checkpoint).

Chains: every curve is drawn from the first chain (no suffix) except Standard at depths 32 and 48.  The first chain's
Standard pretrains there (lr 1e-4 / 5e-5) were undertrained and its GRPO runs were cancelled at zero reward, so those two
depths were redone from pretrains at lr 4e-4 (`_pre4e-4`) and at lr 1e-3 (`_relr`), each followed by a 4-LR SFT sweep
(the other curves have one SFT run, at the pretrain lr).  The figure uses the 4e-4 chain (the user's choice: the
pretrain lr closest to the first chain's Standard depths 8 / 16, 5e-4 / 3e-4); --standard-deep relr|first draws another.

Run status:
    done     train_results.json present
    stopped  unfinished, train.log idle for IDLE_MINUTES
    running  unfinished, train.log still being written          drawn with --include-running only
    pending  no train.log yet                                   not drawn
Every drawn run uses the same solid marker and the figure has no status key (the user's choice for the depth
figures); a stopped or running run is drawn at its latest available evals.  The status is in run_metrics.csv and in
the printed report, which lists each stopped run with its step and truncated fraction so a healthy run that was merely
cut short is easy to spot.  Stopped runs are drawn by default: a collapsed run generates to the token limit at every
step, so the chain's collapse-edge runs die on the wall-time limit instead of finishing (others were cancelled), and
dropping them would leave a hole exactly at the collapse edge.

--collapsed-best: a run whose reward collapsed to zero by the end (last eval reward below COLLAPSE_REWARD) is drawn
at the HIGHEST reward it reached at any point of the run instead of the selected metric (same marker as the rest).
--reward train: plot the training reward (logged every 200 steps on the training prompts) instead of the evaluation
reward.  The two are on different scales (healthy runs: about 0.2-0.3 eval against 0.4-0.55 train), so one figure
never mixes them.  The distinction matters for --collapsed-best: the first eval is at step 400, after a high-lr run
has already collapsed, so the best EVAL reward of a collapsed run is still near zero, while its best TRAINING reward
(the mean over steps 1-200) shows what it reached before collapsing.

Writes results/grpo_mlp4_5B_depth_lr_transfer/run_metrics.csv (one row per run directory, all chains and statuses) and
<task>_depth_baseline_vs_scaled[_train][_<metric>][_collapsed_best][_standard_<chain>][_with_running].{png,pdf,svg}.
Next to each figure, the numbers it draws: <figure name>_points.csv (one row per plotted run: `value` is the plotted
reward, with the run's chain, status and step) and <figure name>_wide.csv (one row per curve, one column per learning
rate, the layout of plot_grpo_mlp4_lr_transfer.py's results_wide.csv).

Usage:
    python src/plot_grpo_mlp4_depth_lr_transfer.py [--task gsm8k ...] [--metric late|final|best] [--reward eval|train]
                                                   [--collapsed-best] [--include-running]
                                                   [--standard-deep pre4e-4|relr|first]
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

from plot_grpo_mlp4_lr_transfer import METRIC_LABEL, PANELS, TASKS, find_trainer_state, log2_ticks, style_axis
from plot_grpo_wide_lr_transfer import PAPER_STYLE

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"
OUT_DIR = REPO_ROOT / "results/grpo_mlp4_5B_depth_lr_transfer"
TAG = "mlp4_5B_depth"
CHAINS = {"": "first", "_pre4e-4": "pre4e-4", "_relr": "relr"}   # tag suffix in the run name -> chain, see the docstring
REDONE_ARM, REDONE_DEPTHS = "baseline", (32, 48)                 # the curves --standard-deep picks a chain for
DEFAULT_REDONE_CHAIN = "pre4e-4"
RUN_RE = re.compile(rf"grpo_sft_best_{TAG}(?P<chain>(?:_pre4e-4|_relr)?)_(?P<task>gsm8k|numina|kodcode|wikisql)"
                    r"_(?P<width>\d+)_depth(?P<depth>\d+)_(?P<arm>baseline|completep)_lr(?P<lr>[0-9.e-]+)_ng8_")
IDLE_MINUTES = 30        # an unfinished run whose train.log is older than this is no longer training
COLLAPSE_REWARD = 0.03   # a run "collapsed to zero" when its last eval reward is below this (healthy runs here: >= 0.14)
MARKERS = {   # per-status markers for the scripts that import them; this script draws every run with MARKERS["done"]
    "done": {"marker": "o"},
    "stopped": {"marker": "x", "markersize": 4.6, "markeredgewidth": 1.0},
    "running": {"marker": "o", "markerfacecolor": "white"},
    "collapsed": {"marker": "v", "markersize": 4.2},   # --collapsed-best points, whatever the run's status
}
MARKER_KEY = {"stopped": "stopped early", "running": "still running"}
REWARD_LABEL = {"eval": "Evaluation reward", "train": "Training reward"}


def run_status(run_dir, now):
    if (run_dir / "train_results.json").exists():
        return "done"
    log = run_dir / "train.log"
    if not log.exists():
        return "pending"
    return "running" if now - log.stat().st_mtime < IDLE_MINUTES * 60 else "stopped"


def reward_stats(entries, key, kind):
    """late (mean of the last two logs) / final / best of one reward series, as <stat>_<kind>_reward columns."""
    values = [e[key] for e in entries]
    late = values[-2:]
    return {f"late_{kind}_reward": sum(late) / len(late), f"final_{kind}_reward": values[-1], f"best_{kind}_reward": max(values)}


def load_run(run_dir, now):
    """One row per run directory; the eval-reward columns are those of plot_grpo_mlp4_lr_transfer.load_run."""
    m = RUN_RE.search(run_dir.name)
    if not m:
        return None
    row = {"task": m["task"], "hidden_size": int(m["width"]), "depth": int(m["depth"]), "parameterization": m["arm"],
           "chain": CHAINS[m["chain"]], "grpo_lr": float(m["lr"]), "log2_lr": round(math.log2(float(m["lr"]))),
           "status": run_status(run_dir, now), "run_dir": run_dir.name}
    state_path = find_trainer_state(run_dir)
    if state_path is None:
        return row
    state = json.loads(state_path.read_text())
    history = sorted(state["log_history"], key=lambda e: e["step"])
    evals = [e for e in history if "eval_reward" in e]
    trains = [e for e in history if "reward" in e and "eval_reward" not in e]
    row.update(last_step=state["global_step"], max_steps=state["max_steps"], n_evals=len(evals))
    if trains:
        row.update(reward_stats(trains, "reward", "train"))
    if evals:
        late = evals[-2:]
        row.update(
            n_eval_prompts=round(evals[0]["eval_runtime"] * evals[0]["eval_samples_per_second"]),
            first_eval_step=evals[0]["step"], first_eval_reward=evals[0]["eval_reward"],
            **reward_stats(evals, "eval_reward", "eval"),
            late_eval_len=sum(e.get("eval_completions/mean_length", float("nan")) for e in late) / len(late),
            late_eval_truncated=sum(e.get("eval_completions/clipped_ratio", float("nan")) for e in late) / len(late),
            collapsed=evals[-1]["eval_reward"] < COLLAPSE_REWARD,
        )
    return row


def collect():
    now = time.time()
    rows = [load_run(p, now) for p in sorted(OUTPUTS.glob(f"grpo_sft_best_{TAG}_*"))]
    df = pd.DataFrame([r for r in rows if r is not None])
    return df.sort_values(["task", "parameterization", "depth", "chain", "grpo_lr"]).reset_index(drop=True)


def figure_runs(points, redone_chain):
    """The runs of the chain each curve is drawn from: the first chain, `redone_chain` for Standard at depths 32 / 48."""
    redone = (points["parameterization"] == REDONE_ARM) & points["depth"].isin(REDONE_DEPTHS)
    return points[points["chain"] == pd.Series("first", index=points.index).mask(redone, redone_chain)]


def select(points, shown, metric, reward, collapsed_best):
    """The runs to draw, with the plotted `value` and, for the report, `mark` (status, or "collapsed" for a best-of-run point)."""
    column = f"{metric}_{reward}_reward"
    if column not in points:
        return points.iloc[:0]
    drawn = points[points["status"].isin(shown) & points[column].notna() & points["collapsed"].notna()].copy()
    use_best = drawn["collapsed"].astype(bool) & collapsed_best
    drawn["value"] = drawn[column].where(~use_best, drawn[f"best_{reward}_reward"])
    drawn["mark"] = drawn["status"].where(~use_best, "collapsed")
    return drawn


def plot_task(name, points, drawn, reward, stem):
    """`points`: every run directory of the task (fixes the colours and the x range); `drawn`: the runs to plot."""
    depths = sorted(points["depth"].unique())
    cmap = plt.get_cmap("viridis")
    colors = {d: cmap(0.06 + 0.79 * i / max(1, len(depths) - 1)) for i, d in enumerate(depths)}
    limits = log2_ticks(list(points["grpo_lr"]))
    ymax = max(0.05, drawn["value"].max() * 1.12)
    ylim = (-ymax * 0.025, ymax)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.21, top=0.82, wspace=0.08)
    for ax, (arm, title) in zip(axes, PANELS):
        for depth in depths:
            g = drawn[(drawn["parameterization"] == arm) & (drawn["depth"] == depth)].sort_values("grpo_lr")
            ax.plot(g["grpo_lr"], g["value"], color=colors[depth], **MARKERS["done"])
        ax.set_title(title, pad=7)
        style_axis(ax, limits, ylim)
    axes[0].set_ylabel(REWARD_LABEL[reward])
    # high learning rates collapse to (near) zero reward in both arms, so the upper right corner is always empty
    handles = [Line2D([], [], color=colors[d], marker="o", label=str(d)) for d in depths]
    axes[0].legend(handles=handles, title="Depth", loc="upper right")
    fig.supxlabel(r"GRPO learning rate $\eta$", fontsize=10, y=0.03)
    fig.suptitle(TASKS[name]["title"], y=0.97)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{extension}", dpi=300)
    plt.close(fig)
    print(f"saved {OUT_DIR / stem}.{{png,pdf,svg}}")


POINT_COLUMNS = ["task", "parameterization", "depth", "chain", "grpo_lr", "log2_lr", "value", "mark", "status", "last_step",
                 "max_steps", "n_evals", "n_eval_prompts", "late_eval_reward", "final_eval_reward", "best_eval_reward",
                 "late_eval_truncated", "late_train_reward", "best_train_reward", "run_dir"]


def write_points(drawn, stem):
    """The numbers of one figure, see the module docstring. Returns the wide table."""
    points = drawn.sort_values(["parameterization", "depth", "grpo_lr"])
    points[[c for c in POINT_COLUMNS if c in points]].to_csv(OUT_DIR / f"{stem}_points.csv", index=False)
    wide = points.pivot(index=["task", "parameterization", "depth", "chain"], columns="log2_lr", values="value")
    wide.columns = [f"2^{int(e)}" for e in wide.columns]
    wide.reset_index().to_csv(OUT_DIR / f"{stem}_wide.csv", index=False, float_format="%.6f")
    print(f"saved {OUT_DIR / stem}_{{points,wide}}.csv")
    return wide


def report(name, points, drawn, metric, reward, redone_chain):
    column = f"{metric}_{reward}_reward"
    counts = points["status"].value_counts()
    print(f"\n{TASKS[name]['title']}: " + ", ".join(f"{counts.get(s, 0)} {s}" for s in ("done", "stopped", "running", "pending"))
          + f"; {REWARD_LABEL[reward].lower()}, {METRIC_LABEL[metric]}; Standard depths "
          + ", ".join(map(str, REDONE_DEPTHS)) + f" from the {redone_chain} chain")
    for r in points[points["status"] == "running"].itertuples():
        shown = "drawn at its latest evals" if (drawn["run_dir"] == r.run_dir).any() else "not drawn"
        print(f"  running   {r.parameterization:<9} depth {r.depth:<3} lr 2^{r.log2_lr}: step {int(r.last_step)}/{int(r.max_steps)}, "
              f"{reward} reward {getattr(r, column):.3f} so far, {shown}")
    for r in drawn[drawn["status"] == "stopped"].itertuples():
        print(f"  stopped   {r.parameterization:<9} depth {r.depth:<3} lr 2^{r.log2_lr}: step {int(r.last_step)}/{int(r.max_steps)}, "
              f"{reward} reward {getattr(r, column):.3f}, truncated fraction {r.late_eval_truncated:.2f}")
    for r in drawn[drawn["mark"] == "collapsed"].itertuples():
        print(f"  collapsed {r.parameterization:<9} depth {r.depth:<3} lr 2^{r.log2_lr}: {reward} reward {getattr(r, column):.3f} at the end "
              f"-> best of run {r.value:.3f} ({r.status})")
    print("  best GRPO lr per curve:")
    for (arm, depth), g in drawn.groupby(["parameterization", "depth"]):
        best = g.loc[g["value"].idxmax()]
        spread = ""
        if reward == "eval":   # binomial standard error over the eval prompts; not defined for the training reward
            se = math.sqrt(max(best["value"] * (1 - best["value"]), 1e-4) / max(best["n_eval_prompts"], 1))
            near = ",".join(f"2^{int(e)}" for e in g[g["value"] >= best["value"] - se].sort_values("grpo_lr")["log2_lr"])
            spread = f"se {se:.3f}; within 1 se: {near}; "
        unfinished = "" if best["mark"] == "done" else f"; best point is a {best['mark']} run"
        print(f"  {arm:<9} depth {depth:<3} lr 2^{int(best['log2_lr'])}: reward {best['value']:.3f} "
              f"({spread}{len(g)} lrs{unfinished})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=sorted(METRIC_LABEL), default="late")
    parser.add_argument("--reward", choices=sorted(REWARD_LABEL), default="eval",
                        help="reward series to plot: evaluation reward (default) or the training reward")
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="task to plot (repeatable); defaults to every task with runs to draw")
    parser.add_argument("--collapsed-best", action="store_true",
                        help="draw a run that collapsed to zero reward at its highest reward of the run")
    parser.add_argument("--include-running", action="store_true",
                        help="also draw runs that are still training, from their latest checkpoint")
    parser.add_argument("--standard-deep", choices=[c for c in CHAINS.values()], default=DEFAULT_REDONE_CHAIN,
                        help="chain of the Standard curves at depths 32 / 48: pretrain lr 4e-4 (default), 1e-3 (relr) or "
                             "the first chain's undertrained runs")
    args = parser.parse_args()

    df = collect()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "run_metrics.csv", index=False)
    print(f"{len(df)} runs -> {OUT_DIR / 'run_metrics.csv'}")
    shown = ["done", "stopped"] + (["running"] if args.include_running else [])
    for name in args.task or [t for t in TASKS if (df["task"] == t).any()]:
        points = figure_runs(df[df["task"] == name], args.standard_deep)
        drawn = select(points, shown, args.metric, args.reward, args.collapsed_best)
        if drawn.empty:
            print(f"{name}: no runs to draw")
            continue
        stem = (f"{name}_depth_baseline_vs_scaled" + ("_train" if args.reward == "train" else "")
                + ("" if args.metric == "late" else f"_{args.metric}") + ("_collapsed_best" if args.collapsed_best else "")
                + ("" if args.standard_deep == DEFAULT_REDONE_CHAIN else f"_standard_{args.standard_deep}")
                + ("_with_running" if args.include_running else ""))
        with plt.rc_context(PAPER_STYLE):
            plot_task(name, points, drawn, args.reward, stem)
        write_points(drawn, stem)
        report(name, points, drawn, args.metric, args.reward, args.standard_deep)


if __name__ == "__main__":
    main()
