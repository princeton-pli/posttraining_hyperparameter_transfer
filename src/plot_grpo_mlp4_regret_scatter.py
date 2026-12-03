#!/usr/bin/env python
"""Regret diagonal scatter for the mlp4_10B GRPO width sweep, one figure per task.

Layout of results/grpo_numina_clip_transfer/regret_diagonal_scatter.png: each point is one
GRPO learning rate that was run at both widths, x = evaluation reward at the base width
(512), y = evaluation reward at the wider width (rows: 512 vs 1024, 512 vs 2048), colour =
learning rate, columns = SP (baseline) and Scaled (CompleteP).  Points on the dashed
diagonal keep their reward when the learning rate is reused at the wider width; points
below it lose reward.

Regret of width transfer: the learning rate that is best at the base width is ringed; the
regret is the best reward at the wider width minus the wider width's reward at the ringed
learning rate, i.e. the vertical gap between the highest point and the ringed (rightmost)
point of a panel.  Both optima are taken over the learning rates shared by the two widths.

With several seeds a point is the seed mean and the bars span the seed range at each width
(seeds are independent across widths, so per-seed points are not paired).

Data: the run directories read by plot_grpo_mlp4_lr_transfer.py (finished runs only unless
--include-running).  Writes results/grpo_mlp4_10B_lr_transfer/
    <task>_regret_diagonal_scatter.{png,pdf,svg}   one figure per task
    width_transfer_regret.csv                      one row per task / arm / width pair
--with-3b adds a third row, 512 vs 3072 (3B), from the 3B runs of plot_grpo_llama3b_lr_transfer.py and
writes to results/grpo_mlp4_10B_with_3b_lr_transfer/ instead (suffix _with_running under
--include-running).  The 3B model is not a pure width point (depth 28, Llama-3.2-3B template), and
while its sweeps are incomplete the regret of that row only covers the learning rates run so far.
A 3B learning rate is taken from its finished seeds; where none has finished, from the runs still
training (--include-running), as in plot_grpo_mlp4_with_3b_lr_transfer.py.
Instruction following is a task like the others (its width sweeps ran on the mlp4_10B chain in November 2026).
--if-earlier-chain (--with-3b only) redraws the stop-gap figure made before those runs existed, as
if_regret_diagonal_scatter_earlier_chain*: its 512 / 1024 / 2048 points are then the earlier chain's runs (before the
MLP-width fix), next to the 3B runs of the new chain, as in plot_grpo_mlp4_with_3b_lr_transfer.py. That chain also ran
a decade grid (1e-5, 5e-5, 1e-4, 5e-4) at 512 and 1024: every rate run at both widths is a point (--if-grid pow2 keeps
the powers of two only; --if-drop-blanked drops the two runs left blank in the September figure table). Its regret rows
go to width_transfer_regret_if_earlier_chain*.csv, so width_transfer_regret.csv holds the mlp4_10B chain only.
--zoom writes <task>_regret_diagonal_scatter_zoom.* instead: the axes cover only the pairs that
are healthy at both widths (both rewards at least half of the task's best), for tasks such as
WikiSQL whose healthy rewards sit in a narrow band far from zero.

Usage:
    python src/plot_grpo_mlp4_regret_scatter.py [--task gsm8k ...] [--metric late|final|best]
                                                [--seeds all|42|1,2] [--include-running] [--zoom] [--with-3b]
                                                [--if-earlier-chain [--if-grid all|pow2] [--if-drop-blanked]]
"""

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator

from plot_grpo_mlp4_lr_transfer import METRIC_COLUMN, METRIC_LABEL, OUT_DIR, TASKS, collect

WIDTHS = (512, 1024, 2048)                       # the depth-8 width sweep; the 3B (3072 x 28) runs are a different family
WIDTH_3B = 3072                                  # added as one more target row by --with-3b
IF_TASK = "if"                                   # instruction following: --if-earlier-chain swaps its width runs, see the docstring
PANELS = [("baseline", "SP"), ("completep", "Scaled")]
LR_NORM = Normalize(-17, -9)                     # log2 of the GRPO learning rate, the range of every sweep
CMAP = plt.get_cmap("viridis")
ZERO_FRACTION = 0.01                             # both rewards below this fraction of the axis range: "pair at zero"
HEADROOM = 0.24                                  # axis range above the best reward: room for the panel annotation
HEALTHY_FRACTION = 0.5                           # --zoom: a pair is healthy if both rewards reach this fraction of the best

INK, MUTED, HEADER = "#22313f", "#5b6875", "#3b4a5a"
ABOVE, BELOW = "#f1f7fb", "#fcf6f3"              # better / worse at the wider width
GRID, SPINE, DIAGONAL = "#e0e6ea", "#b8c0c9", "#6b7482"

FIGSIZE, DPI = (7.15, 7.7), 240                  # the two-row figure; layout() extends it by one row pitch per extra row
AX_W, AX_H = 0.290, 0.269                        # square panels (figure fractions)
AX_X = (0.178, 0.632)
AX_Y = (0.551, 0.201)
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "mathtext.fontset": "dejavusans",
    "axes.titlesize": 12, "axes.labelsize": 10, "axes.linewidth": 0.9, "axes.edgecolor": SPINE,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "xtick.major.size": 3, "ytick.major.size": 3,
}


def width_label(width):
    return f"{width} (3B)" if width == WIDTH_3B else str(width)


def exponent(log2_lr):
    """log2 of a learning rate: an int for a power of two, the exact float otherwise (the earlier chain's decade grid)."""
    return int(round(log2_lr)) if abs(log2_lr - round(log2_lr)) < 1e-9 else float(log2_lr)


def lr_text(log2_lr, mathtext=False):
    """A learning rate from its log2: 2^k for a power of two, the decimal otherwise."""
    if isinstance(log2_lr, int):
        return f"$2^{{{log2_lr}}}$" if mathtext else f"2^{log2_lr}"
    return f"{2.0 ** log2_lr:g}"


def layout(n_rows):
    """Figure size and vertical placement for n_rows rows of panels. The constants above describe two rows; every
    further row adds one row pitch to the figure height, so panels, margins and text keep their size in inches.
    Returns (figsize, panel height, panel bottoms from the top row down, scale, y) where `scale` converts a height and
    `y` a position given as a fraction of the two-row figure (anchored to the nearer of its top / bottom edge)."""
    ref = FIGSIZE[1]
    pitch = (AX_Y[0] - AX_Y[1]) * ref
    height = ref + (n_rows - 2) * pitch
    scale = ref / height

    def y(fraction):
        return fraction * scale if fraction < 0.5 else 1 - (1 - fraction) * scale

    bottoms = [AX_Y[1] * scale + (n_rows - 1 - row) * pitch / height for row in range(n_rows)]
    return (FIGSIZE[0], height), AX_H * scale, bottoms, scale, y


def seed_stats(points, column):
    """Seed mean / min / max / count of the reward per (arm, width, log2 lr)."""
    return points.groupby(["parameterization", "hidden_size", "log2_lr"])[column].agg(["mean", "min", "max", "count"])


def pair_table(stats, arm, base, target):
    """Learning rates run at both widths: base-width statistics (_x) next to the target-width ones (_y)."""
    if (arm, base) not in stats.index.droplevel(2) or (arm, target) not in stats.index.droplevel(2):
        return pd.DataFrame()
    return stats.loc[(arm, base)].join(stats.loc[(arm, target)], how="inner", lsuffix="_x", rsuffix="_y").sort_index()


def transfer_regret(pairs):
    """(lr best at the base width, lr best at the target width, regret at the target width); log2 lrs."""
    source, own = pairs["mean_x"].idxmax(), pairs["mean_y"].idxmax()
    return exponent(source), exponent(own), float(pairs.loc[own, "mean_y"] - pairs.loc[source, "mean_y"])


def regret_rows(name, points, column, widths=WIDTHS):
    stats = seed_stats(points, column)
    n_prompts = int(points["n_eval_prompts"].iloc[0])
    rows = []
    for arm, _ in PANELS:
        for target in widths[1:]:
            pairs = pair_table(stats, arm, widths[0], target)
            if pairs.empty:
                continue
            source, own, regret = transfer_regret(pairs)
            best = float(pairs.loc[own, "mean_y"])
            rows.append({
                "task": name, "parameterization": arm, "base_width": widths[0], "target_width": target,
                "n_shared_lrs": len(pairs), "shared_log2_lr_min": exponent(pairs.index.min()),
                "shared_log2_lr_max": exponent(pairs.index.max()),
                "base_best_log2_lr": source, "target_best_log2_lr": own,
                "base_best_reward": float(pairs.loc[source, "mean_x"]),
                "target_reward_at_base_best_lr": float(pairs.loc[source, "mean_y"]), "target_best_reward": best,
                "regret": regret, "target_eval_se": math.sqrt(max(best * (1 - best), 1e-4) / n_prompts),
                "seeds_at_transferred_lr": int(pairs.loc[source, "count_y"]),
                "target_seed_min_at_base_best_lr": float(pairs.loc[source, "min_y"]),
                "target_seed_max_at_base_best_lr": float(pairs.loc[source, "max_y"]),
            })
    return rows


def draw_panel(ax, pairs, limits, show_bars, zoom):
    low, high = limits
    ax.add_patch(Polygon([(low, low), (high, high), (low, high)], facecolor=ABOVE, edgecolor="none", zorder=0))
    ax.add_patch(Polygon([(low, low), (high, high), (high, low)], facecolor=BELOW, edgecolor="none", zorder=0))
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.plot([low, high], [low, high], linestyle="--", color=DIAGONAL, linewidth=1.1, zorder=1)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", adjustable="box")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(length=3)
    if pairs.empty:
        ax.text(0.5, 0.5, "no finished pairs", transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=8)
        return

    colors = [CMAP(LR_NORM(exponent)) for exponent in pairs.index]
    at_zero = ((pairs["mean_x"] < ZERO_FRACTION * high) & (pairs["mean_y"] < ZERO_FRACTION * high)).to_numpy()
    outside = ~(pairs["mean_x"].between(low, high) & pairs["mean_y"].between(low, high)).to_numpy()   # only when zoomed
    if show_bars:   # seed range at each width
        for (_, row) in pairs.iterrows():
            if row["count_x"] > 1:
                ax.plot([row["min_x"], row["max_x"]], [row["mean_y"]] * 2, color=INK, linewidth=0.7, alpha=0.6, zorder=2)
            if row["count_y"] > 1:
                ax.plot([row["mean_x"]] * 2, [row["min_y"], row["max_y"]], color=INK, linewidth=0.7, alpha=0.6, zorder=2)
    for (_, row), color, zero in zip(pairs.iterrows(), colors, at_zero):
        if zero:    # collapsed at both widths: open marker, counted in the note at the origin
            ax.scatter(row["mean_x"], row["mean_y"], s=52, facecolors="white", edgecolors=[color], linewidths=1.4, zorder=3)
        else:
            ax.scatter(row["mean_x"], row["mean_y"], s=46, color=[color], edgecolors=INK, linewidths=0.7, zorder=4)

    source, _, regret = transfer_regret(pairs)
    ax.scatter(pairs.loc[source, "mean_x"], pairs.loc[source, "mean_y"], s=175, facecolors="none", edgecolors=INK,
               linewidths=1.1, zorder=5)
    count = int(outside.sum()) if zoom else int(at_zero.sum())
    note = f", {count} " + ("not shown" if zoom else "at zero") if count else ""
    ax.text(0.04, 0.955, f"{len(pairs)} learning rate{'s' if len(pairs) != 1 else ''}{note}\nregret {regret:.3f} at {lr_text(source, mathtext=True)}",
            transform=ax.transAxes, ha="left", va="top", color=MUTED, fontsize=8, linespacing=1.35)


def plot_task(name, points, metric, zoom, widths=WIDTHS, out_dir=OUT_DIR, suffix=""):
    column = METRIC_COLUMN[metric]
    stats = seed_stats(points, column)
    seeds = sorted(points["seed"].unique())
    show_bars = bool((stats["count"] > 1).any())
    base, targets = widths[0], widths[1:]
    figsize, ax_h, ax_y, scale, y = layout(len(targets))
    if zoom:    # window around the pairs that are healthy at both widths
        tables = [pair_table(stats, arm, base, target) for arm, _ in PANELS for target in targets]
        means = pd.concat([t[["mean_x", "mean_y"]] for t in tables if not t.empty])
        healthy = means[(means >= HEALTHY_FRACTION * means.to_numpy().max()).all(axis=1)]
        span = float(healthy.to_numpy().max() - healthy.to_numpy().min())
        limits = (float(healthy.to_numpy().min()) - 0.10 * span, float(healthy.to_numpy().max()) + (HEADROOM + 0.12) * span)
    else:
        high = max(0.05, float(stats["max"].max()) * (1 + HEADROOM))
        limits = (-0.033 * high, high)

    fig = plt.figure(figsize=figsize)
    fig.suptitle(f"{TASKS[name]['title']}: width transfer" + (" (zoom)" if zoom else ""), y=y(0.966), fontsize=14, va="center")
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=7, color="#566573",
                      label="Seed mean" if show_bars else f"Seed {seeds[0]}")]
    if show_bars:
        handles.append(Line2D([], [], color=INK, linewidth=0.9, alpha=0.7, label="Seed range"))
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=11, markerfacecolor="none", markeredgecolor=INK,
                          markeredgewidth=1.1, label=f"Best learning rate at width {base}"))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.55, y(0.918)), ncol=len(handles), frameon=False,
               fontsize=9.5, handletextpad=0.5, columnspacing=2.0)

    for row, target in enumerate(targets):
        fig.text(0.55, ax_y[row] + ax_h + (0.054 if row == 0 else 0.026) * scale, f"{base} vs {width_label(target)}",
                 ha="center", va="center", color=HEADER, fontsize=11)
        for col, (arm, title) in enumerate(PANELS):
            ax = fig.add_axes([AX_X[col], ax_y[row], AX_W, ax_h])
            draw_panel(ax, pair_table(stats, arm, base, target), limits, show_bars, zoom)
            if row == 0:
                ax.set_title(title, pad=10)
            if row == len(targets) - 1:
                ax.set_xlabel(f"Evaluation reward at width {base}")
            if col == 0:
                ax.set_ylabel(f"Evaluation reward at width {width_label(target)}")
            else:
                ax.tick_params(labelleft=False)

    cax = fig.add_axes([0.310, y(0.105), 0.470, 0.0173 * scale])
    colorbar = fig.colorbar(ScalarMappable(norm=LR_NORM, cmap=CMAP), cax=cax, orientation="horizontal")
    ticks = list(range(int(LR_NORM.vmin), int(LR_NORM.vmax) + 1, 2))
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"$2^{{{e}}}$" for e in ticks])
    colorbar.set_label("Base learning rate (color)", fontsize=10, labelpad=3)
    colorbar.outline.set_edgecolor(SPINE)
    first = ("Same observed learning rate at both widths. Dashed line: equal reward. Axes zoomed to the healthy pairs."
             if zoom else "Same observed learning rate at both widths; no interpolation. Dashed line: equal reward.")
    fig.text(0.545, y(0.040), first, ha="center", va="center", color=MUTED, fontsize=8)
    fig.text(0.545, y(0.022), "Regret: best reward at the wider width minus its reward at the ringed learning rate.",
             ha="center", va="center", color=MUTED, fontsize=8)

    stem = f"{name}_regret_diagonal_scatter" + ("" if metric == "late" else f"_{metric}") + ("_zoom" if zoom else "") + suffix
    for extension in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{extension}", dpi=DPI)
    plt.close(fig)
    print(f"saved {out_dir / stem}.{{png,pdf,svg}}")


def report(name, rows, points, metric):
    print(f"\n{TASKS[name]['title']}: regret of reusing the width-{WIDTHS[0]} optimum ({METRIC_LABEL[metric]}; "
          f"{len(points)} runs, seeds {sorted(int(s) for s in points['seed'].unique())})")
    for row in rows:
        spread = ""
        if row["seeds_at_transferred_lr"] > 1:
            spread = (f"; seed range there {row['target_seed_min_at_base_best_lr']:.3f}-"
                      f"{row['target_seed_max_at_base_best_lr']:.3f}")
        print(f"  {row['parameterization']:<9} {row['base_width']} -> {row['target_width']:<5} lr {lr_text(row['base_best_log2_lr'])} "
              f"gives {row['target_reward_at_base_best_lr']:.3f}, best {row['target_best_reward']:.3f} at "
              f"{lr_text(row['target_best_log2_lr'])}: regret {row['regret']:.3f} (eval se {row['target_eval_se']:.3f}; "
              f"{row['n_shared_lrs']} shared lrs{spread})")


def load_points(seeds, include_running, with_3b, if_earlier_chain=False, if_grid="all", if_drop_blanked=False,
                keep_excluded=False):
    """The runs behind the figures: (runs, widths, output directory, file-name suffix, tasks). `with_3b` adds the 3B
    runs as a further width and switches to the combined output directory. `if_earlier_chain` (needs `with_3b`) takes
    the instruction-following width runs from the earlier chain; `if_grid` / `if_drop_blanked` select among them as in
    plot_grpo_mlp4_with_3b_lr_transfer.py. With `with_3b`, the runs that module lists in EXCLUDED_RUNS (outliers the
    user discarded) are left out unless `keep_excluded`."""
    widths, out_dir, suffix = WIDTHS, OUT_DIR, ""
    if with_3b:
        import plot_grpo_mlp4_with_3b_lr_transfer as with_3b_runs   # imported here: the width-only figure does not need the 3B readers
        widths, out_dir = WIDTHS + (WIDTH_3B,), with_3b_runs.OUT_DIR
        suffix = "_with_running" if include_running else ""
        df = with_3b_runs.collect(seeds, include_running, if_earlier_chain=if_earlier_chain, if_grid=if_grid,
                                  if_drop_blanked=if_drop_blanked, keep_excluded=keep_excluded)
        # exact log2: the collector rounds it, which would merge a decade-grid rate with its nearest power of two
        df = df.assign(log2_lr=[exponent(math.log2(lr)) for lr in df["grpo_lr"]])
        # per (task, arm, width, lr): the runs of the best-ranked status present (finished before stopped before running)
        rank = df["status"].map({status: i for i, status in enumerate(with_3b_runs.STATUS_RANK)})
        df = df[rank == rank.groupby([df[c] for c in ("task", "parameterization", "hidden_size", "log2_lr")]).transform("min")]
        tasks = [t for t in TASKS if ((df["task"] == t) & (df["hidden_size"] == WIDTH_3B)).any()]
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        df = collect(include_running, seeds)
        tasks = [t for t in TASKS if (df["task"] == t).any()]
    return df[df["hidden_size"].isin(widths)], widths, out_dir, suffix, tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=sorted(METRIC_LABEL), default="late")
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="task to plot (repeatable); defaults to every task with finished runs")
    parser.add_argument("--seeds", default="all",
                        help="comma-separated seeds, or 'all' (default): points are seed means, bars the seed range")
    parser.add_argument("--include-running", action="store_true", help="also use unfinished runs (latest checkpoint)")
    parser.add_argument("--zoom", action="store_true",
                        help="zoom the axes to the pairs healthy at both widths; writes *_zoom.* and leaves the csv alone")
    parser.add_argument("--with-3b", action="store_true",
                        help="add the row 512 vs 3072 (3B); writes to results/grpo_mlp4_10B_with_3b_lr_transfer/")
    parser.add_argument("--if-earlier-chain", action="store_true",
                        help="instruction following (needs --with-3b): 512 / 1024 / 2048 from the earlier chain (before the "
                             "MLP fix) instead of the mlp4_10B chain; writes if_regret_diagonal_scatter_earlier_chain*")
    parser.add_argument("--if-grid", choices=["all", "pow2"], default="all",
                        help="with --if-earlier-chain: every finished run (default) or powers of two only")
    parser.add_argument("--if-drop-blanked", action="store_true",
                        help="with --if-earlier-chain: drop the two runs left blank in the September figure table")
    parser.add_argument("--keep-excluded", action="store_true",
                        help="--with-3b: also use the runs plot_grpo_mlp4_with_3b_lr_transfer.py lists in EXCLUDED_RUNS")
    args = parser.parse_args()
    if args.if_earlier_chain and not args.with_3b:
        parser.error("--if-earlier-chain needs --with-3b")
    if (args.if_grid != "all" or args.if_drop_blanked) and not args.if_earlier_chain:
        parser.error("--if-grid / --if-drop-blanked select among the earlier chain's runs: add --if-earlier-chain")

    seeds = "all" if args.seeds == "all" else [int(x) for x in args.seeds.split(",")]
    df, widths, out_dir, suffix, tasks = load_points(seeds, args.include_running, args.with_3b,
                                                     if_earlier_chain=args.if_earlier_chain, if_grid=args.if_grid,
                                                     if_drop_blanked=args.if_drop_blanked, keep_excluded=args.keep_excluded)
    if_variant = ""   # file-name tag of the earlier-chain instruction-following variant
    if args.if_earlier_chain:
        if_variant = ("_earlier_chain" + ("_pow2" if args.if_grid == "pow2" else "")
                      + ("_blanked_dropped" if args.if_drop_blanked else ""))
    column = METRIC_COLUMN[args.metric]
    tables = {}   # csv tag -> rows; the earlier-chain instruction-following variant is kept out of the mlp4_10B table
    for name in args.task or tasks:
        points = df[df["task"] == name]
        if points.empty:
            print(f"{name}: no runs")
            continue
        variant = if_variant if name == IF_TASK else ""
        with plt.rc_context(STYLE):
            plot_task(name, points, args.metric, args.zoom, widths, out_dir, variant + suffix)
        rows = regret_rows(name, points, column, widths)
        report(name, rows, points, args.metric)
        tables.setdefault("_if" + variant if variant else "", []).extend(rows)
    for tag, rows in tables.items():
        if rows and not args.zoom:
            table = out_dir / ("width_transfer_regret" + tag + ("" if args.metric == "late" else f"_{args.metric}") + suffix + ".csv")
            pd.DataFrame(rows).to_csv(table, index=False)
            print(f"\n{len(rows)} rows -> {table}")


if __name__ == "__main__":
    main()
