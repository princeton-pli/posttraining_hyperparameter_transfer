#!/usr/bin/env python
"""Which width rule carries the GRPO learning rate from the small model to the large one?

Reads a from-scratch chain of ``chain.py`` (pretrain -> SFT -> GRPO at two widths, once per
arm) and compares the arms on the transfer of the GRPO base learning rate from the small width
to the large one.  Unlike ``analyze_transfer.py`` (one shared base-width sweep), every arm here
has its own sweep at both widths, because the arms differ from the first pretraining step.

Per arm: optimum at each width (grid argmax and parabola vertex in log2(lr), the estimators of
src/analyze_grpo_task_transfer.py), optimum shift and collapse-edge shift in octaves, the regret
of reusing one width's optimum at the other, and the curve mismatch.  Also reported, because
they decide what the GRPO sweeps start from: final pretraining loss and the SFT grid.

Unfinished runs are listed and left out, so the script can be rerun while the chain is queued.
Each run is checked against the optimizer record it wrote (alignment_lr_groups.json).

    python src/practical/analyze_chain.py                 # tables + figure
    python src/practical/analyze_chain.py --no-plot
Writes results/practical_alignment_lr/<chain>/{runs.csv, summary.md, lr_transfer.png/pdf}.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import analyze_grpo_task_transfer as att  # noqa: E402  (load_run: late eval reward of a GRPO run)
from plot_grpo_task_lr_transfer import COLLAPSE_THRESHOLD  # noqa: E402
from practical.alignment_lr import AlignmentSpec  # noqa: E402
from practical.analyze_transfer import fmt, lr_label, pct, reward_at, sweep_summary, transfer_metrics  # noqa: E402
from practical.chain import (CHAINS, REPO, finished, grpo_grid, grpo_run, n_params, pretrain_run,  # noqa: E402
                             pretrain_steps, sft_run)

NAN = float("nan")
RESULTS = REPO / "results" / "practical_alignment_lr"


def spec_check(c, arm, run_dir: Path) -> str:
    """'' if the run's optimizer record matches the arm, else what is wrong."""
    record = run_dir / "alignment_lr_groups.json"
    spec_path = c["arms"][arm]["spec"]
    if spec_path is None:
        return "has an alignment record but the arm is CompleteP" if record.exists() else ""
    if not record.exists():
        return "no alignment_lr_groups.json (run used plain CompleteP?)"
    used, want = json.loads(record.read_text())["spec"], AlignmentSpec.load(REPO / spec_path)
    if (used["name"], used["exponents"], used.get("standalone"), used.get("omega_output")) != \
            (want.name, want.exponents, want.standalone, want.omega_output):
        return f"ran with spec {used['name']!r}, arm expects {want.name!r}"
    return ""


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def load_grpo(c, arm, w, check=None):
    """(finished points, status rows) of one arm's GRPO sweep at one width.

    ``check(c, arm, run_dir) -> str`` verifies a run's optimizer record ('' = fine); default: this chain's arms.
    """
    pts, status = [], []
    steps = c["grpo"]["keys"]["max_steps"]
    for n in grpo_grid(c):
        run = grpo_run(c, arm, w, n)
        d = Path(run["output_dir"])
        row = {"arm": arm, "width": w, "log2_lr": -n, "run": run["name"], "state": "not started", "note": ""}
        m = att.load_run(run["name"]) if d.is_dir() else None
        if m is not None:
            row["state"] = "finished" if m["last_step"] >= steps else f"partial (step {m['last_step']})"
            row["note"] = (check or spec_check)(c, arm, d)
            if row["state"] == "finished" and not row["note"]:
                r = m["late_eval_reward"]
                pts.append({"x": float(-n), "lr": 2.0 ** -n, "r": r, "collapsed": r < COLLAPSE_THRESHOLD,
                            "se": math.sqrt(max(r * (1 - r), 1e-4) / m["n_eval_prompts"]), "run": run["name"],
                            "first_train_reward": m["first_train_reward"], "late_eval_len": m["late_eval_len"]})
        elif d.is_dir():
            row["state"] = "started, no eval history yet"
        status.append(row)
    return sorted(pts, key=lambda p: p["x"]), status


def upstream_rows(c, arms, widths):
    """Final pretraining loss and the SFT grid of every (arm, width)."""
    pre, sft = [], []
    for arm in arms:
        for w in widths:
            p = pretrain_run(c, arm, w)
            res = read_json(Path(p["output_dir"]) / "all_results.json") if finished(p) else {}
            pre.append({"arm": arm, "width": w, "steps": p["steps"], "eval_loss": res.get("eval_loss", NAN),
                        "train_loss": res.get("train_loss", NAN), "done": finished(p),
                        "note": spec_check(c, arm, Path(p["output_dir"])) if finished(p) else ""})
            for lr in c["sft"]["lrs"]:
                s = sft_run(c, arm, w, lr)
                res = read_json(Path(s["output_dir"]) / "eval_results.json") if finished(s) else {}
                sft.append({"arm": arm, "width": w, "lr": lr, "eval_loss": res.get("eval_loss", NAN), "done": finished(s),
                            "note": spec_check(c, arm, Path(s["output_dir"])) if finished(s) else ""})
    return pre, sft


def write_summary(c, out_dir, arms, widths, sweeps, metrics, pre, sft, status):
    small, large = widths
    label = {a: c["arms"][a]["label"] for a in arms}
    lines = [f"# {c['title']}", "",
             f"Does the GRPO base learning rate transfer from width {small} to width {large}? Late eval reward = mean of "
             "the last two evals (500 held-out prompts × 8 samples), one seed. Optimum: grid argmax and parabola vertex "
             f"in log2(lr) ±1σ (binomial bootstrap). Shifts are width {large} minus width {small} in octaves; 0 = perfect "
             "transfer. Both arms are the same model and optimizer at width 512 and differ in how they scale away "
             "from it, from the first pretraining step on.", "",
             "## Transfer by rule", "",
             f"| rule | optimum {small} | optimum {large} | shift (grid) | shift (fit) ±1σ | collapse edge {small} / {large} "
             f"| collapse shift | regret: {small} optimum used at {large} | regret: {large} optimum used at {small} "
             "| curve mismatch |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        s0, s1, t = sweeps[a][small][1], sweeps[a][large][1], metrics[a]
        if t is None:
            n = " / ".join(f"{len(sweeps[a][w][0])} of {len(grpo_grid(c))} runs at {w}" for w in widths)
            lines.append(f"| {label[a]} | – | – | – | – | – | – | – | – | {n} |")
            continue
        opt = lambda s: (f"{lr_label(s['best_x'])}{'' if s['bracketed'] else ' (grid edge)'} "    # noqa: E731
                         f"[{fmt(s['peak_x'])} ± {fmt(s['peak_sd'])}], {fmt(s['best_r'], 3)}")
        lines.append(f"| {label[a]} | {opt(s0)} | {opt(s1)} | {fmt(t['shift_grid'], 0, True)} "
                     f"| {fmt(t['shift_fit'], 2, True)} ± {fmt(t['shift_fit_sd'])} "
                     f"| {lr_label(s0['collapse_x'])} / {lr_label(s1['collapse_x'])} | {fmt(t['collapse_shift'], 0, True)} "
                     f"| {pct(t['regret_base_lr_at_target'])} | {pct(t['regret_target_lr_at_base'])} "
                     f"| {fmt(t['curve_mismatch'], 3)} |")
    done = [a for a in arms if metrics[a] is not None]
    if len(done) == len(arms) and len(arms) > 1:
        worst = lambda t: max(t["regret_base_lr_at_target"], t["regret_target_lr_at_base"])    # noqa: E731
        by_shift = min(done, key=lambda a: abs(metrics[a]["shift_fit"]))
        by_regret = min(done, key=lambda a: worst(metrics[a]))
        lines += ["", f"Smallest optimum shift (fit): **{label[by_shift]}** "
                      f"({', '.join(f'{label[a]} {fmt(metrics[a]['shift_fit'], 2, True)}' for a in done)} octaves). "
                      f"Smallest worst-direction regret: **{label[by_regret]}** "
                      f"({', '.join(f'{label[a]} {pct(worst(metrics[a]))}' for a in done)}). "
                      "One seed per cell: a difference below about half an octave, or a regret that comes from a "
                      "single collapse-edge cell, is not resolved."]

    grid = [float(-n) for n in grpo_grid(c)]
    lines += ["", "## Late eval reward by learning rate", "",
              "| sweep | " + " | ".join(lr_label(x) for x in grid) + " |", "|---|" + "---|" * len(grid)]
    for a in arms:
        for w in widths:
            lines.append(f"| {label[a]}, width {w} | " + " | ".join(fmt(reward_at(sweeps[a][w][0], x), 3) for x in grid) + " |")

    lines += ["", "## What the GRPO sweeps start from", "",
              f"Pretraining: {c['tokens_per_param']} tokens per parameter "
              f"({', '.join(f'width {w}: {n_params(w, c['depth'], c['mlp_ratio']) / 1e6:.1f}M parameters, {pretrain_steps(c, w)} steps' for w in widths)}), "
              f"base lr {c['pretrain']['lr']}. SFT: GRPO starts from the lr {c['sft']['grpo_from']} run of its own arm and width.", "",
              "| rule | width | pretrain eval loss | " + " | ".join(f"SFT eval loss, lr {lr}" for lr in c["sft"]["lrs"]) + " |",
              "|---|---|---|" + "---|" * len(c["sft"]["lrs"])]
    for a in arms:
        for w in widths:
            p = next(r for r in pre if r["arm"] == a and r["width"] == w)
            cells = [fmt(next(r for r in sft if r["arm"] == a and r["width"] == w and r["lr"] == lr)["eval_loss"], 3)
                     for lr in c["sft"]["lrs"]]
            lines.append(f"| {label[a]} | {w} | {fmt(p['eval_loss'], 3)} | " + " | ".join(cells) + " |")

    bad = [r for r in status if r["state"] != "finished" or r["note"]]
    bad_up = [r for r in pre + sft if not r["done"] or r["note"]]
    lines += ["", "## Run status", "",
              f"GRPO: {sum(r['state'] == 'finished' and not r['note'] for r in status)} of {len(status)} runs finished and "
              f"verified. Pretrain + SFT: {sum(r['done'] and not r['note'] for r in pre + sft)} of {len(pre + sft)}."]
    if bad_up:
        lines += ["", "| stage | arm | width | lr | state |", "|---|---|---|---|---|"]
        lines += [f"| {'SFT' if 'lr' in r else 'pretrain'} | {r['arm']} | {r['width']} | {r.get('lr', c['pretrain']['lr'])} "
                  f"| {r['note'] or 'not finished'} |" for r in bad_up]
    if bad:
        lines += ["", "| arm | width | GRPO lr | state | note |", "|---|---|---|---|---|"]
        lines += [f"| {r['arm']} | {r['width']} | 2^{r['log2_lr']} | {r['state']} | {r['note']} |" for r in bad]
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    return text


def plot(c, out_dir, arms, widths, sweeps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # One panel per rule; colour is the width (categorical slots 1 and 2 of the reference palette, fixed order),
    # the same in every panel. Orange is below 3:1 on white, so each line is also labelled at its right end.
    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    colour = dict(zip(widths, ("#257de0", "#f47230")))
    grid = [-n for n in grpo_grid(c)]
    fig, axes = plt.subplots(1, len(arms), figsize=(5.0 * len(arms), 3.9), sharey=True, squeeze=False)
    for ax, a in zip(axes[0], arms):
        for w in widths:
            pts, s = sweeps[a][w]
            if not pts:
                continue
            x, y, e = [p["x"] for p in pts], [p["r"] for p in pts], [p["se"] for p in pts]
            ax.errorbar(x, y, yerr=e, color=colour[w], lw=2, marker="o", ms=7.5, mec="white", mew=1.6, elinewidth=1,
                        capsize=0, label=f"width {w}", zorder=3, solid_capstyle="round", solid_joinstyle="round")
            if s is not None:
                ax.plot([s["best_x"]], [s["best_r"]], ls="none", marker="o", ms=13, mfc="none", mec=colour[w], mew=1.4,
                        zorder=2)
                # small width labelled below its ring, large width above: the labels cannot collide when
                # both optima sit at the same learning rate
                below = w == widths[0]
                ax.annotate(f"{w}", (s["best_x"], s["best_r"]), textcoords="offset points",
                            xytext=(0, -19 if below else 11), ha="center", fontsize=8.5, color=INK)
        ax.set_title(c["arms"][a]["label"], fontsize=10.5, color=INK, loc="left")
        ax.set_xticks(grid)
        ax.set_xticklabels([f"$2^{{{k}}}$" for k in grid], fontsize=8.5, color=MUTED)
        ax.set_xlim(min(grid) - 0.4, max(grid) + 0.4)
        ax.set_ylim(bottom=-0.008)
        ax.set_xlabel("GRPO base learning rate", fontsize=9.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, labelcolor=MUTED, labelsize=8.5)
        ax.legend(fontsize=8.5, frameon=False, loc="lower left", labelcolor=INK, handlelength=1.6)
    axes[0][0].set_ylabel("late eval reward", fontsize=9.5, color=INK)
    fig.suptitle(f"KodCode GRPO after {c['tokens_per_param']} tokens-per-parameter pretraining "
                 "(ring = best learning rate of each width)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"lr_transfer.{ext}", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chain", default=next(iter(CHAINS)), choices=list(CHAINS))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    c = CHAINS[args.chain]
    arms, widths = list(c["arms"]), sorted(c["widths"])
    if len(widths) != 2:
        sys.exit("the comparison is defined for two widths")
    out_dir = RESULTS / c["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    sweeps, metrics, status, rows = {}, {}, [], []
    for a in arms:
        sweeps[a] = {}
        for w in widths:
            pts, st = load_grpo(c, a, w)
            status += st
            sweeps[a][w] = (pts, sweep_summary(pts))
            rows += [dict(p, arm=a, width=w) for p in pts]
        (p0, s0), (p1, s1) = sweeps[a][widths[0]], sweeps[a][widths[1]]
        metrics[a] = transfer_metrics(p0, s0, p1, s1) if s0 and s1 else None
    pre, sft = upstream_rows(c, arms, widths)

    with open(out_dir / "runs.csv", "w", newline="") as f:
        cols = ["arm", "width", "x", "lr", "r", "se", "collapsed", "first_train_reward", "late_eval_len", "run"]
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(write_summary(c, out_dir, arms, widths, sweeps, metrics, pre, sft, status))
    if not args.no_plot and rows:
        plot(c, out_dir, arms, widths, sweeps)
    print(f"-> {out_dir.relative_to(REPO)}")


if __name__ == "__main__":
    main()
