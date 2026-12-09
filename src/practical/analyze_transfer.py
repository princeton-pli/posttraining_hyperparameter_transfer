#!/usr/bin/env python
"""Does the alignment-based learning-rate rule transfer the learning rate across width better than CompleteP?

Reads the runs of a test in ``experiment.py`` and compares, for every rule, the target-width
LR sweep with the base-width sweep (where all rules are the same optimizer):

- optimum shift: grid argmax and parabola vertex in log2(lr) (same estimator and bootstrap as
  src/analyze_grpo_task_transfer.py), target minus base, in octaves (0 = perfect transfer);
- collapse-edge shift: lowest collapsed lr above the optimum, target minus base;
- regret of reusing the base-width optimum at the target width, and the reverse;
- curve mismatch: mean |r/peak(target) - r/peak(base)| over the learning rates both sweeps ran.

Unfinished runs are listed and left out, so the script can be rerun while the sweep is in the queue.
Each alignment-arm run is checked against the optimizer record it wrote (alignment_lr_groups.json).

    python src/practical/analyze_transfer.py                 # tables + figure
    python src/practical/analyze_transfer.py --no-plot
Writes results/practical_alignment_lr/<experiment>/{runs.csv, summary.md, lr_transfer.png/pdf}.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import analyze_grpo_task_transfer as att  # noqa: E402  (load_run, analyze_sweep: the estimators of the earlier analysis)
from plot_grpo_task_lr_transfer import COLLAPSE_THRESHOLD  # noqa: E402
from practical.alignment_lr import HORIZON_EXPONENT, AlignmentSpec  # noqa: E402
from practical.experiment import EXPERIMENTS, OUTPUTS, REPO, run_name  # noqa: E402

NAN = float("nan")
RESULTS = REPO / "results" / "practical_alignment_lr"


# ----------------------------------------------------------------------------- loading

def spec_check(exp, arm, name):
    """'' if the run's optimizer record matches the arm, else what is wrong."""
    record = OUTPUTS / name / "alignment_lr_groups.json"
    spec_path = exp["arms"][arm]["spec"]
    if spec_path is None:
        return "has an alignment record but the arm is CompleteP" if record.exists() else ""
    if not record.exists():
        return "no alignment_lr_groups.json (run used plain CompleteP?)"
    used = json.loads(record.read_text())["spec"]
    want = AlignmentSpec.load(REPO / spec_path)
    if used["name"] != want.name or used["exponents"] != want.exponents or used["lr_multipliers"] != want.lr_multipliers:
        return f"ran with spec {used['name']!r}, arm expects {want.name!r}"
    return ""


def load_arm(exp, arm, width):
    """(finished points, status rows) of one arm at one width."""
    pts, status = [], []
    for e in exp["arms"][arm]["lrs"].get(width, []):
        name = run_name(exp, width, arm, e)
        row = {"arm": arm, "width": width, "log2_lr": e, "run": name, "state": "missing", "note": ""}
        m = att.load_run(name) if (OUTPUTS / name).is_dir() else None
        if m is not None:
            row["state"] = "finished" if m["last_step"] >= exp["grpo_steps"] else f"partial (step {m['last_step']})"
            row["note"] = spec_check(exp, arm, name)
            if row["state"] == "finished" and not row["note"]:
                r = m["late_eval_reward"]
                pts.append({"x": float(e), "lr": 2.0 ** e, "r": r, "collapsed": r < COLLAPSE_THRESHOLD,
                            "se": math.sqrt(max(r * (1 - r), 1e-4) / m["n_eval_prompts"]), "run": name,
                            "first_train_reward": m["first_train_reward"], "late_eval_len": m["late_eval_len"]})
        elif (OUTPUTS / name).is_dir():
            row["state"] = "started, no eval history yet"
        status.append(row)
    return sorted(pts, key=lambda p: p["x"]), status


# ----------------------------------------------------------------------------- metrics

def reward_at(pts, x):
    for p in pts:
        if abs(p["x"] - x) < 1e-9:
            return p["r"]
    return NAN


def sweep_summary(pts):
    """Optimum and collapse edge of one sweep; None when fewer than two healthy points exist."""
    s = att.analyze_sweep(pts) if len(pts) >= 2 else None
    if s is None:
        return None
    xs = [p["x"] for p in s["pts"]]
    return {"best_x": s["best"]["x"], "best_r": s["best"]["r"], "peak_x": s["peak_x"], "peak_sd": s["peak_sd"],
            "collapse_x": s["collapse_x"], "n": s["n_lrs"], "n_healthy": s["n_healthy"],
            # the optimum is only bracketed if a learning rate was run on each side of it
            "bracketed": min(xs) < s["best"]["x"] < max(xs)}


def transfer_metrics(base_pts, base, target_pts, target):
    shared = sorted({p["x"] for p in base_pts} & {p["x"] for p in target_pts})
    mismatch = (float(np.mean([abs(reward_at(target_pts, x) / target["best_r"] - reward_at(base_pts, x) / base["best_r"])
                               for x in shared])) if shared else NAN)
    r_t_at_base = reward_at(target_pts, base["best_x"])
    r_b_at_target = reward_at(base_pts, target["best_x"])
    return {
        "shift_grid": target["best_x"] - base["best_x"],
        "shift_fit": target["peak_x"] - base["peak_x"],
        "shift_fit_sd": math.hypot(target["peak_sd"], base["peak_sd"]),
        "collapse_shift": target["collapse_x"] - base["collapse_x"],
        "regret_base_lr_at_target": 1 - r_t_at_base / target["best_r"],
        "regret_target_lr_at_base": 1 - r_b_at_target / base["best_r"],
        "reward_at_base_opt": r_t_at_base,
        "reward_one_octave_above": reward_at(target_pts, base["best_x"] + 1),
        "curve_mismatch": mismatch, "n_shared": len(shared),
    }


# ----------------------------------------------------------------------------- output

def fmt(v, nd=2, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def pct(v):
    return "–" if isinstance(v, float) and math.isnan(v) else f"{100 * v:.1f}%"


def lr_label(x):
    return "–" if isinstance(x, float) and math.isnan(x) else f"2^{int(round(x))}"


def write_summary(exp, out_dir, arms, base, base_pts, status):
    bw, tw = exp["base_width"], exp["target_width"]
    lines = [f"# {exp['title']}: learning-rate transfer {bw} → {tw} by rule", "",
             "Late eval reward = mean of the last two evals (500 held-out prompts × 8 samples). Optimum: grid argmax "
             "and parabola vertex in log2(lr) ±1σ (binomial bootstrap); shifts are target minus base in octaves, "
             "0 = perfect transfer. Every rule is the same optimizer as CompleteP at the base width, so the base "
             f"sweep is shared: optimum {lr_label(base['best_x'])} (fit {fmt(base['peak_x'])} ± {fmt(base['peak_sd'])}), "
             f"reward {fmt(base['best_r'], 3)}, collapse from {lr_label(base['collapse_x'])}.", "",
             "## Transfer by rule", "",
             f"| rule at width {tw} | runs | optimum (grid) | optimum (fit) | shift (grid) | shift (fit) ±1σ | collapse edge "
             f"| collapse shift | reward at the {bw} optimum | one octave above | regret {bw}→{tw} | regret {tw}→{bw} "
             "| curve mismatch |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, (pts, s, t) in arms.items():
        label = exp["arms"][arm]["label"]
        n = f"{len(pts)}/{len(exp['arms'][arm]['lrs'].get(tw, []))}"
        if s is None:
            cells = " | ".join(f"{lr_label(p['x'])}: {fmt(p['r'], 3)}" for p in pts) or "no finished run"
            lines.append(f"| {label} | {n} | – | – | – | – | – | – | – | – | – | – | {cells} |")
            continue
        opt = lr_label(s["best_x"]) + ("" if s["bracketed"] else " (grid edge)")
        lines.append(
            f"| {label} | {n} | {opt} | {fmt(s['peak_x'])} ± {fmt(s['peak_sd'])} | {fmt(t['shift_grid'], 0, True)} "
            f"| {fmt(t['shift_fit'], 2, True)} ± {fmt(t['shift_fit_sd'])} | {lr_label(s['collapse_x'])} "
            f"| {fmt(t['collapse_shift'], 0, True)} | {fmt(t['reward_at_base_opt'], 3)} "
            f"| {fmt(t['reward_one_octave_above'], 3)} | {pct(t['regret_base_lr_at_target'])} "
            f"| {pct(t['regret_target_lr_at_base'])} | {fmt(t['curve_mismatch'], 3)} |")

    grid = sorted({p["x"] for p in base_pts} | {p["x"] for pts, _, _ in arms.values() for p in pts})
    lines += ["", "## Late eval reward by learning rate", "",
              "| sweep | " + " | ".join(lr_label(x) for x in grid) + " |", "|---|" + "---|" * len(grid),
              f"| width {bw}, all rules | " + " | ".join(fmt(reward_at(base_pts, x), 3) for x in grid) + " |"]
    for arm, (pts, _, _) in arms.items():
        lines.append(f"| width {tw}, {exp['arms'][arm]['label']} | "
                     + " | ".join(fmt(reward_at(pts, x), 3) for x in grid) + " |")

    # The paper's token-horizon factor is a global lr multiplier c, which moves a sweep by -log2(c) octaves
    # in nominal lr.  Keyed to the GRPO step count it is 1 here; keyed to the pretraining length it is not.
    ratio = exp["pretrain_steps"][tw] / exp["pretrain_steps"][bw]
    c = ratio ** (-HORIZON_EXPONENT)
    lines += ["", "## Token-horizon factor (no extra runs)", "",
              f"Both widths run {exp['grpo_steps']} GRPO steps, so the paper's factor (steps ratio)^(-1/3) is 1 in "
              f"this stage. Keyed to the pretraining length instead ({exp['pretrain_steps'][tw]} vs "
              f"{exp['pretrain_steps'][bw]} steps, ratio {ratio:.2f}) it would multiply every width-{tw} learning "
              f"rate by {c:.2f}, i.e. move each width-{tw} optimum by {-math.log2(c):+.2f} octaves in base lr:", "",
              "| rule | shift (fit) as run | shift with the pretraining-keyed factor |", "|---|---|---|"]
    for arm, (pts, s, t) in arms.items():
        if s is not None:
            lines.append(f"| {exp['arms'][arm]['label']} | {fmt(t['shift_fit'], 2, True)} "
                         f"| {fmt(t['shift_fit'] - math.log2(c), 2, True)} |")

    pending = [r for r in status if r["state"] != "finished" or r["note"]]
    lines += ["", "## Run status", "",
              f"{sum(r['state'] == 'finished' and not r['note'] for r in status)} of {len(status)} runs finished and verified."]
    if pending:
        lines += ["", "| arm | width | lr | state | note |", "|---|---|---|---|---|"]
        lines += [f"| {r['arm']} | {r['width']} | 2^{r['log2_lr']} | {r['state']} | {r['note']} |" for r in pending]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def plot(exp, out_dir, arms, base_pts, base):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reference palette of the chart guidelines: neutral ink for the shared base sweep, categorical
    # slots 1 and 2 (blue, orange) for CompleteP and the rule of the panel.
    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    C_BASE, C_CP, C_RULE = "#8c8c8c", "#257de0", "#f47230"
    bw, tw = exp["base_width"], exp["target_width"]
    cp_pts = arms.get("completep", ([], None, None))[0]
    rules = [a for a in arms if a not in ("completep", "completep_rerun") and arms[a][0]] or [None]

    fig, axes = plt.subplots(1, len(rules), figsize=(max(4.6 * len(rules), 6.4), 3.9), sharey=True, squeeze=False)
    xs_all = [p["x"] for p in base_pts + cp_pts] + [p["x"] for a in rules if a for p in arms[a][0]]
    lo, hi = min(xs_all), max(xs_all)

    def draw(ax, pts, color, label, z):
        if not pts:
            return
        x, y, e = [p["x"] for p in pts], [p["r"] for p in pts], [p["se"] for p in pts]
        ax.errorbar(x, y, yerr=e, color=color, lw=2, marker="o", ms=7.5, mec="white", mew=1.6, elinewidth=1,
                    capsize=0, label=label, zorder=z, solid_capstyle="round", solid_joinstyle="round")

    for ax, arm in zip(axes[0], rules):
        ax.axvline(base["best_x"], color=GRID, lw=1, zorder=0)
        ax.text(base["best_x"], 1.0, f" {bw} optimum", transform=ax.get_xaxis_transform(), ha="left", va="top",
                fontsize=8, color=MUTED)
        draw(ax, base_pts, C_BASE, f"width {bw} (every rule)", 2)
        draw(ax, cp_pts, C_CP, f"width {tw}, CompleteP", 3)
        if arm:
            draw(ax, arms[arm][0], C_RULE, f"width {tw}, {exp['arms'][arm]['label']}", 4)
            rerun = arms.get("completep_rerun", ([], None, None))[0]
            if rerun:
                ax.plot([p["x"] for p in rerun], [p["r"] for p in rerun], ls="none", marker="D", ms=6, mfc="white",
                        mec=C_CP, mew=1.6, zorder=5, label=f"width {tw}, CompleteP rerun")
        ax.set_title(exp["arms"][arm]["label"] if arm else "CompleteP", fontsize=10.5, color=INK, loc="left")
        ax.set_xticks(range(int(lo), int(hi) + 1))
        ax.set_xticklabels([f"$2^{{{k}}}$" for k in range(int(lo), int(hi) + 1)], fontsize=8.5, color=MUTED)
        ax.set_xlim(lo - 0.4, hi + 0.4)
        ax.set_ylim(bottom=-0.008)
        ax.set_xlabel("base learning rate", fontsize=9.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, labelcolor=MUTED, labelsize=8.5)
        ax.legend(fontsize=8, frameon=False, loc="lower left", labelcolor=INK, handlelength=1.6)
    axes[0][0].set_ylabel("late eval reward", fontsize=9.5, color=INK)
    fig.suptitle(f"{exp['title']}, width {bw} vs {tw}", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"lr_transfer.{ext}", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default="kodcode_w512_to_w2048", choices=list(EXPERIMENTS))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    exp = EXPERIMENTS[args.experiment]
    out_dir = RESULTS / exp["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    bw, tw = exp["base_width"], exp["target_width"]

    base_pts, status = load_arm(exp, "completep", bw)
    base = sweep_summary(base_pts)
    if base is None:
        sys.exit(f"the base-width ({bw}) sweep is missing")
    arms, rows = {}, [dict(p, arm="completep", width=bw) for p in base_pts]
    for arm in exp["arms"]:
        pts, st = load_arm(exp, arm, tw)
        status += st
        s = sweep_summary(pts)
        arms[arm] = (pts, s, transfer_metrics(base_pts, base, pts, s) if s else None)
        rows += [dict(p, arm=arm, width=tw) for p in pts]

    with open(out_dir / "runs.csv", "w", newline="") as f:
        cols = ["arm", "width", "x", "lr", "r", "se", "collapsed", "first_train_reward", "late_eval_len", "run"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(write_summary(exp, out_dir, arms, base, base_pts, status))
    if not args.no_plot:
        plot(exp, out_dir, arms, base_pts, base)
    print(f"\n-> {out_dir.relative_to(REPO)}")


if __name__ == "__main__":
    main()
