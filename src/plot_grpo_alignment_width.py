#!/usr/bin/env python
"""Width dependence of the GRPO update alignment, Standard vs Scaled (CompleteP).

Reads results/grpo_alignment/raw/*.csv (from src/probe_grpo_alignment.py) and, per task and per matrix type
(embed, W_q, W_k, W_v, W_o, W_gate/up, W_down, unembed), compares widths 512 / 1024 / 2048 under three lr
conditions: the per-width LR-sweep optimum, fixed lr 2^-14 and fixed lr 2^-13.

Two views of "is the alignment width dependent":
  * the finite-width exponent alpha(w) = log_{d_in} R(w), R = rms(dW h)/(rms(dW) rms(h)), and its slope per
    doubling of width;
  * the direct width-scaling exponent of the ratio, alpha_fit = d log2 R / d log2 w, fitted over the three widths.
    For matrices whose fan-in is the width (q, k, v, gate/up, lm_head) R ~ w^alpha_fit, with 1/2 = no
    alignment and 1 = full alignment; alpha_fit = alpha(w) + log2(w) * d alpha / d log2 w, so a small slope of
    alpha(w) is amplified by log2(w) ~ 10. For W_o (fan-in 2048), W_down (8192) and the embedding (V) the
    fan-in is fixed, so alpha_fit measures how the ratio itself drifts with width (0 = none).

Writes alignment_vs_width_<task>.{png,pdf,svg} (alpha vs width), alignment_ratio_vs_width_<task>.* (log2 R
relative to width 512 with the 1/2 and 1 reference slopes), width_dependence.csv and width_dependence.md.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_grpo_wide_lr_transfer import PAPER_STYLE  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "grpo_alignment"
BEST_LR_CSV = REPO / "results" / "grpo_all_tasks" / "best_lr.csv"
TASK_TITLE = {"gsm8k": "GSM8k-Aug", "numina": "NuminaMath-CoT"}
ARMS = [("baseline", "Standard"), ("completep", "Scaled")]
ARM_STYLE = {"baseline": {"color": "#1f77b4", "marker": "o"}, "completep": {"color": "#d62728", "marker": "s"}}
WIDTHS = [512, 1024, 2048]
# (key, label, fan-in follows width?)
GROUPS = [("embed", "Emb", False), ("q", "$W_q$", True), ("k", "$W_k$", True), ("v", "$W_v$", True),
          ("o", "$W_o$", False), ("mlp_in", "$W_{gate,up}$", True), ("down", "$W_{down}$", False),
          ("unembed", "Unemb", True)]
CONDITIONS = [("best", "per-width optimum"), (-14.0, "lr $2^{-14}$"), (-13.0, "lr $2^{-13}$")]


def load(results_dir):
    files = sorted((results_dir / "raw").glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "data" not in df.columns:
        df["data"] = "gold"
    df["data"] = df["data"].fillna("gold")
    df = df[df["data"] == "gold"].drop_duplicates(subset=["run", "step", "module"], keep="last")
    df = df[df["step"] == df.groupby("run")["step"].transform("max")]        # final checkpoint only
    df["group8"] = df["group"].replace({"gate": "mlp_in", "up": "mlp_in"})
    best = {}
    with open(BEST_LR_CSV) as f:
        for r in csv.DictReader(f):
            if r["task"] in TASK_TITLE:
                best[(r["task"], r["parameterization"], int(r["hidden_size"]))] = float(r["best_lr_shared_grid"])
    df["is_best"] = [math.isclose(best.get((t, a, w), -1.0), float(lr), rel_tol=1e-6)
                     for t, a, w, lr in zip(df["task"], df["arm"], df["hidden_size"], df["lr"])]
    keys = ["task", "arm", "hidden_size", "lr", "lr_log2", "is_best", "group8"]
    agg = df.groupby(keys).agg(alpha=("alpha_t", "mean"), alpha_sd=("alpha_t", "std"), din=("din", "first"),
                               rms_dW=("rms_dW", "mean"), rms_h=("rms_ht", "mean"), rms_dWh=("rms_dWht", "mean"),
                               n_layers=("alpha_t", "size")).reset_index()
    agg["alpha_sd"] = agg["alpha_sd"].fillna(0.0)
    agg["log2_R"] = agg["alpha"] * np.log2(agg["din"])         # log2 of rms(dW h)/(rms(dW) rms(h)) (geometric mean over layers)
    return agg


def select(agg, task, arm, cond, group):
    s = agg[(agg["task"] == task) & (agg["arm"] == arm) & (agg["group8"] == group)]
    s = s[s["is_best"]] if cond == "best" else s[np.isclose(s["lr_log2"], cond)]
    return s.sort_values("hidden_size")


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else float("nan")


def table(agg, tasks):
    rows = []
    for task in tasks:
        for cond, cond_label in CONDITIONS:
            for arm, arm_label in ARMS:
                for g, g_label, follows in GROUPS:
                    s = select(agg, task, arm, cond, g)
                    if len(s) < 2:
                        continue
                    lw = np.log2(s["hidden_size"].values)
                    rec = {"task": task, "condition": cond_label.replace("$", "").replace("^{", "^").replace("}", ""),
                           "arm": arm_label, "group": g, "fan_in_is_width": follows,
                           "lrs": " ".join(f"2^{v:.0f}" for v in s["lr_log2"]),
                           "alpha_512": np.nan, "alpha_1024": np.nan, "alpha_2048": np.nan,
                           "alpha_slope_per_doubling": fit(lw, s["alpha"].values),
                           "alpha_fit": fit(lw, s["log2_R"].values)}
                    for w, a in zip(s["hidden_size"], s["alpha"]):
                        rec[f"alpha_{w}"] = a
                    rows.append(rec)
    return pd.DataFrame(rows)


def fig_alpha(agg, task, out):
    fig, axes = plt.subplots(len(CONDITIONS), len(GROUPS), figsize=(1.5 * len(GROUPS) + 0.9, 1.75 * len(CONDITIONS) + 0.9),
                             sharex=True, sharey=True)
    for r, (cond, cond_label) in enumerate(CONDITIONS):
        for c, (g, g_label, follows) in enumerate(GROUPS):
            ax = axes[r, c]
            for arm, arm_label in ARMS:
                s = select(agg, task, arm, cond, g)
                if s.empty:
                    continue
                st = ARM_STYLE[arm]
                ax.errorbar(np.log2(s["hidden_size"]), s["alpha"], yerr=s["alpha_sd"], color=st["color"], marker=st["marker"],
                            lw=1.0, ms=3.5, capsize=1.5, elinewidth=0.6)
                if len(s) >= 2:
                    af = fit(np.log2(s["hidden_size"]), s["log2_R"])
                    ax.text(0.97, 0.95 if arm == "baseline" else 0.82, f"{af:+.2f}", transform=ax.transAxes,
                            ha="right", va="top", fontsize=7, color=st["color"])
            ax.axhline(0.5, color="0.6", lw=0.6, ls=":")
            if r == 0:
                ax.set_title(g_label)
            if c == 0:
                ax.set_ylabel(f"{cond_label}\n" + r"$\alpha$", fontsize=8)
            if r == len(CONDITIONS) - 1:
                ax.set_xticks(np.log2(WIDTHS))
                ax.set_xticklabels([str(w) for w in WIDTHS], fontsize=7)
                ax.set_xlabel("width", fontsize=8)
    axes[0, 0].set_xlim(np.log2(WIDTHS[0]) - 0.4, np.log2(WIDTHS[-1]) + 0.4)
    sel = agg[agg["task"] == task]
    axes[0, 0].set_ylim(min(0.49, sel["alpha"].min() - 0.02), sel["alpha"].max() + 0.09)   # headroom for the exponent labels
    handles = [Line2D([], [], color=ARM_STYLE[a]["color"], marker=ARM_STYLE[a]["marker"], lw=1.0, label=l) for a, l in ARMS]
    axes[0, 0].legend(handles=handles, frameon=False, fontsize=7, loc="lower left")
    fig.suptitle(f"{TASK_TITLE[task]}: update alignment vs width, Standard vs Scaled (final checkpoint; "
                 "number = fitted width exponent of rms($\\Delta W h$)/(rms($\\Delta W$) rms($h$)))", fontsize=9.5)
    fig.tight_layout()
    save(fig, out / f"alignment_vs_width_{task}")


def fig_ratio(agg, task, out):
    fig, axes = plt.subplots(len(CONDITIONS), len(GROUPS), figsize=(1.5 * len(GROUPS) + 0.9, 1.75 * len(CONDITIONS) + 0.9),
                             sharex=True, sharey=True)
    x0 = np.log2(WIDTHS[0])
    xs = np.array([x0 - 0.2, np.log2(WIDTHS[-1]) + 0.2])
    for r, (cond, cond_label) in enumerate(CONDITIONS):
        for c, (g, g_label, follows) in enumerate(GROUPS):
            ax = axes[r, c]
            refs = [(0.5, "1/2"), (1.0, "1")] if follows else [(0.0, "0")]
            for slope, lab in refs:
                ax.plot(xs, slope * (xs - x0), color="0.6", lw=0.6, ls=":")
                ax.text(xs[-1], slope * (xs[-1] - x0), lab, fontsize=6, color="0.45", ha="left", va="center")
            for arm, arm_label in ARMS:
                s = select(agg, task, arm, cond, g)
                if s.empty:
                    continue
                st = ARM_STYLE[arm]
                lw = np.log2(s["hidden_size"].values)
                y = s["log2_R"].values - s["log2_R"].values[0]
                ax.plot(lw, y, color=st["color"], marker=st["marker"], lw=1.0, ms=3.5)
            if r == 0:
                ax.set_title(g_label)
            if c == 0:
                ax.set_ylabel(f"{cond_label}\n" + r"$\log_2 R(w)/R(512)$", fontsize=8)
            if r == len(CONDITIONS) - 1:
                ax.set_xticks(np.log2(WIDTHS))
                ax.set_xticklabels([str(w) for w in WIDTHS], fontsize=7)
                ax.set_xlabel("width", fontsize=8)
    axes[0, 0].set_xlim(x0 - 0.4, np.log2(WIDTHS[-1]) + 0.9)
    axes[0, 0].set_ylim(-0.6, 2.4)
    handles = [Line2D([], [], color=ARM_STYLE[a]["color"], marker=ARM_STYLE[a]["marker"], lw=1.0, label=l) for a, l in ARMS]
    axes[0, 0].legend(handles=handles, frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(f"{TASK_TITLE[task]}: width scaling of $R$ = rms($\\Delta W h$)/(rms($\\Delta W$) rms($h$)); dotted = "
                 "no alignment (slope 1/2) and full alignment (slope 1) for width fan-in, 0 for fixed fan-in", fontsize=9.5)
    fig.tight_layout()
    save(fig, out / f"alignment_ratio_vs_width_{task}")


def save(fig, stem):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{stem}.{ext}", dpi=220)
    plt.close(fig)


def write_md(tab, out):
    lines = ["# Width dependence of the GRPO update alignment (final checkpoints)", "",
             "alpha_w = finite-width exponent log_{d_in} R at width w, R = rms(dW h)/(rms(dW) rms(h)); "
             "slope = d alpha / d log2(width); alpha_fit = d log2 R / d log2 width (the asymptotic exponent; "
             "1/2 = no alignment, 1 = full alignment when the fan-in is the width, 0 = no drift when it is fixed).", ""]
    for task in tab["task"].unique():
        lines += [f"## {TASK_TITLE[task]}", ""]
        for cond in tab["condition"].unique():
            lines += [f"### {cond}", "",
                      "| group | fan-in = width | " + " | ".join(f"{l} a512 / a1024 / a2048 | {l} slope | {l} alpha_fit" for _, l in ARMS) + " | lrs (Standard; Scaled) |",
                      "|---|---|" + "---|---|---|" * len(ARMS) + "---|"]
            for g, g_label, follows in GROUPS:
                cells = []
                lrs = []
                for arm, arm_label in ARMS:
                    r = tab[(tab["task"] == task) & (tab["condition"] == cond) & (tab["arm"] == arm_label) & (tab["group"] == g)]
                    if r.empty:
                        cells += ["-", "-", "-"]
                        lrs.append("-")
                        continue
                    r = r.iloc[0]
                    cells += [f"{r['alpha_512']:.3f} / {r['alpha_1024']:.3f} / {r['alpha_2048']:.3f}",
                              f"{r['alpha_slope_per_doubling']:+.3f}", f"{r['alpha_fit']:+.2f}"]
                    lrs.append(r["lrs"])
                lines.append(f"| {g} | {'yes' if follows else 'no'} | " + " | ".join(cells) + f" | {'; '.join(lrs)} |")
            lines.append("")
    # cross-task, cross-condition averages of alpha_fit for width-fan-in groups
    lines += ["## alpha_fit averaged over tasks and lr conditions (fan-in = width groups)", "",
              "| group | " + " | ".join(l for _, l in ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for g, g_label, follows in GROUPS:
        if not follows:
            continue
        cells = []
        for arm, arm_label in ARMS:
            r = tab[(tab["arm"] == arm_label) & (tab["group"] == g)]["alpha_fit"]
            cells.append(f"{r.mean():+.2f} (sd {r.std():.2f}, n={len(r)})")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    lines.append("")
    (out / "width_dependence.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--tasks", nargs="+", default=list(TASK_TITLE))
    args = ap.parse_args()
    out = Path(args.results_dir)
    agg = load(out)
    tab = table(agg, args.tasks)
    tab.to_csv(out / "width_dependence.csv", index=False)
    write_md(tab, out)
    with plt.rc_context(PAPER_STYLE):
        for task in args.tasks:
            fig_alpha(agg, task, out)
            fig_ratio(agg, task, out)
    print(f"[width] wrote alignment_vs_width_*, alignment_ratio_vs_width_*, width_dependence.{{csv,md}} to {out}")


if __name__ == "__main__":
    main()
