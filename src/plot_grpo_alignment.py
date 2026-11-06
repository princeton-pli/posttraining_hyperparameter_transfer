#!/usr/bin/env python
"""Figures + summary for the GRPO weight/activation alignment probe (src/probe_grpo_alignment.py).

Reads results/grpo_alignment/raw/*.csv (one row per checkpoint x weight matrix) and writes, per task,

  alignment_alpha_<task>.{png,pdf,svg}      alpha_t per parameter group, Standard | Scaled, one curve per width
                                            (final checkpoint at the LR-sweep optimum; bars = std over layers)
  alignment_exponents_<task>.*              alpha_t / omega / nu / A_t, same layout
  alignment_vs_lr_<task>.*                  alpha_t vs GRPO lr per group (final checkpoint), rows Standard | Scaled
  alignment_vs_step_<task>.*                alpha_t vs training step per group (best lr)
  alignment_by_layer_<task>.*               alpha_t vs layer index per matrix type (best lr, final checkpoint)
  update_size_<task>.*                      rms(dW)/rms(W0), rms(dW h)/rms(W h), rms(dh)/rms(h0) per group vs width

plus alignment_summary.csv (group means per checkpoint) and summary.md (tables + width/lr slopes).

Usage: python src/plot_grpo_alignment.py [--results-dir results/grpo_alignment] [--tasks gsm8k numina]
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
GROUPS = ["embed", "q", "k", "v", "o", "mlp", "unembed"]
GROUP_LABEL = {"embed": "Emb", "q": "$W_q$", "k": "$W_k$", "v": "$W_v$", "o": "$W_o$", "mlp": "MLP", "unembed": "Unemb"}
MATRICES = ["q", "k", "v", "o", "gate", "up", "down"]
MATRIX_LABEL = {"q": "$W_q$", "k": "$W_k$", "v": "$W_v$", "o": "$W_o$", "gate": "$W_{gate}$", "up": "$W_{up}$", "down": "$W_{down}$"}
EXPONENTS = [("alpha_t", r"$\alpha$  (log$_{d_{in}}$ of $\|\Delta W h\|$ ratio)"),
             ("omega", r"$\omega$  ($W_0\,\Delta h$)"),
             ("nu", r"$\nu$  ($\Delta W\,\Delta h$)"),
             ("A_t", r"$A$  (full $W_t h_t$, Everett et al.)")]
SIZES = [("rel_dW", r"rms($\Delta W$) / rms($W_0$)"),
         ("rel_out_change", r"rms($\Delta W\,h_t$) / rms($W_t h_t$)"),
         ("rel_in_change", r"rms($\Delta h$) / rms($h_0$) at the layer input")]
REF_LINES = [(0.5, "no alignment"), (0.75, "mid"), (1.0, "full")]


def width_colors(widths):
    cmap = plt.get_cmap("viridis")
    return {w: cmap(0.06 + 0.79 * i / max(1, len(widths) - 1)) for i, w in enumerate(widths)}


def load_raw(results_dir):
    files = sorted((results_dir / "raw").glob("*.csv"))
    if not files:
        raise SystemExit(f"no raw CSVs under {results_dir / 'raw'}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "data" not in df.columns:
        df["data"] = "gold"
    df["data"] = df["data"].fillna("gold")
    df = df.drop_duplicates(subset=["run", "step", "module", "data"], keep="last")
    df["group7"] = df["group"].replace({"gate": "mlp", "up": "mlp", "down": "mlp"})
    df["eff_out_change"] = df["rms_dWht"] * df["forward_scale"]
    best = {}
    with open(BEST_LR_CSV) as f:
        for r in csv.DictReader(f):
            if r["task"] in TASK_TITLE:
                best[(r["task"], r["parameterization"], int(r["hidden_size"]))] = float(r["best_lr_shared_grid"])
    df["is_best"] = [math.isclose(best.get((t, a, w), -1.0), float(lr), rel_tol=1e-6)
                     for t, a, w, lr in zip(df["task"], df["arm"], df["hidden_size"], df["lr"])]
    final = df.groupby("run")["step"].transform("max")
    df["is_final"] = df["step"] == final
    return df


def aggregate(df):
    keys = ["task", "arm", "hidden_size", "lr", "lr_log2", "step", "run", "is_best", "is_final", "group7", "data"]
    cols = ["alpha_t", "alpha_0", "omega", "nu", "A_t", "A_0", "rel_dW", "rel_out_change", "rel_in_change",
            "eff_out_change", "rms_dW", "rms_ht", "rms_dh"]
    g = df.groupby(keys)[cols]
    mean, std = g.mean(), g.std().fillna(0.0)
    std.columns = [c + "_sd" for c in std.columns]
    return pd.concat([mean, std], axis=1).reset_index()


def errorbar_groups(ax, sub, col, widths, colors, xcats, offset=0.0, log=False):
    for i, w in enumerate(widths):
        s = sub[sub["hidden_size"] == w].set_index("group7").reindex(xcats)
        x = np.arange(len(xcats)) + offset * (i - (len(widths) - 1) / 2)
        y, sd = s[col].values.astype(float), s[col + "_sd"].values.astype(float)
        yerr = np.vstack([np.minimum(sd, 0.9 * np.abs(y)), sd]) if log else sd
        ax.errorbar(x, y, yerr=yerr, color=colors[w], marker="o", lw=1.0, capsize=1.5, elinewidth=0.6,
                    label=f"width {w}")


def width_legend(ax, widths, colors, **kw):
    handles = [Line2D([], [], color=colors[w], marker="o", lw=1.0, label=f"width {w}") for w in widths]
    ax.legend(handles=handles, frameon=False, **kw)


def ref_lines(ax, ymin, ymax):
    for y, lab in REF_LINES:
        ax.axhline(y, color="0.6", lw=0.6, ls=":")
        if ymin + 0.01 <= y <= ymax - 0.01:
            ax.text(0.995, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, color="0.45")


def fig_alpha(agg, task, out, colors, widths):
    sel = agg[(agg["task"] == task) & agg["is_best"] & agg["is_final"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.7), sharey=True)
    ymin, ymax = sel["alpha_t"].min() - 0.03, sel["alpha_t"].max() + 0.03
    for ax, (arm, label) in zip(axes, ARMS):
        sub = sel[sel["arm"] == arm]
        errorbar_groups(ax, sub, "alpha_t", widths, colors, GROUPS, offset=0.12)
        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels([GROUP_LABEL[g] for g in GROUPS])
        ax.set_title(label)
        ax.set_ylim(ymin, ymax)
        ref_lines(ax, ymin, ymax)
    axes[0].set_ylabel(r"alignment exponent $\alpha$ of $\Delta W$")
    width_legend(axes[0], widths, colors, loc="upper left")
    fig.suptitle(f"{TASK_TITLE[task]}: GRPO update alignment (final checkpoint, LR-sweep optimum)", fontsize=10)
    fig.tight_layout()
    save(fig, out / f"alignment_alpha_{task}")


def fig_exponents(agg, task, out, colors, widths):
    sel = agg[(agg["task"] == task) & agg["is_best"] & agg["is_final"]]
    fig, axes = plt.subplots(len(EXPONENTS), 2, figsize=(7.6, 1.9 * len(EXPONENTS) + 0.6), sharex=True)
    for r, (col, lab) in enumerate(EXPONENTS):
        vals = sel[col].dropna()
        ymin, ymax = vals.min() - 0.03, vals.max() + 0.03
        for c, (arm, label) in enumerate(ARMS):
            ax = axes[r, c]
            errorbar_groups(ax, sel[sel["arm"] == arm], col, widths, colors, GROUPS, offset=0.12)
            ax.set_ylim(ymin, ymax)
            ref_lines(ax, ymin, ymax)
            if r == 0:
                ax.set_title(label)
            if c == 0:
                ax.set_ylabel(lab, fontsize=8)
            if r == len(EXPONENTS) - 1:
                ax.set_xticks(range(len(GROUPS)))
                ax.set_xticklabels([GROUP_LABEL[g] for g in GROUPS])
    width_legend(axes[0, 0], widths, colors, loc="upper left")
    fig.suptitle(f"{TASK_TITLE[task]}: alignment exponents of the GRPO update (final checkpoint, best lr)", fontsize=10)
    fig.tight_layout()
    save(fig, out / f"alignment_exponents_{task}")


def fig_vs_lr(agg, task, out, colors, widths):
    sel = agg[(agg["task"] == task) & agg["is_final"]]
    if sel["lr"].nunique() < 2:
        return
    fig, axes = plt.subplots(2, len(GROUPS), figsize=(1.55 * len(GROUPS) + 0.8, 4.2), sharex=True, sharey=True)
    for r, (arm, label) in enumerate(ARMS):
        for c, g in enumerate(GROUPS):
            ax = axes[r, c]
            for w in widths:
                s = sel[(sel["arm"] == arm) & (sel["hidden_size"] == w) & (sel["group7"] == g)].sort_values("lr_log2")
                if s.empty:
                    continue
                ax.plot(s["lr_log2"], s["alpha_t"], color=colors[w], marker="o", lw=1.0, label=f"width {w}")
                b = s[s["is_best"]]
                ax.plot(b["lr_log2"], b["alpha_t"], color=colors[w], marker="o", ms=7, mfc="none", lw=0)
            if r == 0:
                ax.set_title(GROUP_LABEL[g])
            if c == 0:
                ax.set_ylabel(f"{label}\n" + r"$\alpha$")
            if r == 1:
                ax.set_xlabel(r"$\log_2$ GRPO lr")
            for y, _ in REF_LINES:
                ax.axhline(y, color="0.6", lw=0.6, ls=":")
    lo, hi = sel["alpha_t"].min() - 0.03, sel["alpha_t"].max() + 0.03
    axes[0, 0].set_ylim(lo, hi)
    width_legend(axes[0, 0], widths, colors, loc="upper left", fontsize=7)
    fig.suptitle(f"{TASK_TITLE[task]}: update alignment vs GRPO learning rate (final checkpoint; ring = LR-sweep optimum)",
                 fontsize=10)
    fig.tight_layout()
    save(fig, out / f"alignment_vs_lr_{task}")


def fig_vs_step(agg, task, out, colors, widths):
    sel = agg[(agg["task"] == task) & agg["is_best"]]
    fig, axes = plt.subplots(2, len(GROUPS), figsize=(1.55 * len(GROUPS) + 0.8, 4.2), sharey=True)
    for r, (arm, label) in enumerate(ARMS):
        for c, g in enumerate(GROUPS):
            ax = axes[r, c]
            for w in widths:
                s = sel[(sel["arm"] == arm) & (sel["hidden_size"] == w) & (sel["group7"] == g)].sort_values("step")
                if s.empty:
                    continue
                ax.plot(s["step"], s["alpha_t"], color=colors[w], marker="o", lw=1.0, label=f"width {w}")
            if r == 0:
                ax.set_title(GROUP_LABEL[g])
            if c == 0:
                ax.set_ylabel(f"{label}\n" + r"$\alpha$")
            if r == 1:
                ax.set_xlabel("GRPO step")
            ax.tick_params(axis="x", labelsize=7)
            for y, _ in REF_LINES:
                ax.axhline(y, color="0.6", lw=0.6, ls=":")
    lo, hi = sel["alpha_t"].min() - 0.03, sel["alpha_t"].max() + 0.03
    axes[0, 0].set_ylim(lo, hi)
    width_legend(axes[0, 0], widths, colors, loc="upper left", fontsize=7)
    fig.suptitle(f"{TASK_TITLE[task]}: update alignment along GRPO training (LR-sweep optimum)", fontsize=10)
    fig.tight_layout()
    save(fig, out / f"alignment_vs_step_{task}")


def fig_by_layer(df, task, out, colors, widths):
    sel = df[(df["task"] == task) & df["is_best"] & df["is_final"] & df["group"].isin(MATRICES)]
    fig, axes = plt.subplots(2, len(MATRICES), figsize=(1.55 * len(MATRICES) + 0.8, 4.2), sharex=True, sharey=True)
    for r, (arm, label) in enumerate(ARMS):
        for c, g in enumerate(MATRICES):
            ax = axes[r, c]
            for w in widths:
                s = sel[(sel["arm"] == arm) & (sel["hidden_size"] == w) & (sel["group"] == g)].sort_values("layer")
                if s.empty:
                    continue
                ax.plot(s["layer"], s["alpha_t"], color=colors[w], marker="o", lw=1.0, label=f"width {w}")
            if r == 0:
                ax.set_title(MATRIX_LABEL[g])
            if c == 0:
                ax.set_ylabel(f"{label}\n" + r"$\alpha$")
            if r == 1:
                ax.set_xlabel("layer")
            for y, _ in REF_LINES:
                ax.axhline(y, color="0.6", lw=0.6, ls=":")
    lo, hi = sel["alpha_t"].min() - 0.03, sel["alpha_t"].max() + 0.03
    axes[0, 0].set_ylim(lo, hi)
    width_legend(axes[0, 0], widths, colors, loc="upper left", fontsize=7)
    fig.suptitle(f"{TASK_TITLE[task]}: update alignment per layer (final checkpoint, LR-sweep optimum)", fontsize=10)
    fig.tight_layout()
    save(fig, out / f"alignment_by_layer_{task}")


def fig_update_size(agg, task, out, colors, widths):
    sel = agg[(agg["task"] == task) & agg["is_best"] & agg["is_final"]]
    fig, axes = plt.subplots(len(SIZES), 2, figsize=(7.6, 1.9 * len(SIZES) + 0.6), sharex=True)
    for r, (col, lab) in enumerate(SIZES):
        for c, (arm, label) in enumerate(ARMS):
            ax = axes[r, c]
            errorbar_groups(ax, sel[sel["arm"] == arm], col, widths, colors, GROUPS, offset=0.12, log=True)
            ax.set_yscale("log")
            if r == 0:
                ax.set_title(label)
            if c == 0:
                ax.set_ylabel(lab, fontsize=8)
            if r == len(SIZES) - 1:
                ax.set_xticks(range(len(GROUPS)))
                ax.set_xticklabels([GROUP_LABEL[g] for g in GROUPS])
        lo = max(sel[col].replace(0, np.nan).min() * 0.7, 1e-6)
        hi = sel[col].max() * 1.4
        for c in range(2):
            axes[r, c].set_ylim(lo, hi)
    width_legend(axes[0, 0], widths, colors, loc="upper left")
    fig.suptitle(f"{TASK_TITLE[task]}: size of the GRPO update (final checkpoint, best lr)", fontsize=10)
    fig.tight_layout()
    save(fig, out / f"update_size_{task}")


def fig_alpha_data(agg, task, out, colors, widths):
    """alpha on the fixed gold batch (solid) vs on each checkpoint's own T=1 samples (dashed)."""
    sel = agg[(agg["task"] == task) & agg["is_best"] & agg["is_final"]]
    if (sel["data"] == "own").sum() == 0:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.7), sharey=True)
    ymin, ymax = sel["alpha_t"].min() - 0.03, sel["alpha_t"].max() + 0.03
    for ax, (arm, label) in zip(axes, ARMS):
        for w in widths:
            for data, ls in (("gold", "-"), ("own", "--")):
                s = sel[(sel["arm"] == arm) & (sel["hidden_size"] == w) & (sel["data"] == data)]
                s = s.set_index("group7").reindex(GROUPS)
                ax.plot(np.arange(len(GROUPS)), s["alpha_t"].values, color=colors[w], ls=ls, marker="o",
                        mfc=colors[w] if data == "gold" else "white", lw=1.0)
        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels([GROUP_LABEL[g] for g in GROUPS])
        ax.set_title(label)
        ax.set_ylim(ymin, ymax)
        ref_lines(ax, ymin, ymax)
    axes[0].set_ylabel(r"alignment exponent $\alpha$ of $\Delta W$")
    handles = [Line2D([], [], color=colors[w], marker="o", lw=1.0, label=f"width {w}") for w in widths]
    handles += [Line2D([], [], color="0.3", ls="-", marker="o", lw=1.0, label="gold text"),
                Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", lw=1.0, label="own samples")]
    axes[0].legend(handles=handles, frameon=False, fontsize=7, ncol=2)
    fig.suptitle(f"{TASK_TITLE[task]}: update alignment on gold text vs the model's own rollouts (final, best lr)",
                 fontsize=10)
    fig.tight_layout()
    save(fig, out / f"alignment_alpha_own_{task}")


def append_own_summary(agg, out, tasks, widths):
    lines = ["", "## alpha on the checkpoint's own T=1 samples vs the fixed gold batch (final checkpoint, best lr)", "",
             "Cells: gold -> own.", ""]
    for task in tasks:
        sel = agg[(agg["task"] == task) & agg["is_best"] & agg["is_final"]]
        if (sel["data"] == "own").sum() == 0:
            continue
        lines += [f"### {TASK_TITLE[task]}", "", "| arm | width | " + " | ".join(GROUPS) + " |", "|---|---|" + "---|" * len(GROUPS)]
        for arm, label in ARMS:
            for w in widths:
                s = sel[(sel["arm"] == arm) & (sel["hidden_size"] == w)]
                if (s["data"] == "own").sum() == 0:
                    continue
                cells = []
                for g in GROUPS:
                    a = s[(s["group7"] == g) & (s["data"] == "gold")]["alpha_t"]
                    b = s[(s["group7"] == g) & (s["data"] == "own")]["alpha_t"]
                    cells.append(f"{a.iloc[0]:.3f} -> {b.iloc[0]:.3f}" if len(a) and len(b) else "-")
                lines.append(f"| {label} | {w} | " + " | ".join(cells) + " |")
        lines.append("")
    with open(out / "summary.md", "a") as f:
        f.write("\n".join(lines))


def save(fig, stem):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{stem}.{ext}", dpi=220)
    plt.close(fig)


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def write_summary(agg, df, out, tasks, widths):
    lines = ["# GRPO update alignment (Shigida et al. 2026 / Everett et al. 2024 exponents)", "",
             "alpha = log_{d_in} [ rms(dW h_t) / (rms(dW) rms(h_t)) ] with dW = W_GRPO - W_SFT; 0.5 = unaligned "
             "(random-matrix scaling), 1 = fully aligned. omega: W_0 dh term; nu: dW dh term; A: alignment of the "
             "full current weight with its input (Everett's log alignment ratio). Group values are means over "
             "layers (MLP = gate/up/down); the +- is the std over layers. Fixed batch of task sequences, all "
             "non-pad positions pooled.", ""]
    for task in tasks:
        sel = agg[(agg["task"] == task) & agg["is_best"] & agg["is_final"]]
        if sel.empty:
            continue
        lines += [f"## {TASK_TITLE[task]} - final checkpoint at the LR-sweep optimum", ""]
        for col, lab in [("alpha_t", "alpha (dW h_t)"), ("alpha_0", "alpha_0 (dW h_0)"), ("omega", "omega"),
                         ("nu", "nu"), ("A_t", "A (full W_t h_t)"), ("A_0", "A_0 (SFT weight, SFT activations)")]:
            lines += [f"### {lab}", "", "| arm | width | lr | " + " | ".join(GROUPS) + " |",
                      "|---|---|---|" + "---|" * len(GROUPS)]
            for arm, label in ARMS:
                for w in widths:
                    s = sel[(sel["arm"] == arm) & (sel["hidden_size"] == w)]
                    if s.empty:
                        continue
                    lr = s["lr_log2"].iloc[0]
                    cells = []
                    for g in GROUPS:
                        r = s[s["group7"] == g]
                        if r.empty or not np.isfinite(r[col].iloc[0]):
                            cells.append("-")
                        else:
                            sd = r[col + "_sd"].iloc[0]
                            cells.append(f"{r[col].iloc[0]:.3f}" + (f" +- {sd:.3f}" if sd > 0 else ""))
                    lines.append(f"| {label} | {w} | 2^{lr:.0f} | " + " | ".join(cells) + " |")
            lines.append("")
        # update sizes
        lines += ["### update size (final checkpoint, best lr): rms(dW)/rms(W0) ; rms(dW h_t)/rms(W_t h_t) ; rms(dh)/rms(h0)", "",
                  "| arm | width | " + " | ".join(GROUPS) + " |", "|---|---|" + "---|" * len(GROUPS)]
        for arm, label in ARMS:
            for w in widths:
                s = sel[(sel["arm"] == arm) & (sel["hidden_size"] == w)]
                if s.empty:
                    continue
                cells = []
                for g in GROUPS:
                    r = s[s["group7"] == g]
                    cells.append("-" if r.empty else
                                 f"{r['rel_dW'].iloc[0]:.3f} ; {r['rel_out_change'].iloc[0]:.3f} ; {r['rel_in_change'].iloc[0]:.3f}")
                lines.append(f"| {label} | {w} | " + " | ".join(cells) + " |")
        lines.append("")
        # width slopes of alpha (per octave of width) and CP - SP gap
        lines += ["### width dependence of alpha at the best lr: slope per doubling of width; and Scaled - Standard gap", "",
                  "| group | " + " | ".join(f"{label} slope" for _, label in ARMS) + " | gap 512 | gap 1024 | gap 2048 |",
                  "|---|" + "---|" * (len(ARMS) + 3)]
        for g in GROUPS:
            cells = []
            for arm, _ in ARMS:
                s = sel[(sel["arm"] == arm) & (sel["group7"] == g)]
                cells.append(f"{slope(np.log2(s['hidden_size']), s['alpha_t']):+.3f}")
            for w in widths:
                a = sel[(sel["arm"] == "completep") & (sel["group7"] == g) & (sel["hidden_size"] == w)]["alpha_t"]
                b = sel[(sel["arm"] == "baseline") & (sel["group7"] == g) & (sel["hidden_size"] == w)]["alpha_t"]
                cells.append(f"{a.iloc[0] - b.iloc[0]:+.3f}" if len(a) and len(b) else "-")
            lines.append(f"| {g} | " + " | ".join(cells) + " |")
        lines.append("")
        # lr dependence
        fin = agg[(agg["task"] == task) & agg["is_final"]]
        if fin["lr"].nunique() > 1:
            lines += ["### lr dependence of alpha (final checkpoint): slope per octave of lr over the whole grid, "
                      "and alpha at the lowest / best / highest lr", "",
                      "| arm | width | group | slope/oct | lowest lr | best lr | highest lr | n lrs |", "|---|---|---|---|---|---|---|---|"]
            for arm, label in ARMS:
                for w in widths:
                    for g in GROUPS:
                        s = fin[(fin["arm"] == arm) & (fin["hidden_size"] == w) & (fin["group7"] == g)].sort_values("lr_log2")
                        if len(s) < 2:
                            continue
                        b = s[s["is_best"]]
                        lines.append(f"| {label} | {w} | {g} | {slope(s['lr_log2'], s['alpha_t']):+.3f} | "
                                     f"{s['alpha_t'].iloc[0]:.3f} (2^{s['lr_log2'].iloc[0]:.0f}) | "
                                     f"{(b['alpha_t'].iloc[0] if len(b) else float('nan')):.3f} | "
                                     f"{s['alpha_t'].iloc[-1]:.3f} (2^{s['lr_log2'].iloc[-1]:.0f}) | {len(s)} |")
            lines.append("")
        # width exponents at a FIXED lr: how the update and its effect on the layer output scale with width
        fixed = [("baseline", -14.0), ("completep", -13.0), ("completep", -14.0)]
        rows_out = []
        for arm, lr in fixed:
            label = dict(ARMS)[arm]
            for g in GROUPS:
                s = fin[(fin["arm"] == arm) & np.isclose(fin["lr_log2"], lr) & (fin["group7"] == g)].sort_values("hidden_size")
                if len(s) < 3:
                    continue
                x = np.log2(s["hidden_size"].values)
                ex = {c: slope(x, np.log2(s[c].clip(lower=1e-12))) for c in ("rms_dW", "eff_out_change", "rel_out_change", "rel_in_change")}
                rows_out.append(f"| {label} | 2^{lr:.0f} | {g} | {ex['rms_dW']:+.2f} | {ex['eff_out_change']:+.2f} | "
                                f"{ex['rel_out_change']:+.2f} | {(ex['rel_in_change'] if g != 'embed' else float('nan')):+.2f} | "
                                f"{s['alpha_t'].iloc[0]:.3f} -> {s['alpha_t'].iloc[-1]:.3f} |")
        if rows_out:
            lines += ["### width scaling at a FIXED GRPO lr (final checkpoint): exponent e in quantity ~ width^e, fit over 512/1024/2048", "",
                      "eff_out = rms(dW h_t) x forward multiplier (the update's effect on the layer output); rel_out = rms(dW h_t)/rms(W_t h_t); "
                      "rel_in = rms(dh)/rms(h_0) at the layer input. With alpha measured at ~0.55, CompleteP's lr ~ 1/width makes the "
                      "hidden-layer effect shrink like width^(alpha-1) ~ width^-0.45; SP (lr const) lets it grow.", "",
                      "| arm | lr | group | rms(dW) | eff_out | rel_out | rel_in | alpha 512 -> 2048 |", "|---|---|---|---|---|---|---|---|"] + rows_out + [""]
        # trajectory
        traj = agg[(agg["task"] == task) & agg["is_best"]]
        steps = sorted(traj["step"].unique())
        if len(steps) > 1:
            lines += ["### alpha along training (best lr): first saved checkpoint -> final, per group", "",
                      "| arm | width | " + " | ".join(GROUPS) + " |", "|---|---|" + "---|" * len(GROUPS)]
            for arm, label in ARMS:
                for w in widths:
                    s = traj[(traj["arm"] == arm) & (traj["hidden_size"] == w)]
                    if s.empty:
                        continue
                    cells = []
                    for g in GROUPS:
                        r = s[s["group7"] == g].sort_values("step")
                        cells.append("-" if r.empty else f"{r['alpha_t'].iloc[0]:.3f} -> {r['alpha_t'].iloc[-1]:.3f}")
                    lines.append(f"| {label} | {w} | " + " | ".join(cells) + " |")
            lines.append("")
    (out / "summary.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--tasks", nargs="+", default=list(TASK_TITLE))
    args = ap.parse_args()
    out = Path(args.results_dir)
    df = load_raw(out)
    agg = aggregate(df)
    agg.to_csv(out / "alignment_summary.csv", index=False)
    widths = sorted(df["hidden_size"].unique())
    colors = width_colors(widths)
    gold, gold_df = agg[agg["data"] == "gold"], df[df["data"] == "gold"]
    with plt.rc_context(PAPER_STYLE):
        for task in args.tasks:
            if (gold_df["task"] == task).sum() == 0:
                print(f"[plot] no rows for {task}")
                continue
            fig_alpha(gold, task, out, colors, widths)
            fig_exponents(gold, task, out, colors, widths)
            fig_vs_lr(gold, task, out, colors, widths)
            fig_vs_step(gold, task, out, colors, widths)
            fig_by_layer(gold_df, task, out, colors, widths)
            fig_update_size(gold, task, out, colors, widths)
            if (agg["data"] == "own").any():
                fig_alpha_data(agg, task, out, colors, widths)
    write_summary(gold, gold_df, out, args.tasks, widths)
    if (agg["data"] == "own").any():
        append_own_summary(agg, out, args.tasks, widths)
    print(f"[plot] wrote figures + summary.md to {out}")


if __name__ == "__main__":
    main()
