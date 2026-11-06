#!/usr/bin/env python
"""Summarise results/gsm8k_logit_probe/logit_stats.csv (from probe_gsm8k_logits.py).

Writes summary.md (per-width tables: stage x arm) and logit_probe.png (one panel per
statistic, x = training stage, one line per width, CompleteP solid / baseline dashed)
for the gold-completion and own-sample conditions.

Usage:
    python src/plot_gsm8k_logit_probe.py
    python src/plot_gsm8k_logit_probe.py --dir results/gsm8k_logit_probe
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPO / "results" / "gsm8k_logit_probe"
WIDTH_COLORS = {512: "tab:blue", 1024: "tab:orange", 2048: "tab:green"}
ARM_STYLE = {"completep": "-", "baseline": "--"}
ARM_LABEL = {"completep": "CompleteP", "baseline": "baseline (SP)"}
# x-axis order; GRPO stages are keyed (stage, step) and placed after SFT
STAGE_ORDER = ["pretrain", "sft", "grpo_mu1", "grpo_mu4_eps2^-4", "grpo_mu4_eps1"]
STATS = [("max_z", "max logit"), ("std_z", "logit std over vocab"), ("zscore_max", "(max - mean) / std"),
         ("range_z", "max - min logit"), ("top1_p", "top-1 prob"), ("entropy", "softmax entropy (nats)"),
         ("margin12", "top-1 minus top-2"), ("hidden_rms_completion", "final hidden RMS (lm_head input)"),
         ("head_w_rms", "lm_head weight RMS"), ("nll", "NLL of next token")]


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if k not in ("arm", "stage", "condition", "path") else v
            except ValueError:
                pass
        r["hidden_size"] = int(r["hidden_size"])
        r["step"] = int(r["step"])
    return rows


def stage_key(r):
    """Position of a row on the stage axis: pretrain, sft, then each GRPO stage's checkpoints
    in step order, sharing one slot per stage with sub-offsets for the steps."""
    return (STAGE_ORDER.index(r["stage"]), r["step"])


def slots(rows):
    keys = sorted({stage_key(r) for r in rows})
    return {k: i for i, k in enumerate(keys)}, keys


def label(k):
    s, step = k
    name = STAGE_ORDER[s]
    return name if step == 0 or name in ("pretrain", "sft") else f"{name}\n@{step}"


def make_figure(rows, condition, out_path):
    sub = [r for r in rows if r["condition"] == condition]
    if not sub:
        return
    pos, keys = slots(sub)
    ncol = 5
    nrow = math.ceil(len(STATS) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)
    for ax, (stat, title) in zip(axes.flat, STATS):
        for width in sorted({r["hidden_size"] for r in sub}):
            for arm in ("completep", "baseline"):
                pts = sorted((r for r in sub if r["hidden_size"] == width and r["arm"] == arm), key=stage_key)
                if not pts or stat not in pts[0]:
                    continue
                ax.plot([pos[stage_key(r)] for r in pts], [r[stat] for r in pts], marker="o", ms=3.5,
                        color=WIDTH_COLORS[width], linestyle=ARM_STYLE[arm],
                        label=f"{ARM_LABEL[arm]} {width}")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([label(k) for k in keys], fontsize=6, rotation=60, ha="right")
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(STATS):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6.5)
    fig.suptitle(f"GSM8k pre-softmax logits along the training chain — condition: {condition} "
                 "(CompleteP solid, baseline dashed; GRPO lr = per-width LR optimum)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def md_table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def write_summary(rows, out_path):
    lines = ["# GSM8k pre-softmax logit probe", ""]
    lines.append("Logits = lm_head output as the softmax sees them (CompleteP includes its base_width/width "
                 "multiplier). Statistics are means over scored positions; 'gold' = teacher-forced on the "
                 "GSM8k-Aug test prompt + gold `cot #### answer`, 'own' = the model's own T=1 samples. "
                 "Columns: max logit, logit std over the vocabulary, z-score of the max, top-1 prob, "
                 "softmax entropy, final hidden RMS (lm_head input), lm_head weight RMS, forward scale.")
    lines.append("")
    for cond in ("gold_completion", "own_sample_T1", "prompt"):
        sub = [r for r in rows if r["condition"] == cond]
        if not sub:
            continue
        lines.append(f"## condition: {cond}")
        lines.append("")
        for width in sorted({r["hidden_size"] for r in sub}):
            body = []
            for r in sorted((r for r in sub if r["hidden_size"] == width), key=lambda r: (stage_key(r), r["arm"])):
                body.append([f"{r['stage']}@{r['step']}" if r["step"] else r["stage"], ARM_LABEL[r["arm"]],
                             f"{r['max_z']:.2f}", f"{r['std_z']:.2f}", f"{r['zscore_max']:.1f}",
                             f"{r['range_z']:.1f}", f"{r['top1_p']:.3f}", f"{r['entropy']:.3f}",
                             f"{r['margin12']:.2f}", f"{r['nll']:.3f}", f"{r['hidden_rms_completion']:.2f}",
                             f"{r['head_w_rms']:.4f}", f"{r['forward_scale']:.3g}"]
                            + ([f"{r['gen_len_mean']:.0f}"] if cond == "own_sample_T1" and r.get("gen_len_mean") not in (None, "") else []))
            header = ["stage", "arm", "max z", "std z", "zscore max", "range", "top-1 p", "entropy", "margin",
                      "NLL", "hidden RMS", "head W RMS", "scale"] + (["gen len"] if cond == "own_sample_T1" else [])
            lines.append(f"### width {width}")
            lines.append("")
            lines.append(md_table(header, body))
            lines.append("")
    out_path.write_text("\n".join(lines) + "\n")
    print(f"saved {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    args = ap.parse_args()
    d = Path(args.dir)
    rows = load(d / "logit_stats.csv")
    write_summary(rows, d / "summary.md")
    for cond in ("gold_completion", "own_sample_T1"):
        make_figure(rows, cond, d / f"logit_probe_{cond}.png")


if __name__ == "__main__":
    main()
