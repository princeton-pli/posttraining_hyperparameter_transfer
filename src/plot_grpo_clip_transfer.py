#!/usr/bin/env python
"""GRPO clipping-coefficient (epsilon) transfer curves across model width.

Companion to plot_grpo_task_lr_transfer.py.  The clip sweeps
(scripts/gen_grpo_clip_sweep.py -> scripts/config/sweep_params_grpo_<task>_clip[_baseline].yaml)
fix the GRPO learning rate at the per-width optimum of the LR sweep and vary only
epsilon, the symmetric PPO/GRPO clip, at num_iterations = 4 (with the LR
sweeps' num_iterations = 1 the policy ratio is identically 1 and the clip never
fires; iterations 2-4 on each generation batch are 1-3 updates off-policy).  The curves show whether the best epsilon transfers across width under
CompleteP versus standard parameterization; the clip-fraction figure shows
whether the policy-ratio distribution itself is width-invariant, which is the
mechanism such a transfer would rest on.

Outputs per task (results/grpo_<task>_clip_transfer/):
  clip_transfer_<param>.png     late eval reward vs epsilon per width + eval curves
  clip_transfer_comparison.png  CompleteP vs standard parameterization
  clip_fraction.png             fraction of clipped tokens vs epsilon, and
                                peak-normalised reward curves
  summary.csv                   one row per run

Usage:
    python src/plot_grpo_clip_transfer.py                 # every task
    python src/plot_grpo_clip_transfer.py --task gsm8k
    python src/plot_grpo_clip_transfer.py --outputs-dir /other/outputs   # e.g. a test tree
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_grpo_task_lr_transfer import (  # noqa: E402
    COLLAPSE_THRESHOLD, PARAM_LABELS, REPO_ROOT, WIDTH_COLORS, find_trainer_state,
)

OUTPUTS = REPO_ROOT / "outputs"
PARAMS = ("completep", "baseline")
PARAM_STYLES = {"completep": "-", "baseline": "--"}
PARAM_MARKERS = {"completep": "o", "baseline": "s"}
EPS_LINESTYLES = ["-", "--", ":", "-.", (0, (3, 1, 1, 1, 1, 1)), (0, (5, 1)), (0, (1, 1)), (0, (3, 3))]

# Sweep settings, shared by every task (see scripts/gen_grpo_clip_sweep.py). The submitted grid
# is every other octave, 2^-6 / 2^-4 / 2^-2 / 2^0; EPS lists the full power-of-two superset so a
# later refinement run (e.g. 2^-3) is picked up automatically, and missing runs are skipped.
MU = 4
EPS = ["0.0078125", "0.015625", "0.03125", "0.0625", "0.125", "0.25", "0.5", "1.0"]   # 2^-7 .. 2^0
NAN = float("nan")

TASKS = {
    "gsm8k": {
        "title": "GSM8k-Aug",
        "reward_label": "Eval reward (answer exact match)",
        "output_dir": "results/grpo_gsm8k_aug_clip_transfer",
        # Fixed per-width GRPO lr = argmax of the LR sweep on the shared power-of-two grid.
        "lr": {"completep": {512: "0.00006103515625", 1024: "0.00006103515625", 2048: "0.0001220703125"},
               "baseline": {512: "0.00006103515625", 1024: "0.00006103515625", 2048: "0.000030517578125"}},
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_GSM8k-Aug_lr3e-3_512_depth8_3000steps_lr3e-3_lr{lr}"
                      "_ng8_gsm8k_aug_gen8_depth8_512_mu{mu}_eps{eps}_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_GSM8k-Aug_lr3e-3_1024_depth8_3000steps_lr3e-3_lr{lr}"
                       "_ng8_gsm8k_aug_gen8_depth8_1024_mu{mu}_eps{eps}_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"
                       "_GSM8k-Aug_lr3e-3_2048_depth8_3000steps_lr3e-3_lr{lr}"
                       "_ng8_gsm8k_aug_gen8_depth8_2048_pre1e-3_mu{mu}_eps{eps}_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_GSM8k-Aug_lr1e-3_512_depth8_baseline_lr1e-3_lr{lr}"
                      "_ng8_gsm8k_aug_gen8_depth8_512_baseline_mu{mu}_eps{eps}_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_GSM8k-Aug_lr5e-4_1024_depth8_baseline_lr{lr}"
                       "_ng8_gsm8k_aug_gen8_depth8_1024_baseline_mu{mu}_eps{eps}_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"
                       "_GSM8k-Aug_lr5e-4_2048_depth8_baseline_lr{lr}"
                       "_ng8_gsm8k_aug_gen8_depth8_2048_baseline_mu{mu}_eps{eps}_lr{lr}"),
            },
        },
    },
    "numina": {
        "title": "NuminaMath-CoT",
        "reward_label": "Eval reward (boxed answer match)",
        "output_dir": "results/grpo_numina_clip_transfer",
        # A width's lr may be a {series label: lr} map: the first entry is the main series (the
        # LR-sweep optimum, used for the transfer analysis); the others are controls plotted alongside.
        # numina 2048 CompleteP: the LR-sweep optimum 2^-12 doubles the step vs 512/1024 (2^-13), so a
        # matched-lr control sweep was added (sweep_params_grpo_numina_clip_2048_lr2pow-13.yaml).
        "lr": {"completep": {512: "0.0001220703125", 1024: "0.0001220703125",
                             2048: {"": "0.000244140625", "lr 2^-13 (matched)": "0.0001220703125"}},
               "baseline": {512: "0.00006103515625", 1024: "0.00006103515625", 2048: "0.00006103515625"}},
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_NuminaMath-CoT_lr3e-3_512_depth8_5000steps_lr3e-3_lr{lr}"
                      "_ng8_numina_512_depth8_500steps_mu{mu}_eps{eps}_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_NuminaMath-CoT_lr3e-3_1024_depth8_5000steps_lr3e-3_lr{lr}"
                       "_ng8_numina_1024_depth8_500steps_mu{mu}_eps{eps}_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"
                       "_NuminaMath-CoT_lr3e-3_2048_depth8_5000steps_lr3e-3_lr{lr}"
                       "_ng8_numina_2048_depth8_500steps_pre1e-3_mu{mu}_eps{eps}_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_NuminaMath-CoT_lr1e-3_512_depth8_baseline_5000steps_lr1e-3_lr{lr}"
                      "_ng8_numina_512_depth8_baseline_500steps_mu{mu}_eps{eps}_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_NuminaMath-CoT_lr1e-3_1024_depth8_baseline_5000steps_lr1e-3_lr{lr}"
                       "_ng8_numina_1024_depth8_baseline_500steps_mu{mu}_eps{eps}_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"
                       "_NuminaMath-CoT_lr5e-4_2048_depth8_baseline_5000steps_lr5e-4_lr{lr}"
                       "_ng8_numina_2048_depth8_baseline_500steps_mu{mu}_eps{eps}_lr{lr}"),
            },
        },
    },
    # kodcode / wikisql / if (added 2026-10-19): the CompleteP arm uses ONE lr at all widths (the 512
    # LR-sweep optimum if it equals the 1024 one, else the 1024 optimum -> 2^-13 for all three tasks);
    # the baseline arm keeps its per-width optimum. 2048 CompleteP is the pre1e-3 chain.
    "kodcode": {
        "title": "KodCode",
        "reward_label": "Eval reward (unit-test pass rate)",
        "output_dir": "results/grpo_kodcode_clip_transfer",
        "lr": {"completep": {512: "0.0001220703125", 1024: "0.0001220703125", 2048: "0.0001220703125"},
               "baseline": {512: "0.0001220703125", 1024: "0.00006103515625", 2048: "0.00006103515625"}},
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8_lr{lr}"
                      "_ng8_kodcode_sft_512_depth8_mu{mu}_eps{eps}_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_KodCode-Light-RL-10K_lr1e-3_kodcode_1024_depth8_lr{lr}"
                       "_ng8_kodcode_sft_1024_depth8_mu{mu}_eps{eps}_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"
                       "_KodCode-Light-RL-10K_lr1e-3_kodcode_2048_depth8_lr{lr}"
                       "_ng8_kodcode_sft_2048_depth8_pre1e-3_mu{mu}_eps{eps}_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8_baseline_lr{lr}"
                      "_ng8_kodcode_sft_512_depth8_baseline_mu{mu}_eps{eps}_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_KodCode-Light-RL-10K_lr3e-4_kodcode_1024_depth8_baseline_lr{lr}"
                       "_ng8_kodcode_sft_1024_depth8_baseline_mu{mu}_eps{eps}_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"
                       "_KodCode-Light-RL-10K_lr5e-4_kodcode_2048_depth8_baseline_lr{lr}"
                       "_ng8_kodcode_sft_2048_depth8_baseline_mu{mu}_eps{eps}_lr{lr}"),
            },
        },
    },
    "wikisql": {
        "title": "WikiSQL",
        "reward_label": "Eval reward (SQL exact match)",
        "output_dir": "results/grpo_wikisql_clip_transfer",
        "lr": {"completep": {512: "0.0001220703125", 1024: "0.0001220703125", 2048: "0.0001220703125"},
               "baseline": {512: "0.00006103515625", 1024: "0.00006103515625", 2048: "0.000030517578125"}},
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_wikisql_lr5e-4_512_depth8_lr{lr}"
                      "_ng8_wikisql_gen8_depth8_512_mu{mu}_eps{eps}_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_wikisql_lr5e-4_1024_depth8_lr{lr}"
                       "_ng8_wikisql_gen8_depth8_1024_mu{mu}_eps{eps}_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"
                       "_wikisql_lr5e-4_2048_depth8_lr{lr}"
                       "_ng8_wikisql_gen8_depth8_2048_pre1e-3_mu{mu}_eps{eps}_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_wikisql_lr5e-4_512_depth8_baseline_lr{lr}"
                      "_ng8_wikisql_gen8_depth8_512_baseline_mu{mu}_eps{eps}_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_wikisql_lr5e-4_1024_depth8_baseline_lr{lr}"
                       "_ng8_wikisql_gen8_depth8_1024_baseline_mu{mu}_eps{eps}_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"
                       "_wikisql_lr5e-4_2048_depth8_baseline_lr{lr}"
                       "_ng8_wikisql_gen8_depth8_2048_baseline_mu{mu}_eps{eps}_lr{lr}"),
            },
        },
    },
    "if": {
        "title": "instruction following",
        "reward_label": "Eval reward (constraints satisfied)",
        "output_dir": "results/grpo_if_clip_transfer",
        "lr": {"completep": {512: "0.0001220703125", 1024: "0.0001220703125", 2048: "0.0001220703125"},
               "baseline": {512: "0.00006103515625", 1024: "0.0001220703125", 2048: "0.00006103515625"}},
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_lr{lr}"
                      "_ng8_if_sft_512_depth8_mu{mu}_eps{eps}_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_IF_multi_constraints_upto5_SFT_lr5e-4_if_1024_depth8_lr{lr}"
                       "_ng8_if_sft_1024_depth8_mu{mu}_eps{eps}_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"
                       "_IF_multi_constraints_upto5_SFT_lr5e-4_if_2048_depth8_lr{lr}"
                       "_ng8_if_sft_2048_depth8_pre1e-3_mu{mu}_eps{eps}_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_baseline_lr{lr}"
                      "_ng8_if_sft_512_depth8_baseline_mu{mu}_eps{eps}_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_IF_multi_constraints_upto5_SFT_lr5e-4_if_1024_depth8_baseline_lr{lr}"
                       "_ng8_if_sft_1024_depth8_baseline_mu{mu}_eps{eps}_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"
                       "_IF_multi_constraints_upto5_SFT_lr5e-4_if_2048_depth8_baseline_lr{lr}"
                       "_ng8_if_sft_2048_depth8_baseline_mu{mu}_eps{eps}_lr{lr}"),
            },
        },
    },
}


def lr_series(task, parameterization, width):
    """[(series label, lr)] for a width; the main series has label ''."""
    entry = task["lr"][parameterization][width]
    return list(entry.items()) if isinstance(entry, dict) else [("", entry)]


def main_lr(task, parameterization, width):
    return lr_series(task, parameterization, width)[0][1]


def run_name(task, parameterization, width, eps, mu=MU, lr=None):
    return task["runs"][parameterization][width].format(
        lr=lr if lr is not None else main_lr(task, parameterization, width), eps=eps, mu=mu)


def eps_label(eps):
    k = math.log2(float(eps))
    return f"2^{round(k)}" if abs(k - round(k)) < 1e-9 else f"{float(eps):g}"


def _mean(values):
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(values) / len(values) if values else NAN


def _late_mean(rows, key, n):
    return _mean([r.get(key) for r in rows[-n:]])


def load_run(name, outputs_dir=OUTPUTS):
    """Eval-reward curve plus the train-side clip diagnostics of one run.

    Clip metrics are what TRL logs per logging window: the mean over every
    optimizer step in the window of the fraction of tokens whose ratio left
    the trust region (clip_ratio/region_mean) and the one-sided means
    (low = ratio < 1 - eps with negative advantage, high = ratio > 1 + eps with
    positive advantage).  The first of the MU iterations on each generation
    batch is exactly on-policy (ratio 1, nothing clipped), so the logged value
    is about (MU - 1)/MU of the mean clipped fraction over the MU - 1 off-policy
    iterations; the *_offpolicy fields rescale by MU/(MU - 1) under that
    assumption (an earlier version multiplied by MU, i.e. reported the sum over
    the off-policy iterations, which exceeds 100% on long-completion tasks).
    """
    run_dir = Path(outputs_dir) / name
    if not run_dir.is_dir():
        return None
    state = find_trainer_state(run_dir)
    if state is None:
        return None
    history = json.loads(state.read_text())["log_history"]
    evals = sorted((e for e in history if "eval_reward" in e), key=lambda e: e["step"])
    # Every training log entry (has 'loss', no eval_ keys). With logging_steps > 1 each entry
    # averages a window of optimizer steps and carries both reward and clip metrics; with
    # logging_steps = 1 the off-policy steps carry clip metrics but no 'reward' key.
    trains_all = sorted((e for e in history if "loss" in e and not any(k.startswith("eval_") for k in e)),
                        key=lambda e: e["step"])
    trains = [e for e in trains_all if "reward" in e]
    if not evals:
        return None
    rewards = [e["eval_reward"] for e in evals]
    best = max(evals, key=lambda e: e["eval_reward"])
    n_eval = None
    if "eval_runtime" in evals[0] and "eval_samples_per_second" in evals[0]:
        n_eval = round(evals[0]["eval_runtime"] * evals[0]["eval_samples_per_second"])
    clip_region = _mean([t.get("clip_ratio/region_mean") for t in trains_all])
    clip_low = _mean([t.get("clip_ratio/low_mean") for t in trains_all])
    clip_high = _mean([t.get("clip_ratio/high_mean") for t in trains_all])
    return {
        "steps": [e["step"] for e in evals],
        "rewards": rewards,
        "late_eval_reward": _late_mean(evals, "eval_reward", 2),
        "final_eval_reward": rewards[-1],
        "best_eval_reward": best["eval_reward"],
        "best_step": best["step"],
        "first_eval_reward": rewards[0],
        "n_evals": len(evals),
        "last_step": evals[-1]["step"],
        "n_eval_prompts": n_eval,
        "late_eval_len": _late_mean(evals, "eval_completions/mean_length", 2),
        "late_eval_entropy": _late_mean(evals, "eval_entropy", 2),
        "n_train_logs": len(trains_all),
        "clip_region_mean": clip_region,
        "clip_low_mean": clip_low,
        "clip_high_mean": clip_high,
        "clip_region_offpolicy": clip_region * MU / (MU - 1),
        "clip_low_offpolicy": clip_low * MU / (MU - 1),
        "clip_high_offpolicy": clip_high * MU / (MU - 1),
        "late_clip_region_mean": _late_mean(trains_all, "clip_ratio/region_mean", 3),
        "late_train_reward": _late_mean(trains, "reward", 3),
        "late_train_entropy": _late_mean(trains, "entropy", 3),
        "late_train_len": _late_mean(trains, "completions/mean_length", 3),
        "grad_norm_mean": _mean([t.get("grad_norm") for t in trains_all]),
    }


def load_sweep(task, parameterization, outputs_dir=OUTPUTS, eps_grid=EPS):
    records = []
    for width in task["runs"][parameterization]:
        for series, lr in lr_series(task, parameterization, width):
            for eps in eps_grid:
                name = run_name(task, parameterization, width, eps, lr=lr)
                metrics = load_run(name, outputs_dir)
                if metrics is None:
                    print(f"[skip] no eval_reward yet for {name}")
                    continue
                records.append({
                    "parameterization": parameterization,
                    "hidden_size": width,
                    "series": series,
                    "grpo_lr": lr,
                    "epsilon": eps,
                    "eps_value": float(eps),
                    "eps_label": eps_label(eps),
                    "log2_eps": math.log2(float(eps)),
                    "run": name,
                    **metrics,
                })
    return records


def best_record(rows):
    healthy = [r for r in rows if r["late_eval_reward"] >= COLLAPSE_THRESHOLD]
    return max(healthy, key=lambda r: r["late_eval_reward"]) if healthy else None


def by_width(records):
    """Main-series rows per width (series ''), the input of the transfer analysis."""
    main = [r for r in records if not r.get("series")]
    return {w: sorted((r for r in main if r["hidden_size"] == w), key=lambda r: r["eps_value"])
            for w in sorted({r["hidden_size"] for r in main})}


def by_group(records):
    """All rows per (width, series), main series first within a width."""
    keys = sorted({(r["hidden_size"], r.get("series", "")) for r in records})
    return {k: sorted((r for r in records if (r["hidden_size"], r.get("series", "")) == k),
                      key=lambda r: r["eps_value"]) for k in keys}


def group_label(width, series):
    return f"width {width}" + (f" ({series})" if series else "")


def group_style(series):
    """Controls (non-main series) are drawn thinner and semi-transparent."""
    return {} if not series else {"alpha": 0.6, "linewidth": 1.2}


def _eps_axis(ax, eps_grid=EPS):
    ax.set_xscale("log", base=2)
    vals = [float(e) for e in eps_grid]
    ax.set_xticks(vals)
    ax.set_xticklabels([eps_label(e) for e in eps_grid])
    ax.set_xlabel("GRPO clip coefficient epsilon (= epsilon_high)")


def _plot_curve(ax, rows, color, linestyle, marker, label, circle_best=True):
    ax.plot([r["eps_value"] for r in rows], [r["late_eval_reward"] for r in rows],
            marker=marker, linestyle=linestyle, color=color, label=label)
    collapsed = [r for r in rows if r["late_eval_reward"] < COLLAPSE_THRESHOLD]
    if collapsed:
        ax.scatter([r["eps_value"] for r in collapsed], [r["late_eval_reward"] for r in collapsed],
                   marker="x", s=90, color=color, zorder=5)
    best = best_record(rows)
    if circle_best and best is not None:
        ax.scatter([best["eps_value"]], [best["late_eval_reward"]],
                   s=190, facecolors="none", edgecolors=color, linewidths=2, zorder=4)


def draw_transfer_curve(task, parameterization, records, out_path):
    fig, (ax_eps, ax_step) = plt.subplots(1, 2, figsize=(13, 4.5))
    for (width, series), rows in by_group(records).items():
        color = WIDTH_COLORS.get(width)
        _plot_curve(ax_eps, rows, color, "-" if not series else ":", "o" if not series else "^",
                    f"hidden size {width} (lr {rows[0]['grpo_lr']}{', ' + series if series else ''})")
        for i, r in enumerate(rows):
            ax_step.plot(r["steps"], r["rewards"], linestyle=EPS_LINESTYLES[i % len(EPS_LINESTYLES)],
                         marker=".", color=color, **group_style(series),
                         label=f"{group_label(width, series)}, eps {r['eps_label']}")
    _eps_axis(ax_eps)
    ax_eps.set_ylabel(f"{task['reward_label']}, mean of last 2 evals")
    ax_eps.set_title("Late eval reward vs clip coefficient")
    ax_eps.grid(alpha=0.3)
    ax_eps.legend()
    ax_step.set_xlabel("GRPO step")
    ax_step.set_ylabel(task["reward_label"])
    ax_step.set_title("Eval reward during GRPO")
    ax_step.grid(alpha=0.3)
    ax_step.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, 0.5),
                   borderaxespad=0, frameon=False)
    fig.suptitle(f"GRPO clip-coefficient transfer: {task['title']} (depth 8, {PARAM_LABELS[parameterization]}, "
                 f"mu={MU}, lr fixed at the per-width LR optimum)  —  circled = best eps per model size, "
                 "x = collapsed run")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


def draw_comparison(task, by_param, out_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for parameterization, records in by_param.items():
        for (width, series), rows in by_group(records).items():
            _plot_curve(ax, rows, WIDTH_COLORS.get(width), PARAM_STYLES[parameterization] if not series else ":",
                        PARAM_MARKERS[parameterization] if not series else "^",
                        f"{PARAM_LABELS[parameterization]}, {group_label(width, series)}")
    _eps_axis(ax)
    ax.set_ylabel(f"{task['reward_label']}, mean of last 2 evals")
    ax.set_title(f"GRPO clip-coefficient transfer: {task['title']} (depth 8, mu={MU})\n"
                 "CompleteP vs standard parameterization (x = collapsed run)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def draw_clip_fraction(task, by_param, out_path):
    """Left: fraction of tokens clipped on the off-policy iteration vs epsilon; right:
    reward curves normalised by their per-width peak, so transfer reads off directly."""
    fig, (ax_clip, ax_norm) = plt.subplots(1, 2, figsize=(13, 4.5))
    for parameterization, records in by_param.items():
        for (width, series), rows in by_group(records).items():
            color = WIDTH_COLORS.get(width)
            label = f"{PARAM_LABELS[parameterization]}, {group_label(width, series)}"
            ls = PARAM_STYLES[parameterization] if not series else ":"
            mk = PARAM_MARKERS[parameterization] if not series else "^"
            ax_clip.plot([r["eps_value"] for r in rows], [r["clip_region_offpolicy"] for r in rows],
                         marker=mk, linestyle=ls, color=color, label=label, **group_style(series))
            best = best_record(rows)
            if best is not None:
                ax_norm.plot([r["eps_value"] for r in rows],
                             [r["late_eval_reward"] / best["late_eval_reward"] for r in rows],
                             marker=mk, linestyle=ls, color=color, label=label, **group_style(series))
    _eps_axis(ax_clip)
    ax_clip.set_yscale("log")
    ax_clip.set_ylabel("clipped-token fraction (off-policy iteration)")
    ax_clip.set_title(f"How often the clip binds  ({MU}/{MU - 1} x logged clip_ratio/region_mean = mean over off-policy iterations)")
    ax_clip.grid(alpha=0.3, which="both")
    ax_clip.legend(fontsize=8)
    _eps_axis(ax_norm)
    ax_norm.set_ylabel("late eval reward / per-width peak")
    ax_norm.set_title("Peak-normalised reward vs clip coefficient")
    ax_norm.grid(alpha=0.3)
    ax_norm.legend(fontsize=8)
    fig.suptitle(f"{task['title']}: clip activity and normalised transfer curves (mu={MU})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


SUMMARY_COLUMNS = ["parameterization", "hidden_size", "series", "grpo_lr", "epsilon", "eps_label", "late_eval_reward",
                   "final_eval_reward", "best_eval_reward", "best_step", "first_eval_reward", "collapsed",
                   "n_evals", "last_step", "n_eval_prompts", "clip_region_mean", "clip_low_mean",
                   "clip_high_mean", "clip_region_offpolicy", "late_clip_region_mean", "late_train_reward",
                   "late_train_entropy", "late_train_len", "late_eval_len", "late_eval_entropy",
                   "grad_norm_mean", "n_train_logs", "run"]


def write_summary(by_param, out_path):
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for records in by_param.values():
            for r in sorted(records, key=lambda r: (r["hidden_size"], r.get("series", ""), r["eps_value"])):
                writer.writerow({**r, "collapsed": r["late_eval_reward"] < COLLAPSE_THRESHOLD})
    print(f"saved {out_path}")


def plot_task(name, outputs_dir=OUTPUTS, results_root=REPO_ROOT):
    task = TASKS[name]
    print(f"=== {name}")
    out_dir = Path(results_root) / task["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    by_param = {}
    for parameterization in PARAMS:
        records = load_sweep(task, parameterization, outputs_dir)
        if not records:
            print(f"[warn] no runs found for {name}/{parameterization}")
            continue
        by_param[parameterization] = records
        draw_transfer_curve(task, parameterization, records, out_dir / f"clip_transfer_{parameterization}.png")
    if not by_param:
        return by_param
    if len(by_param) == 2:
        draw_comparison(task, by_param, out_dir / "clip_transfer_comparison.png")
    draw_clip_fraction(task, by_param, out_dir / "clip_fraction.png")
    write_summary(by_param, out_dir / "summary.csv")
    return by_param


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="task to plot (repeatable); defaults to all")
    parser.add_argument("--outputs-dir", default=str(OUTPUTS), help="directory holding the run dirs")
    parser.add_argument("--results-root", default=str(REPO_ROOT),
                        help="root under which results/grpo_<task>_clip_transfer/ is written")
    args = parser.parse_args()
    for name in args.task or sorted(TASKS):
        plot_task(name, Path(args.outputs_dir), Path(args.results_root))


if __name__ == "__main__":
    main()
