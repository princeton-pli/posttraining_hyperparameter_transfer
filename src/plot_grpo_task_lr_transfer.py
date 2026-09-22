#!/usr/bin/env python
"""GRPO learning-rate transfer curves, shared across post-training tasks.

For each task the sweep varies only the GRPO learning rate and the model width,
so the curves show whether the optimal GRPO lr transfers across width under
CompleteP versus standard parameterization.

Usage:
    python src/plot_grpo_task_lr_transfer.py                  # every task
    python src/plot_grpo_task_lr_transfer.py --task kodcode --task if
"""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"

# Late reward below this counts as a diverged run: plotted as an 'x' and never
# selected as the best lr.
COLLAPSE_THRESHOLD = 0.05

# Width 2048 (added 2026-09-17) ran the power-of-two grid 2^-17 .. 2^-11 on every
# task; 2^-17 and 2^-16 exist only at that width, so the 512/1024 lookups for
# them are reported as missing and skipped.
#
# The CompleteP width-2048 runs were re-based 2026-09-21 onto the eta0 = 1e-3
# pretrain (run names carry a 'pre1e-3' postfix) so that all three CompleteP
# widths share a pretrain base lr. The superseded lr3e-3_47k runs are excluded
# because that pretrain-lr mismatch confounded the width comparison. The
# baseline arm needs no re-basing: its three widths already share eta0 = 5e-4.
WIDTH_COLORS = {512: "tab:blue", 1024: "tab:orange", 2048: "tab:green"}
LR_LINESTYLES = ["-", "--", ":", "-.", (0, (3, 1, 1, 1, 1, 1)), (0, (5, 1))]

# Distinguishes reruns of the same sweep under a different setting (e.g. a
# longer schedule) from the original series.
SERIES_STYLES = [{"marker": "o", "linestyle": "-"},
                 {"marker": "s", "linestyle": (0, (4, 2))},
                 {"marker": "^", "linestyle": ":"}]

PARAM_LABELS = {"completep": "CompleteP", "baseline": "standard parameterization"}

TASKS = {
    "wikisql": {
        "title": "WikiSQL",
        "reward_label": "Eval reward (SQL exact match)",
        "output_dir": "results/grpo_wikisql_lr_transfer",
        # Both arms add a power-of-two refinement on top of the decade grid. The
        # CompleteP arm ran every power in 2^-15 .. 2^-11; the baseline arm ran
        # 2^-15, 2^-14, 2^-12, 2^-11 at 512/1024 (no 2^-13) but the full 2^-17 .. 2^-11
        # grid at 2048, hence the per-parameterization grid; missing runs are skipped.
        "lrs": ["0.00000762939453125", "0.0000152587890625", "1e-5", "0.000030517578125", "5e-5", "0.00006103515625", "1e-4",
                "0.0001220703125", "0.000244140625", "0.00048828125", "5e-4", "1e-3"],
        "lrs_by_param": {
            "baseline": ["0.00000762939453125", "0.0000152587890625", "1e-5", "0.000030517578125", "5e-5", "0.00006103515625",
                         "1e-4", "0.0001220703125", "0.000244140625", "0.00048828125", "5e-4", "1e-3"],
        },
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_wikisql_lr5e-4_512_depth8_lr{lr}"
                      "_ng8_wikisql_gen8_depth8_512_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_wikisql_lr5e-4_1024_depth8_lr{lr}"
                       "_ng8_wikisql_gen8_depth8_1024_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"
                       "_wikisql_lr5e-4_2048_depth8_lr{lr}"
                       "_ng8_wikisql_gen8_depth8_2048_pre1e-3_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_wikisql_lr5e-4_512_depth8_baseline_lr{lr}"
                      "_ng8_wikisql_gen8_depth8_512_baseline_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_wikisql_lr5e-4_1024_depth8_baseline_lr{lr}"
                       "_ng8_wikisql_gen8_depth8_1024_baseline_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"
                       "_wikisql_lr5e-4_2048_depth8_baseline_lr{lr}"
                       "_ng8_wikisql_gen8_depth8_2048_baseline_lr{lr}"),
            },
        },
    },
    # Two asymmetries to keep in mind when reading the comparison figure:
    # the CompleteP runs trained 3000 steps while the baseline runs trained
    # 5000, and the SFT checkpoints use per-width best finetune lrs (CompleteP
    # 3e-3 at both widths; baseline 1e-3 at 512 and 5e-4 at 1024). The per-width
    # argmax is unchanged if the baseline curves are truncated to step 2800, so
    # the transfer conclusion does not depend on the step mismatch.
    "gsm8k": {
        "title": "GSM8k-Aug",
        "reward_label": "Eval reward (answer exact match)",
        "output_dir": "results/grpo_gsm8k_aug_lr_transfer",
        # Decade grid plus the power-of-two refinement (2^-15 .. 2^-9) run at both
        # parameterizations.
        "lrs": ["0.00000762939453125", "0.0000152587890625", "1e-5", "2.5e-5", "0.000030517578125", "5e-5", "0.00006103515625", "7.5e-5",
                "1e-4", "0.0001220703125", "0.000244140625", "0.00048828125",
                "0.0009765625", "0.001953125"],
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_GSM8k-Aug_lr3e-3_512_depth8_3000steps_lr3e-3_lr{lr}"
                      "_ng8_gsm8k_aug_gen8_depth8_512_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_GSM8k-Aug_lr3e-3_1024_depth8_3000steps_lr3e-3_lr{lr}"
                       "_ng8_gsm8k_aug_gen8_depth8_1024_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"
                       "_GSM8k-Aug_lr3e-3_2048_depth8_3000steps_lr3e-3_lr{lr}"
                       "_ng8_gsm8k_aug_gen8_depth8_2048_pre1e-3_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_GSM8k-Aug_lr1e-3_512_depth8_baseline_lr1e-3_lr{lr}"
                      "_ng8_gsm8k_aug_gen8_depth8_512_baseline_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_GSM8k-Aug_lr5e-4_1024_depth8_baseline_lr{lr}"
                       "_ng8_gsm8k_aug_gen8_depth8_1024_baseline_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"
                       "_GSM8k-Aug_lr5e-4_2048_depth8_baseline_lr{lr}"
                       "_ng8_gsm8k_aug_gen8_depth8_2048_baseline_lr{lr}"),
            },
        },
    },
    # The baseline width-1024 GRPO runs start from the SFT lr3e-4 checkpoint
    # while the other three combinations start from SFT lr1e-3, following each
    # model's own best finetune lr.
    "kodcode": {
        "title": "KodCode",
        "reward_label": "Eval reward (unit-test pass rate)",
        "output_dir": "results/grpo_kodcode_lr_transfer",
        # Decade grid plus the power-of-two refinement (2^-15 .. 2^-9) run at both
        # parameterizations.
        "lrs": ["0.00000762939453125", "0.0000152587890625", "1e-5", "0.000030517578125", "5e-5", "0.00006103515625", "1e-4",
                "0.0001220703125", "0.000244140625", "0.00048828125", "5e-4",
                "0.0009765625", "0.001953125"],
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8_lr{lr}"
                      "_ng8_kodcode_sft_512_depth8_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_KodCode-Light-RL-10K_lr1e-3_kodcode_1024_depth8_lr{lr}"
                       "_ng8_kodcode_sft_1024_depth8_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"
                       "_KodCode-Light-RL-10K_lr1e-3_kodcode_2048_depth8_lr{lr}"
                       "_ng8_kodcode_sft_2048_depth8_pre1e-3_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8_baseline_lr{lr}"
                      "_ng8_kodcode_sft_512_depth8_baseline_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_KodCode-Light-RL-10K_lr3e-4_kodcode_1024_depth8_baseline_lr{lr}"
                       "_ng8_kodcode_sft_1024_depth8_baseline_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"
                       "_KodCode-Light-RL-10K_lr5e-4_kodcode_2048_depth8_baseline_lr{lr}"
                       "_ng8_kodcode_sft_2048_depth8_baseline_lr{lr}"),
            },
        },
    },
    # The 1500-step series reruns the two best lrs on a longer schedule. It is a
    # separate series rather than extra points on the 1000-step curve: the
    # cosine_with_min_lr schedule is stretched over max_steps, so these are
    # fresh runs that decay more slowly, not continuations.
    "if": {
        "title": "instruction following",
        "reward_label": "Eval reward (constraints satisfied)",
        "output_dir": "results/grpo_if_lr_transfer",
        # The 1000-step series carries a power-of-two refinement (2^-15 .. 2^-10)
        # on top of the decade grid, at both parameterizations; the 1500-step
        # series only reran the two best decade lrs.
        "lrs": ["0.00000762939453125", "0.0000152587890625", "1e-5", "0.000030517578125", "5e-5", "0.00006103515625", "1e-4",
                "0.0001220703125", "0.000244140625", "0.00048828125", "5e-4",
                "0.0009765625"],
        "lrs_by_series": {"1500 steps": ["5e-5", "1e-4"]},
        "runs": {
            "completep": {
                512: {
                    "1000 steps": ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                                   "_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_lr{lr}"
                                   "_ng8_if_sft_512_depth8_lr{lr}"),
                    "1500 steps": ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                                   "_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_lr{lr}"
                                   "_ng8_if_sft_512_depth8_lr{lr}_1500steps"),
                },
                1024: {
                    "1000 steps": ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                                   "_IF_multi_constraints_upto5_SFT_lr5e-4_if_1024_depth8_lr{lr}"
                                   "_ng8_if_sft_1024_depth8_lr{lr}"),
                    "1500 steps": ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                                   "_IF_multi_constraints_upto5_SFT_lr5e-4_if_1024_depth8_lr{lr}"
                                   "_ng8_if_sft_1024_depth8_lr{lr}_1500steps"),
                },
                2048: {
                    "1000 steps": ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"
                                   "_IF_multi_constraints_upto5_SFT_lr5e-4_if_2048_depth8_lr{lr}"
                                   "_ng8_if_sft_2048_depth8_pre1e-3_lr{lr}"),
                },
            },
            "baseline": {
                512: {
                    "1000 steps": ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                                   "_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_baseline_lr{lr}"
                                   "_ng8_if_sft_512_depth8_baseline_lr{lr}"),
                    "1500 steps": ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                                   "_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_baseline_lr{lr}"
                                   "_ng8_if_sft_512_depth8_baseline_lr{lr}_1500steps"),
                },
                1024: {
                    "1000 steps": ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                                   "_IF_multi_constraints_upto5_SFT_lr5e-4_if_1024_depth8_baseline_lr{lr}"
                                   "_ng8_if_sft_1024_depth8_baseline_lr{lr}"),
                    "1500 steps": ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                                   "_IF_multi_constraints_upto5_SFT_lr5e-4_if_1024_depth8_baseline_lr{lr}"
                                   "_ng8_if_sft_1024_depth8_baseline_lr{lr}_1500steps"),
                },
                2048: {
                    "1000 steps": ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"
                                   "_IF_multi_constraints_upto5_SFT_lr5e-4_if_2048_depth8_baseline_lr{lr}"
                                   "_ng8_if_sft_2048_depth8_baseline_lr{lr}"),
                },
            },
        },
    },
    # Both arms start from their own best SFT lr (CompleteP 3e-3, baseline 1e-3)
    # after 5000 SFT steps, and GRPO runs 500 steps at ng8. The grid is the pure
    # power-of-two refinement 2^-15 .. 2^-11 with no decade points.
    "numina": {
        "title": "NuminaMath-CoT",
        "reward_label": "Eval reward (boxed answer match)",
        "output_dir": "results/grpo_numina_lr_transfer",
        "lrs": ["0.00000762939453125", "0.0000152587890625", "0.000030517578125", "0.00006103515625", "0.0001220703125",
                "0.000244140625", "0.00048828125"],
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_NuminaMath-CoT_lr3e-3_512_depth8_5000steps_lr3e-3_lr{lr}"
                      "_ng8_numina_512_depth8_500steps_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_NuminaMath-CoT_lr3e-3_1024_depth8_5000steps_lr3e-3_lr{lr}"
                       "_ng8_numina_1024_depth8_500steps_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"
                       "_NuminaMath-CoT_lr3e-3_2048_depth8_5000steps_lr3e-3_lr{lr}"
                       "_ng8_numina_2048_depth8_500steps_pre1e-3_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_NuminaMath-CoT_lr1e-3_512_depth8_baseline_5000steps_lr1e-3_lr{lr}"
                      "_ng8_numina_512_depth8_baseline_500steps_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_NuminaMath-CoT_lr1e-3_1024_depth8_baseline_5000steps_lr1e-3_lr{lr}"
                       "_ng8_numina_1024_depth8_baseline_500steps_lr{lr}"),
                2048: ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"
                       "_NuminaMath-CoT_lr5e-4_2048_depth8_baseline_5000steps_lr5e-4_lr{lr}"
                       "_ng8_numina_2048_depth8_baseline_500steps_lr{lr}"),
            },
        },
    },
}


def find_trainer_state(run_dir):
    """Return the trainer_state.json with the longest log history under run_dir."""
    best, best_len = None, -1
    for path in run_dir.rglob("trainer_state.json"):
        try:
            history = json.loads(path.read_text()).get("log_history", [])
        except (OSError, json.JSONDecodeError):
            continue
        if len(history) > best_len:
            best, best_len = path, len(history)
    return best


def load_reward_curve(run_name):
    run_dir = OUTPUTS / run_name
    if not run_dir.is_dir():
        return None
    state = find_trainer_state(run_dir)
    if state is None:
        return None
    history = json.loads(state.read_text())["log_history"]
    curve = [(e["step"], e["eval_reward"]) for e in history if "eval_reward" in e]
    if not curve:
        return None
    curve.sort()
    rewards = [r for _, r in curve]
    late = rewards[-2:]
    best_step, best_reward = max(curve, key=lambda sr: sr[1])
    return {
        "steps": [s for s, _ in curve],
        "rewards": rewards,
        "late_eval_reward": sum(late) / len(late),
        "final_eval_reward": rewards[-1],
        "best_eval_reward": best_reward,
        "best_step": best_step,
        "n_evals": len(curve),
    }


def series_templates(entry):
    """A width entry is either one template or a {series label: template} map."""
    if isinstance(entry, str):
        return {"": entry}
    return entry


def resolve_lrs(task, parameterization, series):
    if series in task.get("lrs_by_series", {}):
        return task["lrs_by_series"][series]
    return task.get("lrs_by_param", {}).get(parameterization, task["lrs"])


def load_sweep(task, parameterization):
    records = []
    for width, entry in task["runs"][parameterization].items():
        for series, template in series_templates(entry).items():
            for lr in resolve_lrs(task, parameterization, series):
                run_name = template.format(lr=lr)
                curve = load_reward_curve(run_name)
                if curve is None:
                    print(f"[skip] no eval_reward yet for {run_name}")
                    continue
                records.append({
                    "parameterization": parameterization,
                    "hidden_size": width,
                    "series": series,
                    "grpo_lr": lr,
                    "lr_value": float(lr),
                    "run": run_name,
                    **curve,
                })
    return records


def group_keys(records):
    """(width, series) groups in a stable order: width ascending, series as configured."""
    seen = []
    for width in sorted({r["hidden_size"] for r in records}):
        for r in records:
            key = (width, r["series"])
            if r["hidden_size"] == width and key not in seen:
                seen.append(key)
    return seen


def best_record(records):
    healthy = [r for r in records if r["late_eval_reward"] >= COLLAPSE_THRESHOLD]
    if not healthy:
        return None
    return max(healthy, key=lambda r: r["late_eval_reward"])


def draw_transfer_curve(task, parameterization, records, out_path):
    fig, (ax_lr, ax_step) = plt.subplots(1, 2, figsize=(13, 4.5))
    groups = group_keys(records)
    series_order = list(dict.fromkeys(s for _, s in groups))

    for width, series in groups:
        rows = sorted((r for r in records
                       if r["hidden_size"] == width and r["series"] == series),
                      key=lambda r: r["lr_value"])
        color = WIDTH_COLORS.get(width)
        style = SERIES_STYLES[series_order.index(series) % len(SERIES_STYLES)]
        suffix = f" ({series})" if series else ""
        ax_lr.plot([r["lr_value"] for r in rows],
                   [r["late_eval_reward"] for r in rows],
                   marker=style["marker"], linestyle=style["linestyle"], color=color,
                   label=f"hidden size {width}{suffix}")

        collapsed = [r for r in rows if r["late_eval_reward"] < COLLAPSE_THRESHOLD]
        if collapsed:
            ax_lr.scatter([r["lr_value"] for r in collapsed],
                          [r["late_eval_reward"] for r in collapsed],
                          marker="x", s=90, color=color, zorder=5)

        best = best_record(rows)
        if best is not None:
            ax_lr.scatter([best["lr_value"]], [best["late_eval_reward"]],
                          s=190, facecolors="none", edgecolors=color, linewidths=2, zorder=4)

        for i, r in enumerate(rows):
            ax_step.plot(r["steps"], r["rewards"],
                         linestyle=LR_LINESTYLES[i % len(LR_LINESTYLES)], marker=".",
                         color=color, alpha=1.0 if series == series_order[0] else 0.55,
                         label=f"width {width}{suffix}, lr {r['grpo_lr']}")

    ax_lr.set_xscale("log")
    ax_lr.set_xlabel("GRPO learning rate")
    ax_lr.set_ylabel(f"{task['reward_label']}, mean of last 2 evals")
    ax_lr.set_title("Late eval reward vs GRPO LR")
    ax_lr.grid(alpha=0.3)
    ax_lr.legend()

    ax_step.set_xlabel("GRPO step")
    ax_step.set_ylabel(task["reward_label"])
    ax_step.set_title("Eval reward during GRPO")
    ax_step.grid(alpha=0.3)
    ax_step.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, 0.5),
                   borderaxespad=0, frameon=False)

    shown = list(dict.fromkeys(r["series"] for r in records if r["series"]))
    scope = f", {'/'.join(shown)}" if len(shown) == 1 else ""
    fig.suptitle(f"GRPO LR transfer: {task['title']} (depth 8, {PARAM_LABELS[parameterization]}{scope})"
                 "  —  circled = best LR per model size, x = collapsed run")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


def draw_comparison(task, by_param, out_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    styles = {"completep": "-", "baseline": "--"}

    for parameterization, records in by_param.items():
        groups = group_keys(records)
        series_order = list(dict.fromkeys(s for _, s in groups))
        for width, series in groups:
            rows = sorted((r for r in records
                           if r["hidden_size"] == width and r["series"] == series),
                          key=lambda r: r["lr_value"])
            color = WIDTH_COLORS.get(width)
            suffix = f" ({series})" if series else ""
            ax.plot([r["lr_value"] for r in rows],
                    [r["late_eval_reward"] for r in rows],
                    marker=SERIES_STYLES[series_order.index(series) % len(SERIES_STYLES)]["marker"],
                    color=color, linestyle=styles[parameterization],
                    alpha=1.0 if series == series_order[0] else 0.55,
                    label=f"{PARAM_LABELS[parameterization]}, width {width}{suffix}")

            collapsed = [r for r in rows if r["late_eval_reward"] < COLLAPSE_THRESHOLD]
            if collapsed:
                ax.scatter([r["lr_value"] for r in collapsed],
                           [r["late_eval_reward"] for r in collapsed],
                           marker="x", s=90, color=color, zorder=5)

            best = best_record(rows)
            if best is not None:
                ax.scatter([best["lr_value"]], [best["late_eval_reward"]],
                           s=190, facecolors="none", edgecolors=color, linewidths=2, zorder=4)

    ax.set_xscale("log")
    ax.set_xlabel("GRPO learning rate")
    ax.set_ylabel(f"{task['reward_label']}, mean of last 2 evals")
    shown = list(dict.fromkeys(r["series"] for rs in by_param.values() for r in rs if r["series"]))
    scope = f" — {shown[0]}" if len(shown) == 1 else ""
    ax.set_title(f"GRPO LR transfer: {task['title']} (depth 8){scope}\n"
                 "CompleteP vs standard parameterization (x = collapsed run)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def write_summary(by_param, out_path):
    columns = ["parameterization", "hidden_size", "series", "grpo_lr", "late_eval_reward",
               "final_eval_reward", "best_eval_reward", "best_step", "collapsed",
               "n_evals", "run"]
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for records in by_param.values():
            for r in sorted(records, key=lambda r: (r["hidden_size"], r["series"], r["lr_value"])):
                writer.writerow({**r,
                                 "collapsed": r["late_eval_reward"] < COLLAPSE_THRESHOLD})
    print(f"saved {out_path}")


def plot_task(name, series=None):
    task = TASKS[name]
    print(f"=== {name}" + (f" [series: {', '.join(series)}]" if series else ""))
    out_dir = REPO_ROOT / task["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_" + "_".join(s.replace(" ", "") for s in series) if series else ""

    by_param = {}
    for parameterization in ("completep", "baseline"):
        records = load_sweep(task, parameterization)
        if series:
            records = [r for r in records if r["series"] in series]
        if not records:
            print(f"[warn] no runs found for {name}/{parameterization}")
            continue
        by_param[parameterization] = records
        draw_transfer_curve(task, parameterization, records,
                            out_dir / f"lr_transfer_{parameterization}{suffix}.png")

    if len(by_param) == 2:
        draw_comparison(task, by_param, out_dir / f"lr_transfer_comparison{suffix}.png")
    write_summary(by_param, out_dir / f"summary{suffix}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="task to plot (repeatable); defaults to all")
    parser.add_argument("--series", action="append",
                        help="restrict to these series labels (repeatable); "
                             "output files get a matching suffix")
    args = parser.parse_args()
    for name in args.task or sorted(TASKS):
        plot_task(name, series=args.series)


if __name__ == "__main__":
    main()
