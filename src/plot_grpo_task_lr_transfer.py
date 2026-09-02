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

WIDTH_COLORS = {512: "tab:blue", 1024: "tab:orange"}
LR_LINESTYLES = ["-", "--", ":", "-.", (0, (3, 1, 1, 1, 1, 1)), (0, (5, 1))]

PARAM_LABELS = {"completep": "CompleteP", "baseline": "standard parameterization"}

TASKS = {
    "wikisql": {
        "title": "WikiSQL",
        "reward_label": "Eval reward (SQL exact match)",
        "output_dir": "results/grpo_wikisql_lr_transfer",
        "lrs": ["1e-5", "5e-5", "1e-4", "5e-4", "1e-3"],
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_wikisql_lr5e-4_512_depth8_lr{lr}"
                      "_ng8_wikisql_gen8_depth8_512_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_wikisql_lr5e-4_1024_depth8_lr{lr}"
                       "_ng8_wikisql_gen8_depth8_1024_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_wikisql_lr5e-4_512_depth8_baseline_lr{lr}"
                      "_ng8_wikisql_gen8_depth8_512_baseline_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_wikisql_lr5e-4_1024_depth8_baseline_lr{lr}"
                       "_ng8_wikisql_gen8_depth8_1024_baseline_lr{lr}"),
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
        "lrs": ["1e-5", "2.5e-5", "5e-5", "7.5e-5", "1e-4"],
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_GSM8k-Aug_lr3e-3_512_depth8_3000steps_lr3e-3_lr{lr}"
                      "_ng8_gsm8k_aug_gen8_depth8_512_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_GSM8k-Aug_lr3e-3_1024_depth8_3000steps_lr3e-3_lr{lr}"
                       "_ng8_gsm8k_aug_gen8_depth8_1024_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_GSM8k-Aug_lr1e-3_512_depth8_baseline_lr1e-3_lr{lr}"
                      "_ng8_gsm8k_aug_gen8_depth8_512_baseline_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_GSM8k-Aug_lr5e-4_1024_depth8_baseline_lr{lr}"
                       "_ng8_gsm8k_aug_gen8_depth8_1024_baseline_lr{lr}"),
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
        "lrs": ["1e-5", "5e-5", "1e-4", "5e-4"],
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8_lr{lr}"
                      "_ng8_kodcode_sft_512_depth8_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_KodCode-Light-RL-10K_lr1e-3_kodcode_1024_depth8_lr{lr}"
                       "_ng8_kodcode_sft_1024_depth8_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8_baseline_lr{lr}"
                      "_ng8_kodcode_sft_512_depth8_baseline_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_KodCode-Light-RL-10K_lr3e-4_kodcode_1024_depth8_baseline_lr{lr}"
                       "_ng8_kodcode_sft_1024_depth8_baseline_lr{lr}"),
            },
        },
    },
    "if": {
        "title": "instruction following",
        "reward_label": "Eval reward (constraints satisfied)",
        "output_dir": "results/grpo_if_lr_transfer",
        "lrs": ["1e-5", "5e-5", "1e-4", "5e-4"],
        "runs": {
            "completep": {
                512: ("grpo_finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3"
                      "_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_lr{lr}"
                      "_ng8_if_sft_512_depth8_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3"
                       "_IF_multi_constraints_upto5_SFT_lr5e-4_if_1024_depth8_lr{lr}"
                       "_ng8_if_sft_1024_depth8_lr{lr}"),
            },
            "baseline": {
                512: ("grpo_finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4"
                      "_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_baseline_lr{lr}"
                      "_ng8_if_sft_512_depth8_baseline_lr{lr}"),
                1024: ("grpo_finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4"
                       "_IF_multi_constraints_upto5_SFT_lr5e-4_if_1024_depth8_baseline_lr{lr}"
                       "_ng8_if_sft_1024_depth8_baseline_lr{lr}"),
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


def load_sweep(task, parameterization):
    records = []
    for width, template in task["runs"][parameterization].items():
        for lr in task["lrs"]:
            run_name = template.format(lr=lr)
            curve = load_reward_curve(run_name)
            if curve is None:
                print(f"[skip] no eval_reward yet for {run_name}")
                continue
            records.append({
                "parameterization": parameterization,
                "hidden_size": width,
                "grpo_lr": lr,
                "lr_value": float(lr),
                "run": run_name,
                **curve,
            })
    return records


def best_record(records):
    healthy = [r for r in records if r["late_eval_reward"] >= COLLAPSE_THRESHOLD]
    if not healthy:
        return None
    return max(healthy, key=lambda r: r["late_eval_reward"])


def draw_transfer_curve(task, parameterization, records, out_path):
    fig, (ax_lr, ax_step) = plt.subplots(1, 2, figsize=(12, 4.5))
    widths = sorted({r["hidden_size"] for r in records})

    for width in widths:
        rows = sorted((r for r in records if r["hidden_size"] == width),
                      key=lambda r: r["lr_value"])
        color = WIDTH_COLORS.get(width)
        ax_lr.plot([r["lr_value"] for r in rows],
                   [r["late_eval_reward"] for r in rows],
                   marker="o", color=color, label=f"hidden size {width}")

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
                         color=color, label=f"width {width}, lr {r['grpo_lr']}")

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
    ax_step.legend(fontsize=7)

    fig.suptitle(f"GRPO LR transfer: {task['title']} (depth 8, {PARAM_LABELS[parameterization]})"
                 "  —  circled = best LR per model size, x = collapsed run")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def draw_comparison(task, by_param, out_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    styles = {"completep": "-", "baseline": "--"}

    for parameterization, records in by_param.items():
        for width in sorted({r["hidden_size"] for r in records}):
            rows = sorted((r for r in records if r["hidden_size"] == width),
                          key=lambda r: r["lr_value"])
            color = WIDTH_COLORS.get(width)
            ax.plot([r["lr_value"] for r in rows],
                    [r["late_eval_reward"] for r in rows],
                    marker="o", color=color, linestyle=styles[parameterization],
                    label=f"{PARAM_LABELS[parameterization]}, width {width}")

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
    ax.set_title(f"GRPO LR transfer: {task['title']} (depth 8)\n"
                 "CompleteP vs standard parameterization (x = collapsed run)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def write_summary(by_param, out_path):
    columns = ["parameterization", "hidden_size", "grpo_lr", "late_eval_reward",
               "final_eval_reward", "best_eval_reward", "best_step", "collapsed",
               "n_evals", "run"]
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for records in by_param.values():
            for r in sorted(records, key=lambda r: (r["hidden_size"], r["lr_value"])):
                writer.writerow({**r,
                                 "collapsed": r["late_eval_reward"] < COLLAPSE_THRESHOLD})
    print(f"saved {out_path}")


def plot_task(name):
    task = TASKS[name]
    print(f"=== {name}")
    out_dir = REPO_ROOT / task["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    by_param = {}
    for parameterization in ("completep", "baseline"):
        records = load_sweep(task, parameterization)
        if not records:
            print(f"[warn] no runs found for {name}/{parameterization}")
            continue
        by_param[parameterization] = records
        draw_transfer_curve(task, parameterization, records,
                            out_dir / f"lr_transfer_{parameterization}.png")

    if len(by_param) == 2:
        draw_comparison(task, by_param, out_dir / "lr_transfer_comparison.png")
    write_summary(by_param, out_dir / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="task to plot (repeatable); defaults to all")
    args = parser.parse_args()
    for name in args.task or sorted(TASKS):
        plot_task(name)


if __name__ == "__main__":
    main()
