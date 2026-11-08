#!/usr/bin/env python
"""Generate the GRPO clipping-coefficient (epsilon) width-transfer sweeps.

Question: does the optimal PPO/GRPO clipping coefficient epsilon transfer across
model width under CompleteP, and does it under standard parameterization
(baseline)?  Companion to the learning-rate transfer sweeps
(sweep_params_grpo_<task>[_baseline|_pre1e-3].yaml, plotted by
src/plot_grpo_task_lr_transfer.py).

Design
  * tasks gsm8k_aug, numina, kodcode, wikisql, if; widths 512 / 1024 / 2048 at depth 8; both arms.
  * every run reuses the SFT checkpoint and every other setting of the matching
    GRPO learning-rate sweep block (steps, batch geometry, eval cadence, prompt
    template, caches, wall clock), and fixes the learning rate at that sweep's
    optimum: argmax of the late eval reward on the power-of-two grid shared by
    all widths (results/grpo_all_tasks/best_lr.csv, column best_lr_shared_grid;
    identical to results/grpo_all_tasks/task_transfer/sweep_metrics.csv).  The
    width-2048 CompleteP arm is the eta0 = 1e-3 pretrain chain ("pre1e-3"),
    the one the LR-transfer analysis uses.
    For kodcode / wikisql / if (added 2026-10-19) the CompleteP arm uses ONE lr at all widths:
    the 512 optimum if it is also the 1024 optimum, otherwise the 1024 optimum (the numina
    matched-lr control showed the per-width LR-sweep value at 2048, found at mu = 1, is the
    wrong lr at mu = 4). The baseline arm keeps its per-width optimum.
  * the only swept variable is epsilon (symmetric: epsilon_high is left unset
    so TRL uses epsilon for both sides), on every other octave of 2^-6 .. 2^0.
  * num_iterations (mu) = 4.  The LR sweeps ran mu = 1 without vLLM, where
    TRL sets old_per_token_logps = per_token_logps.detach(): the policy ratio
    is identically 1 and the clip never fires (clip_ratio/region_mean == 0 in
    every existing trainer_state.json).  With mu = 4 the 2nd-4th optimizer
    steps on each generation batch are 1-3 updates off-policy, which is where
    epsilon acts (mu = 2 clipped 11-13% of tokens at eps 2^-7 and <0.5% at
    eps 1.0 in a smoke test; mu = 4 makes the clip bind harder).  max_steps
    counts optimizer steps, so a mu = 4 run sees a quarter as many generation
    batches as the LR sweep it mirrors, and the best LR was found at mu = 1
    (not re-tuned here).
  * run names (hence output dirs) carry "_mu<mu>_eps<eps>" before the trailing
    "_lr<lr>", so they can never collide with the LR-sweep directories, and a
    later sweep at another mu coexists.

The YAMLs are consumed unchanged by scripts/submit_grpo.sh; run_grpo.sh already
forwards epsilon and num_iterations.  Learning rates and epsilons are emitted as
quoted strings so yaml.safe_load + str() cannot turn them into scientific
notation (same convention as the LR sweeps).

Usage:
    python scripts/gen_grpo_clip_sweep.py                # write 4 yamls + preflight checks
    python scripts/gen_grpo_clip_sweep.py --dry-run      # print, write nothing
    python scripts/gen_grpo_clip_sweep.py --list-runs    # one run name per line
    python scripts/gen_grpo_clip_sweep.py --task numina --arm baseline
    python scripts/gen_grpo_clip_sweep.py --submit       # also sbatch each yaml via submit_grpo.sh
    python scripts/gen_grpo_clip_sweep.py --task numina --arm completep --widths 2048 \
        --lr-override numina:completep:2048=0.0001220703125 --suffix _2048_lr2pow-13   # matched-lr control
    python scripts/gen_grpo_clip_sweep.py --task numina --eps 0.03125 --suffix _eps2pow-5 --tag-suffix ""  # extra eps point
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO, "scripts", "config")
BEST_LR_CSV = os.path.join(REPO, "results", "grpo_all_tasks", "best_lr.csv")

TASKS = ("gsm8k_aug", "numina", "kodcode", "wikisql", "if")
ARMS = ("completep", "baseline")
WIDTHS = (512, 1024, 2048)
NUM_ITERATIONS = 4
# Every other octave of 2^-6 .. 2^0 (0.015625, 0.0625, 0.25, 1.0): wide enough to span "clip binds
# on most moving tokens" to "effectively unclipped" (eps >= 1 disables the lower clip), coarse
# enough to keep the sweep to 4 x 3 widths x 2 arms = 24 runs per task. repr() of an exact power
# of two is an exact decimal.
EPS_GRID = [repr(2.0 ** k) for k in range(-6, 1, 2)]

# Best GRPO lr per (task, arm, width): argmax late eval reward on the shared
# power-of-two grid (best_lr.csv: best_lr_shared_grid; sweep_metrics.csv: best_lr).
# Checked against best_lr.csv at generation time when that file exists.
BEST_LR = {
    ("gsm8k_aug", "completep", 512): "0.00006103515625",    # 2^-14
    ("gsm8k_aug", "completep", 1024): "0.00006103515625",   # 2^-14
    ("gsm8k_aug", "completep", 2048): "0.0001220703125",    # 2^-13
    ("gsm8k_aug", "baseline", 512): "0.00006103515625",     # 2^-14
    ("gsm8k_aug", "baseline", 1024): "0.00006103515625",    # 2^-14
    ("gsm8k_aug", "baseline", 2048): "0.000030517578125",   # 2^-15
    ("numina", "completep", 512): "0.0001220703125",        # 2^-13
    ("numina", "completep", 1024): "0.0001220703125",       # 2^-13
    ("numina", "completep", 2048): "0.000244140625",        # 2^-12
    ("numina", "baseline", 512): "0.00006103515625",        # 2^-14
    ("numina", "baseline", 1024): "0.00006103515625",       # 2^-14
    ("numina", "baseline", 2048): "0.00006103515625",       # 2^-14
    # kodcode / wikisql / if: CompleteP shared lr (512 optimum if == 1024 optimum, else 1024 optimum);
    # baseline per-width shared-grid optimum.
    ("kodcode", "completep", 512): "0.0001220703125",       # 2^-13 (512 = 1024 = 2^-13)
    ("kodcode", "completep", 1024): "0.0001220703125",      # 2^-13
    ("kodcode", "completep", 2048): "0.0001220703125",      # 2^-13 (LR-sweep optimum there was 2^-12)
    ("kodcode", "baseline", 512): "0.0001220703125",        # 2^-13
    ("kodcode", "baseline", 1024): "0.00006103515625",      # 2^-14
    ("kodcode", "baseline", 2048): "0.00006103515625",      # 2^-14
    ("wikisql", "completep", 512): "0.0001220703125",       # 2^-13 (512 = 1024 = 2^-13)
    ("wikisql", "completep", 1024): "0.0001220703125",      # 2^-13
    ("wikisql", "completep", 2048): "0.0001220703125",      # 2^-13 (= LR-sweep optimum)
    ("wikisql", "baseline", 512): "0.00006103515625",       # 2^-14
    ("wikisql", "baseline", 1024): "0.00006103515625",      # 2^-14
    ("wikisql", "baseline", 2048): "0.000030517578125",     # 2^-15
    ("if", "completep", 512): "0.0001220703125",            # 2^-13 (512 optimum 2^-14 != 1024 optimum 2^-13 -> 1024's)
    ("if", "completep", 1024): "0.0001220703125",           # 2^-13
    ("if", "completep", 2048): "0.0001220703125",           # 2^-13 (= LR-sweep optimum)
    ("if", "baseline", 512): "0.00006103515625",            # 2^-14
    ("if", "baseline", 1024): "0.0001220703125",            # 2^-13
    ("if", "baseline", 2048): "0.00006103515625",           # 2^-14
}
# How the CompleteP lr was chosen per task: "per_width" = the LR-sweep optimum at each width
# (gsm8k_aug, numina); "shared" = one lr for all widths by the 512/1024 rule above.
CP_LR_RULE = {"gsm8k_aug": "per_width", "numina": "per_width", "kodcode": "shared", "wikisql": "shared", "if": "shared"}

# SFT checkpoints, exactly as in the LR-sweep yamls (2048 CompleteP = pre1e-3 chain).
_CP = {512: "pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3",
       1024: "pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3",
       2048: "pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"}
_SP = {512: "pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4",
       1024: "pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4",
       2048: "pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"}
SFT = {
    ("gsm8k_aug", "completep", 512): f"outputs/finetune_{_CP[512]}_GSM8k-Aug_lr3e-3_512_depth8_3000steps_lr3e-3",
    ("gsm8k_aug", "completep", 1024): f"outputs/finetune_{_CP[1024]}_GSM8k-Aug_lr3e-3_1024_depth8_3000steps_lr3e-3",
    ("gsm8k_aug", "completep", 2048): f"outputs/finetune_{_CP[2048]}_GSM8k-Aug_lr3e-3_2048_depth8_3000steps_lr3e-3",
    ("gsm8k_aug", "baseline", 512): f"outputs/finetune_{_SP[512]}_GSM8k-Aug_lr1e-3_512_depth8_baseline_lr1e-3",
    ("gsm8k_aug", "baseline", 1024): f"outputs/finetune_{_SP[1024]}_GSM8k-Aug_lr5e-4_1024_depth8_baseline",
    ("gsm8k_aug", "baseline", 2048): f"outputs/finetune_{_SP[2048]}_GSM8k-Aug_lr5e-4_2048_depth8_baseline",
    ("numina", "completep", 512): f"outputs/finetune_{_CP[512]}_NuminaMath-CoT_lr3e-3_512_depth8_5000steps_lr3e-3",
    ("numina", "completep", 1024): f"outputs/finetune_{_CP[1024]}_NuminaMath-CoT_lr3e-3_1024_depth8_5000steps_lr3e-3",
    ("numina", "completep", 2048): f"outputs/finetune_{_CP[2048]}_NuminaMath-CoT_lr3e-3_2048_depth8_5000steps_lr3e-3",
    ("numina", "baseline", 512): f"outputs/finetune_{_SP[512]}_NuminaMath-CoT_lr1e-3_512_depth8_baseline_5000steps_lr1e-3",
    ("numina", "baseline", 1024): f"outputs/finetune_{_SP[1024]}_NuminaMath-CoT_lr1e-3_1024_depth8_baseline_5000steps_lr1e-3",
    ("numina", "baseline", 2048): f"outputs/finetune_{_SP[2048]}_NuminaMath-CoT_lr5e-4_2048_depth8_baseline_5000steps_lr5e-4",
    ("kodcode", "completep", 512): f"outputs/finetune_{_CP[512]}_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8",
    ("kodcode", "completep", 1024): f"outputs/finetune_{_CP[1024]}_KodCode-Light-RL-10K_lr1e-3_kodcode_1024_depth8",
    ("kodcode", "completep", 2048): f"outputs/finetune_{_CP[2048]}_KodCode-Light-RL-10K_lr1e-3_kodcode_2048_depth8",
    ("kodcode", "baseline", 512): f"outputs/finetune_{_SP[512]}_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8_baseline",
    ("kodcode", "baseline", 1024): f"outputs/finetune_{_SP[1024]}_KodCode-Light-RL-10K_lr3e-4_kodcode_1024_depth8_baseline",
    ("kodcode", "baseline", 2048): f"outputs/finetune_{_SP[2048]}_KodCode-Light-RL-10K_lr5e-4_kodcode_2048_depth8_baseline",
    ("wikisql", "completep", 512): f"outputs/finetune_{_CP[512]}_wikisql_lr5e-4_512_depth8",
    ("wikisql", "completep", 1024): f"outputs/finetune_{_CP[1024]}_wikisql_lr5e-4_1024_depth8",
    ("wikisql", "completep", 2048): f"outputs/finetune_{_CP[2048]}_wikisql_lr5e-4_2048_depth8",
    ("wikisql", "baseline", 512): f"outputs/finetune_{_SP[512]}_wikisql_lr5e-4_512_depth8_baseline",
    ("wikisql", "baseline", 1024): f"outputs/finetune_{_SP[1024]}_wikisql_lr5e-4_1024_depth8_baseline",
    ("wikisql", "baseline", 2048): f"outputs/finetune_{_SP[2048]}_wikisql_lr5e-4_2048_depth8_baseline",
    ("if", "completep", 512): f"outputs/finetune_{_CP[512]}_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8",
    ("if", "completep", 1024): f"outputs/finetune_{_CP[1024]}_IF_multi_constraints_upto5_SFT_lr5e-4_if_1024_depth8",
    ("if", "completep", 2048): f"outputs/finetune_{_CP[2048]}_IF_multi_constraints_upto5_SFT_lr5e-4_if_2048_depth8",
    ("if", "baseline", 512): f"outputs/finetune_{_SP[512]}_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_baseline",
    ("if", "baseline", 1024): f"outputs/finetune_{_SP[1024]}_IF_multi_constraints_upto5_SFT_lr5e-4_if_1024_depth8_baseline",
    ("if", "baseline", 2048): f"outputs/finetune_{_SP[2048]}_IF_multi_constraints_upto5_SFT_lr5e-4_if_2048_depth8_baseline",
}

TASK_INFO = {
    "gsm8k_aug": {
        "title": "GSM8k-Aug (zen-E/GSM8k-Aug)",
        "yaml": "sweep_params_grpo_gsm8k_aug_clip{arm}.yaml",
        "lr_sweep_yaml": {"completep": "sweep_params_grpo_gsm8k_aug.yaml (512/1024) and "
                                       "sweep_params_grpo_gsm8k_aug_pre1e-3.yaml (2048)",
                          "baseline": "sweep_params_grpo_gsm8k_aug_baseline.yaml"},
        # CompleteP trained 3000 GRPO steps, baseline 5000, as in the LR sweeps.
        "max_steps": {"completep": 3000, "baseline": 5000},
        "per_device_train_batch_size": {512: 2, 1024: 2, 2048: 2},
        "project_name": {"completep": "posttraining-grpo-gsm8k", "baseline": "posttraining-grpo-gsm8k-baseline"},
        "paths": ["/home/ydong/data/gsm8k-aug/train", "/home/ydong/data/gsm8k-aug/test",
                  "/home/ydong/data/gsm8k-aug_grpo_train_tokenized", "/home/ydong/data/gsm8k-aug_grpo_eval_tokenized"],
    },
    "numina": {
        "title": "NuminaMath-CoT (AI-MO/NuminaMath-CoT)",
        "yaml": "sweep_params_grpo_numina_clip{arm}.yaml",
        "lr_sweep_yaml": {"completep": "sweep_params_grpo_numina.yaml (512/1024) and "
                                       "sweep_params_grpo_numina_pre1e-3.yaml (2048)",
                          "baseline": "sweep_params_grpo_numina_baseline.yaml"},
        "max_steps": {"completep": 500, "baseline": 500},
        # 1536-token sequences at 4x the params: the 2048 LR sweeps halved the per-device batch.
        "per_device_train_batch_size": {512: 2, 1024: 2, 2048: 1},
        "project_name": {"completep": "posttraining-grpo-math", "baseline": "posttraining-grpo-math"},
        "paths": ["/scratch/gpfs/CSES/ydong/data/numina-grpo-llama1b"],
    },
    "kodcode": {
        "title": "KodCode (KodCode/KodCode-Light-RL-10K, easy rows)",
        "yaml": "sweep_params_grpo_kodcode_clip{arm}.yaml",
        "lr_sweep_yaml": {"completep": "sweep_params_grpo_kodcode.yaml (512/1024) and "
                                       "sweep_params_grpo_kodcode_pre1e-3.yaml (2048)",
                          "baseline": "sweep_params_grpo_kodcode_baseline.yaml"},
        "max_steps": {"completep": 1000, "baseline": 1000},
        "per_device_train_batch_size": {512: 16, 1024: 16, 2048: 8},
        "project_name": {"completep": "posttraining-grpo-kodcode", "baseline": "posttraining-grpo-kodcode-baseline"},
        "paths": ["/scratch/gpfs/CSES/ydong/data/kodcode-grpo-llama"],
    },
    "wikisql": {
        "title": "WikiSQL (Salesforce/wikisql)",
        "yaml": "sweep_params_grpo_wikisql_clip{arm}.yaml",
        "lr_sweep_yaml": {"completep": "sweep_params_grpo_wikisql.yaml (512/1024) and "
                                       "sweep_params_grpo_wikisql_pre1e-3.yaml (2048)",
                          "baseline": "sweep_params_grpo_wikisql_baseline.yaml"},
        "max_steps": {"completep": 3000, "baseline": 3000},
        "per_device_train_batch_size": {512: 8, 1024: 8, 2048: 4},
        "project_name": {"completep": "posttraining-grpo-wikisql", "baseline": "posttraining-grpo-wikisql-baseline"},
        "paths": [os.path.join(REPO, "data/wikisql/train"), os.path.join(REPO, "data/wikisql/validation"),
                  os.path.join(REPO, "data/wikisql/train_prepared_grpo"), os.path.join(REPO, "data/wikisql/validation_prepared_grpo")],
    },
    "if": {
        "title": "instruction following (allenai/IF_multi_constraints_upto5)",
        "yaml": "sweep_params_grpo_if_clip{arm}.yaml",
        "lr_sweep_yaml": {"completep": "sweep_params_grpo_if.yaml (512/1024, 1000-step series) and "
                                       "sweep_params_grpo_if_pre1e-3.yaml (2048)",
                          "baseline": "sweep_params_grpo_if_baseline.yaml (1000-step series)"},
        "max_steps": {"completep": 1000, "baseline": 1000},
        "per_device_train_batch_size": {512: 16, 1024: 16, 2048: 8},
        "project_name": {"completep": "posttraining-grpo-if", "baseline": "posttraining-grpo-if-baseline"},
        "paths": ["/scratch/gpfs/CSES/ydong/data/if-multi-constraints-grpo-llama"],
    },
}


def eps_tag(eps):
    """'eps2pow-3' for 0.125; falls back to the decimal for a non-power-of-two."""
    k = math.log2(float(eps))
    return f"eps2pow{round(k)}" if abs(k - round(k)) < 1e-9 else f"eps{eps}"


def lr_tag(lr):
    k = math.log2(float(lr))
    return f"2^{round(k)}" if abs(k - round(k)) < 1e-9 else str(lr)


def chain_suffix(task, arm, width):
    """The 2048 CompleteP runs are tagged with their pretrain chain, as in the LR sweeps."""
    return "_pre1e-3" if (arm == "completep" and width == 2048) else ""


def run_fields(task, arm, width, eps, mu, tag_suffix=""):
    """Return (tag, postfix, ordered list of (key, rendered value)) for one run.

    tag_suffix is appended to RUN_TAG only (the slurm log dir); the run name / output dir
    already embeds the learning rate, so an lr-override sweep never collides with the main one."""
    lr = BEST_LR[(task, arm, width)]
    info = TASK_INFO[task]
    chain = chain_suffix(task, arm, width)
    base = "_baseline" if arm == "baseline" else ""
    model = SFT[(task, arm, width)]
    pdbs = info["per_device_train_batch_size"][width]
    steps = info["max_steps"][arm]
    q = lambda s: f'"{s}"'  # noqa: E731

    if task == "gsm8k_aug":
        tag = f"gen8_depth8_{width}{base}{chain}_mu{mu}_{eps_tag(eps)}{tag_suffix}"
        postfix = f"gsm8k_aug_gen8_depth8_{width}{base}{chain}_mu{mu}_eps{eps}_lr{lr}"
        fields = [
            ("RUN_TAG", q(tag)),
            ("model_name_or_path", q(model)),
            ("proper_scaling", q("True" if arm == "completep" else "False")),
            ("dataset_name", q("zen-E/GSM8k-Aug")),
            ("dataset_path", q("/home/ydong/data/gsm8k-aug/train")),
            ("eval_dataset_path", q("/home/ydong/data/gsm8k-aug/test")),
            ("train_tokenized_cache", q("/home/ydong/data/gsm8k-aug_grpo_train_tokenized")),
            ("eval_tokenized_cache", q("/home/ydong/data/gsm8k-aug_grpo_eval_tokenized")),
            ("reward_mode", q("gsm8k")),
            ("prompt_template_path", q("scripts/config/prompt_templates.json")),
            ("prompt_template_key", q("gsm8k_qa")),
            ("learning_rate", q(lr)),
            ("epsilon", q(eps)),
            ("num_iterations", str(mu)),
            ("max_steps", str(steps)),
            ("num_generations", "8"),
            ("per_device_train_batch_size", str(pdbs)),
            ("total_batch_size", "128"),
            ("max_prompt_length", "512"),
            ("max_completion_length", "256"),
            ("eval_steps", "400"),
            ("save_steps", "500"),
            ("run_name_postfix", q(postfix)),
            ("project_name", q(info["project_name"][arm])),
        ]
    elif task == "kodcode":
        tag = f"grpo_kodcode_sft_{width}_depth8{base}{chain}_mu{mu}_{eps_tag(eps)}{tag_suffix}"
        postfix = f"kodcode_sft_{width}_depth8{base}{chain}_mu{mu}_eps{eps}_lr{lr}"
        fields = [
            ("RUN_TAG", q(tag)),
            ("model_name_or_path", q(model)),
            ("proper_scaling", q("True" if arm == "completep" else "False")),
            ("dataset_name", q("KodCode/KodCode-Light-RL-10K")),
            ("reward_mode", q("auto")),
            ("filter_prompt_length", q("False")),
            ("train_tokenized_cache", q("/scratch/gpfs/CSES/ydong/data/kodcode-grpo-llama")),
            ("learning_rate", q(lr)),
            ("epsilon", q(eps)),
            ("num_iterations", str(mu)),
            ("max_steps", str(steps)),
            ("num_generations", "8"),
            ("per_device_train_batch_size", str(pdbs)),
            ("total_batch_size", "128"),
            ("max_prompt_length", "1024"),
            ("max_completion_length", "512"),
            ("eval_holdout_size", "500"),
            ("seed", "42"),
            ("run_name_postfix", q(postfix)),
            ("project_name", q(info["project_name"][arm])),
        ]
    elif task == "wikisql":
        tag = f"wikisql_gen8_depth8_{width}{base}{chain}_mu{mu}_{eps_tag(eps)}{tag_suffix}"
        postfix = f"wikisql_gen8_depth8_{width}{base}{chain}_mu{mu}_eps{eps}_lr{lr}"
        fields = [
            ("RUN_TAG", q(tag)),
            ("model_name_or_path", q(model)),
            ("proper_scaling", q("True" if arm == "completep" else "False")),
            ("task", q("wikisql")),
            ("dataset_name", q("Salesforce/wikisql")),
            ("dataset_path", q("data/wikisql/train")),
            ("eval_dataset_path", q("data/wikisql/validation")),
            ("train_tokenized_cache", q("data/wikisql/train_prepared_grpo")),
            ("eval_tokenized_cache", q("data/wikisql/validation_prepared_grpo")),
            ("learning_rate", q(lr)),
            ("epsilon", q(eps)),
            ("num_iterations", str(mu)),
            ("max_steps", str(steps)),
            ("num_generations", "8"),
            ("per_device_train_batch_size", str(pdbs)),
            ("total_batch_size", "128"),
            ("max_prompt_length", "256"),
            ("max_completion_length", "128"),
            ("eval_steps", "400"),
            ("save_steps", "500"),
            ("run_name_postfix", q(postfix)),
            ("project_name", q(info["project_name"][arm])),
        ]
    elif task == "if":
        tag = f"grpo_if_sft_{width}_depth8{base}{chain}_mu{mu}_{eps_tag(eps)}{tag_suffix}"
        postfix = f"if_sft_{width}_depth8{base}{chain}_mu{mu}_eps{eps}_lr{lr}"
        fields = [
            ("RUN_TAG", q(tag)),
            ("model_name_or_path", q(model)),
            ("proper_scaling", q("True" if arm == "completep" else "False")),
            ("dataset_name", q("allenai/IF_multi_constraints_upto5")),
            ("reward_mode", q("auto")),
            ("prompt_template_path", q("scripts/config/prompt_templates.json")),
            ("prompt_template_key", q("if_response")),
            ("train_tokenized_cache", q("/scratch/gpfs/CSES/ydong/data/if-multi-constraints-grpo-llama")),
            ("learning_rate", q(lr)),
            ("epsilon", q(eps)),
            ("num_iterations", str(mu)),
            ("max_steps", str(steps)),
            ("num_generations", "8"),
            ("per_device_train_batch_size", str(pdbs)),
            ("total_batch_size", "128"),
            ("max_prompt_length", "512"),
            ("max_completion_length", "1024"),
            ("eval_holdout_size", "500"),
            ("run_name_postfix", q(postfix)),
            ("project_name", q(info["project_name"][arm])),
        ]
    else:
        tag = f"grpo_numina_{width}_depth8{base}_500steps{chain}_mu{mu}_{eps_tag(eps)}{tag_suffix}"
        postfix = f"numina_{width}_depth8{base}_500steps{chain}_mu{mu}_eps{eps}_lr{lr}"
        fields = [
            ("RUN_TAG", q(tag)),
            ("model_name_or_path", q(model)),
            ("proper_scaling", q("True" if arm == "completep" else "False")),
            ("dataset_name", q("AI-MO/NuminaMath-CoT")),
            ("reward_mode", q("auto")),
            ("prompt_template_path", q("scripts/config/prompt_templates.json")),
            ("prompt_template_key", q("qwen_math_boxed")),
            ("train_tokenized_cache", q("/scratch/gpfs/CSES/ydong/data/numina-grpo-llama1b")),
            ("learning_rate", q(lr)),
            ("epsilon", q(eps)),
            ("num_iterations", str(mu)),
            ("max_steps", str(steps)),
            ("num_generations", "8"),
            ("per_device_train_batch_size", str(pdbs)),
            ("total_batch_size", "128"),
            ("max_prompt_length", "512"),
            ("max_completion_length", "1024"),
            ("eval_holdout_size", "500"),
            ("eval_steps", "100"),
            ("save_steps", "250"),
            ("logging_steps", "50"),
            ("run_name_postfix", q(postfix)),
            ("project_name", q(info["project_name"][arm])),
        ]
    if width == 2048:
        # The LR sweeps raised the wall clock to 24h for the 4x-larger model.
        fields.append(("SBATCH_ARGS", q("--time=24:00:00")))
    return tag, postfix, fields


def run_name(task, arm, width, eps, mu):
    """Mirror run_grpo.sh: grpo_<model slug>_lr<lr>_ng<ng>_<postfix>  (= outputs/<run_name>)."""
    lr = BEST_LR[(task, arm, width)]
    slug = SFT[(task, arm, width)].rsplit("/", 1)[-1]
    _, postfix, _ = run_fields(task, arm, width, eps, mu)
    return f"grpo_{slug}_lr{lr}_ng8_{postfix}"


def render_yaml(task, arm, eps_grid, mu, widths=WIDTHS, suffix="", tag_suffix=None, note=""):
    tag_suffix = suffix if tag_suffix is None else tag_suffix
    info = TASK_INFO[task]
    label = "baseline (standard parameterization)" if arm == "baseline" else "CompleteP"
    lrs = ", ".join(f"{w}: {lr_tag(BEST_LR[(task, arm, w)])}" for w in widths)
    if arm == "completep" and CP_LR_RULE.get(task) == "shared":
        lrs += "\n#   (CompleteP: one lr for all widths = the 512 LR-sweep optimum if it is also the 1024 optimum, else the 1024 optimum)"
    eps_lines = "\n".join(f"#   {lr_tag(e):>5s} = {e}" for e in eps_grid)
    head = f"""# GRPO clipping-coefficient (epsilon) width-transfer sweep — {info['title']}, {label}
# Generated by scripts/gen_grpo_clip_sweep.py (edit that script, not this file).
#
# Every run copies the matching block of the LR sweep
#   {info['lr_sweep_yaml'][arm]}
# (same SFT checkpoint, steps, batch geometry, eval cadence, caches, wall clock)
# and fixes the learning rate at that sweep's per-width optimum on the shared
# power-of-two grid (results/grpo_all_tasks/best_lr.csv, best_lr_shared_grid):
#   {lrs}
# Only epsilon varies (symmetric clip; epsilon_high unset => equal to epsilon):
{eps_lines}
# num_iterations = {mu}: with the LR sweeps' mu = 1 (no vLLM) the policy ratio is
# identically 1 and the clip never fires, so epsilon could not matter there.
# Run names carry "_mu{mu}_eps<eps>" before "_lr<lr>", so no output directory can
# collide with the LR-sweep runs.  Width 2048 CompleteP is the eta0 = 1e-3
# pretrain chain ("pre1e-3"), as in the LR-transfer analysis.
#
#{note}
# Usage:
#   SWEEP_PARAMS_YAML=scripts/config/{yaml_name(task, arm, suffix)} ./scripts/submit_grpo.sh
# Analysis: src/plot_grpo_clip_transfer.py, src/analyze_grpo_clip_transfer.py

runs:
"""
    body = []
    for width in widths:
        lr = BEST_LR[(task, arm, width)]
        body.append(f"\n  # {'=' * 75}\n  # width {width} / depth 8 ({label}), lr {lr} ({lr_tag(lr)})"
                    f"\n  # {'=' * 75}\n")
        for eps in eps_grid:
            _, _, fields = run_fields(task, arm, width, eps, mu, tag_suffix=tag_suffix)
            body.append("\n  - " + "\n    ".join(f"{k}: {v}" for k, v in fields) + "\n")
    return head + "".join(body)


# --------------------------------------------------------------------------- checks
def check_best_lr_table(skip=()):
    """Compare BEST_LR with results/grpo_all_tasks/best_lr.csv (best_lr_shared_grid); `skip` lists
    (task, arm, width) keys deliberately overridden on the command line."""
    if not os.path.exists(BEST_LR_CSV):
        print(f"[check] {os.path.relpath(BEST_LR_CSV, REPO)} not found; skipping best-lr cross-check")
        return True
    csv_task = {"gsm8k_aug": "gsm8k", "numina": "numina", "kodcode": "kodcode", "wikisql": "wikisql", "if": "if"}
    rows = list(csv.DictReader(open(BEST_LR_CSV)))

    def csv_best(task, arm, width):
        # the IF table carries a '1000 steps' main series and a 2-point '1500 steps' rerun
        match = [r for r in rows if r["task"] == csv_task[task] and r["parameterization"] == arm
                 and int(r["hidden_size"]) == width and (r.get("series") or "") in ("", "1000 steps")]
        return float(match[0]["best_lr_shared_grid"]) if match else None

    ok = True
    for (task, arm, width), lr in BEST_LR.items():
        if (task, arm, width) in skip:
            continue
        if arm == "completep" and CP_LR_RULE.get(task) == "shared":
            b512, b1024 = csv_best(task, arm, 512), csv_best(task, arm, 1024)
            expected = b512 if (b512 is not None and b1024 is not None and math.isclose(b512, b1024)) else b1024
        else:
            expected = csv_best(task, arm, width)
        if expected is None:
            print(f"[check] no best_lr.csv row for {task}/{arm}/{width}")
            ok = False
            continue
        if not math.isclose(expected, float(lr), rel_tol=1e-9):
            print(f"[check] MISMATCH {task}/{arm}/{width}: table {lr} ({lr_tag(lr)}) vs rule/best_lr.csv "
                  f"{expected:g} ({lr_tag(expected)})")
            ok = False
    if ok:
        print(f"[check] BEST_LR matches best_lr.csv (best_lr_shared_grid, CompleteP shared-lr rule where used) "
              f"for all {len(BEST_LR) - len(skip)} unoverridden (task, arm, width)")
    return ok


def yaml_name(task, arm, suffix=""):
    base = TASK_INFO[task]["yaml"].format(arm="_baseline" if arm == "baseline" else "")
    return base.replace(".yaml", f"{suffix}.yaml") if suffix else base


def preflight(task, arm, eps_grid, mu, widths=WIDTHS):
    """Checkpoints exist and match arm/width, caches exist, no output-dir collisions."""
    problems = []
    for width in widths:
        model = os.path.join(REPO, SFT[(task, arm, width)])
        cfg_path = os.path.join(model, "config.json")
        if not os.path.exists(cfg_path):
            problems.append(f"missing checkpoint: {SFT[(task, arm, width)]}")
            continue
        cfg = json.load(open(cfg_path))
        if int(cfg.get("hidden_size", -1)) != width:
            problems.append(f"{SFT[(task, arm, width)]}: hidden_size {cfg.get('hidden_size')} != {width}")
        ckpt_ps = bool(cfg.get("proper_scaling", False))
        if ckpt_ps != (arm == "completep"):
            problems.append(f"{SFT[(task, arm, width)]}: proper_scaling={ckpt_ps} but arm={arm}")
        for eps in eps_grid:
            out = os.path.join(REPO, "outputs", run_name(task, arm, width, eps, mu))
            if os.path.exists(out):
                problems.append(f"output dir exists (submit would resume/overwrite): {os.path.relpath(out, REPO)}")
    for p in TASK_INFO[task]["paths"]:
        if not os.path.exists(p):
            problems.append(f"missing data path: {p}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", action="append", choices=TASKS, help="restrict to a task (repeatable)")
    ap.add_argument("--arm", action="append", choices=ARMS, help="restrict to an arm (repeatable)")
    ap.add_argument("--eps", nargs="+", default=EPS_GRID, metavar="EPS",
                    help=f"epsilon grid as decimal strings (default: {' '.join(EPS_GRID)})")
    ap.add_argument("--num-iterations", type=int, default=NUM_ITERATIONS, help=f"GRPO mu (default {NUM_ITERATIONS})")
    ap.add_argument("--widths", nargs="+", type=int, default=list(WIDTHS), choices=WIDTHS, help="restrict widths")
    ap.add_argument("--lr-override", action="append", default=[], metavar="TASK:ARM:WIDTH=LR",
                    help="use this lr instead of the LR-sweep optimum for one (task, arm, width); "
                         "pair with --suffix so the yaml and slurm tags stay separate (run names embed the lr)")
    ap.add_argument("--suffix", default="", help="suffix for the yaml file name (and, by default, RUN_TAGs), e.g. _2048_lr2pow-13")
    ap.add_argument("--tag-suffix", default=None,
                    help="suffix for RUN_TAGs only (default: same as --suffix); pass '' when the tags are already "
                         "distinct, e.g. for an extra-eps refinement whose tags carry the eps")
    ap.add_argument("--dry-run", action="store_true", help="print the yamls instead of writing them")
    ap.add_argument("--list-runs", action="store_true", help="print one run name (= outputs/ dir) per line")
    ap.add_argument("--no-checks", action="store_true", help="skip the preflight checks")
    ap.add_argument("--submit", action="store_true",
                    help="after writing, run SWEEP_PARAMS_YAML=<yaml> scripts/submit_grpo.sh for each yaml "
                         "(SBATCH_ARGS_BASE in the environment is forwarded)")
    args = ap.parse_args()

    tasks = args.task or list(TASKS)
    arms = args.arm or list(ARMS)
    widths = tuple(args.widths)
    tag_suffix = args.suffix if args.tag_suffix is None else args.tag_suffix
    mu = args.num_iterations
    note = ""
    overridden = set()
    for ov in args.lr_override:
        key, lr = ov.split("=")
        t, a, w = key.split(":")
        float(lr)
        BEST_LR[(t, a, int(w))] = lr
        overridden.add((t, a, int(w)))
        note += f"\n# LR OVERRIDE: {t}/{a}/{w} runs at lr {lr} ({lr_tag(lr)}) instead of the LR-sweep optimum."
    if args.lr_override and not args.suffix:
        ap.error("--lr-override needs --suffix so the yaml and slurm tags do not overlap the main sweep")
    if mu < 2:
        print(f"[warn] num_iterations={mu}: the clip is inactive at mu=1 without vLLM; "
              "every epsilon will give the same run", file=sys.stderr)
    for e in args.eps:
        float(e)  # fail early on a malformed value

    if args.list_runs:
        for task in tasks:
            for arm in arms:
                for width in widths:
                    for eps in args.eps:
                        print(run_name(task, arm, width, eps, mu))
        return 0

    if not args.no_checks:
        check_best_lr_table(skip=overridden)

    written = []
    all_problems = []
    for task in tasks:
        for arm in arms:
            text = render_yaml(task, arm, args.eps, mu, widths=widths, suffix=args.suffix, tag_suffix=tag_suffix, note=note)
            path = os.path.join(CONFIG_DIR, yaml_name(task, arm, args.suffix))
            n_runs = len(widths) * len(args.eps)
            if not args.no_checks:
                problems = preflight(task, arm, args.eps, mu, widths=widths)
                for p in problems:
                    print(f"[preflight] {task}/{arm}: {p}")
                all_problems += problems
            if args.dry_run:
                print(f"\n##### {os.path.relpath(path, REPO)} ({n_runs} runs)\n")
                print(text)
            else:
                with open(path, "w") as fh:
                    fh.write(text)
                written.append(path)
                print(f"[write] {os.path.relpath(path, REPO)}: {n_runs} runs "
                      f"({len(widths)} widths x {len(args.eps)} eps), mu={mu}")

    if all_problems:
        print(f"\n[preflight] {len(all_problems)} problem(s) found; review before submitting", file=sys.stderr)
    elif not args.no_checks:
        print("[preflight] all checkpoints / caches present, no output-dir collisions")

    if args.submit:
        if all_problems:
            print("[submit] refusing to submit with preflight problems", file=sys.stderr)
            return 1
        for path in written:
            env = dict(os.environ, SWEEP_PARAMS_YAML=path)
            print(f"[submit] SWEEP_PARAMS_YAML={os.path.relpath(path, REPO)} ./scripts/submit_grpo.sh")
            subprocess.run([os.path.join(REPO, "scripts", "submit_grpo.sh")], env=env, cwd=REPO, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
