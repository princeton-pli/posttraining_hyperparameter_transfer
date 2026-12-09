"""Registry of the width-transfer tests run with the alignment-based learning-rate rule.

One entry describes one test: a task, a base width (where the learning rate is tuned; every rule
coincides with CompleteP there) and a target width, the start checkpoints, and the arms.  Both
``sweep.py`` (what to submit) and ``analyze_transfer.py`` (what to read) are driven by it.

KodCode, Scaled (CompleteP) checkpoints of the 20-tokens-per-parameter chain
---------------------------------------------------------------------------
The pre-2026-11-06 chain pretrains each width for 20 tokens per parameter (9650 / 19301 / 38601
steps of 524288 tokens at width 512 / 1024 / 2048), so the two start checkpoints differ in
pretraining length as well as width.  KodCode GRPO is where CompleteP's learning-rate transfer
failed most clearly on that chain (results/grpo_all_tasks/task_transfer/summary.md): the optimum
moves from 2^-13 at width 512 to 2^-12 at 2048 (+0.93 octaves [+0.76, +1.07]) and the basin is
sharp, so the width-2048 optimum collapses the width-512 model (reward 0.211 -> 0.002).
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"
SPEC_DIR = "scripts/config/practical"


def lr_str(log2_lr: int) -> str:
    """Exact decimal of 2^log2_lr, the form used in run names (e.g. -13 -> '0.0001220703125')."""
    return format(Decimal(2) ** log2_lr, "f")


KODCODE_20TPP = {
    "name": "kodcode_w512_to_w2048",
    "title": "KodCode GRPO, Scaled checkpoints of the 20-TPP chain",
    "task": "kodcode",
    "base_width": 512,
    "target_width": 2048,
    "pretrain_steps": {512: 9650, 2048: 38601},      # 20 tokens per parameter at 524288 tokens / step
    "grpo_steps": 1000,
    "sft": {
        512: "finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8",
        2048: "finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3_KodCode-Light-RL-10K_lr1e-3_kodcode_2048_depth8",
    },
    "postfix": {512: "kodcode_sft_512_depth8", 2048: "kodcode_sft_2048_depth8_pre1e-3"},
    "per_device_train_batch_size": {512: 16, 2048: 8},
    # Identical to the CompleteP sweeps (scripts/config/sweep_params_grpo_kodcode[_pre1e-3].yaml).
    "common": {
        "proper_scaling": "True",
        "dataset_name": "KodCode/KodCode-Light-RL-10K",
        "reward_mode": "auto",
        "train_tokenized_cache": "/scratch/gpfs/CSES/ydong/data/kodcode-grpo-llama",
        "seed": 42,
        "max_steps": 1000,
        "num_generations": 8,
        "total_batch_size": 128,
        "filter_prompt_length": "False",
        "max_prompt_length": 1024,
        "max_completion_length": 512,
        "eval_holdout_size": 500,
        "project_name": "posttraining-grpo-kodcode",
        # Final model + trainer_state.json only (the CompleteP runs kept checkpoint-500 as well).
        "save_steps": 2000,
    },
    # 2 GPUs, measured 3.1-4.2 h of training + ~10-20 min of final eval on H100.
    "sbatch_args": "--account=pli --partition=pli-c --time=06:00:00 --cpus-per-gpu=8",
    "arms": {
        # The earlier CompleteP sweeps: the reference at the base width and the failed transfer at the target.
        "completep": {
            "label": "CompleteP (lr ~ 1/width)", "tag": "", "spec": None, "existing": True,
            "lrs": {512: [-15, -14, -13, -12, -11, -10, -9], 2048: [-17, -16, -15, -14, -13, -12, -11]},
        },
        # Same optimizer as "completep", rerun with the current code at the decisive learning rate.
        "completep_rerun": {
            "label": "CompleteP, rerun", "tag": "cp-rerun", "spec": None, "lrs": {2048: [-12]},
        },
        # The paper's rule as stated: max{alpha, nu} = 3/4 for hidden matrices and the unembedding.
        "mid": {
            "label": "alignment, mid (3/4)", "tag": "align-mid",
            "spec": f"{SPEC_DIR}/mid_alignment_w512base.json", "lrs": {2048: [-14, -13, -12, -11]},
        },
        # Exponents measured on the base-width GRPO run (its CompleteP optimum, final model).
        "measured": {
            "label": "alignment, measured at 512", "tag": "align-measured",
            "spec": f"{SPEC_DIR}/kodcode_measured_w512.json", "lrs": {2048: [-14, -13, -12, -11]},
        },
        # Measured exponents plus the measured feature scales of the two start checkpoints.
        "featrel": {
            "label": "alignment, feature-relative", "tag": "align-featrel",
            "spec": f"{SPEC_DIR}/kodcode_feature_relative_w512_to_w2048.json", "lrs": {2048: [-15, -14, -13, -12]},
        },
    },
}

EXPERIMENTS = {KODCODE_20TPP["name"]: KODCODE_20TPP}


def run_name(exp: dict, width: int, arm: str, log2_lr: int) -> str:
    """Run (and output directory) name, following run_grpo.sh: grpo_<SFT dir>_lr<lr>_ng<n>_<postfix>."""
    lr = lr_str(log2_lr)
    tag = exp["arms"][arm]["tag"]
    postfix = f"{exp['postfix'][width]}{'_' + tag if tag else ''}_lr{lr}"
    return f"grpo_{exp['sft'][width]}_lr{lr}_ng{exp['common']['num_generations']}_{postfix}"


def run_tag(exp: dict, width: int, arm: str, log2_lr: int) -> str:
    """Short slurm job tag: grpo_<tag> is the job name."""
    tag = exp["arms"][arm]["tag"] or "cp"
    return f"{exp['task']}_{width}_{tag}_lr2pow{log2_lr}"


def iter_runs(exp: dict, arms=None, existing=False):
    """(arm, width, log2_lr) of every run of the test; the earlier CompleteP sweeps only with existing=True."""
    for arm, a in exp["arms"].items():
        if arms and arm not in arms:
            continue
        if a.get("existing") and not existing:
            continue
        for width, lrs in a["lrs"].items():
            for e in lrs:
                yield arm, width, e
