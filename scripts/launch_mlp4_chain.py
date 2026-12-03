#!/usr/bin/env python
"""Launch a post-MLP-fix chain at a fixed pretraining token budget:
pretrain (10B tokens) -> SFT LR sweep -> GRPO LR sweep, for one of two profiles.

Background: until 2026-11-06 configure_custom_llama_config left intermediate_size at
the Llama-3.2-1B template value (8192) at every width. With the fix the MLP width is
mlp_ratio (4) x hidden (or set_intermediate_size), so every stage has to be re-run.

Profiles (--profile):
  width_sweep  widths 512/1024/2048, depth 8, Llama-3.2-1B template, both arms, on the
               pli partition (script-header defaults), run dirs on the WSAWIN fileset
               symlinked into outputs/. Submitted 2026-11-06 (docs/mlp4_10B_chain.md).
  llama3b      the Llama-3.2-3B architecture (hidden 3072, 28 layers, 24 heads / 8 KV
               heads, head_dim 128, intermediate 8192 via set_intermediate_size), both
               arms, on the ailab partition (H200 nodes, 16-GPU per-user cap) under the
               account with the highest fairshare (--account, default jthompson; ailab
               priority is dominated by account fairshare and pli is rejected there), run
               dirs directly under outputs/ (CSES). Pretraining is split into chained
               auto-resuming segments (<= 23h each); SFT/GRPO use 4 GPUs per job and
               lean checkpointing (SFT: no intermediate checkpoints, GRPO: final only).

  llama3b_pli  the same 3B chain on the pli-c partition (H100 80 GB): FSDP pretrain on 4 GPUs,
               2-GPU SFT/GRPO, every job < 24h (pli-short), tag mlp4_10B_pli, account cses
               (see the profile's comments). Submitted 2026-11-08.
  width_sweep_wikisql  WikiSQL SFT (3 LRs) + GRPO (2^-17..2^-11) on the finished width_sweep
               pretrains (stage 1 is verified, not submitted), pli-c under cses with 4 GPUs per
               job; same tag / run-dir root / SFT aliases as width_sweep. Submitted 2026-11-11.
  width_sweep_wikisql_seeds  GRPO-only seed replicates (seeds 1, 2) of width_sweep_wikisql, every job
               4h on 4 GPUs, afterany the group's SFT jobs from that chain's manifest. Submitted 2026-11-11.
  width_sweep_clip  GRPO-only clipping-coefficient sweep on the width_sweep SFT checkpoints: numina + kodcode,
               eps 2^-6 / 2^-4 / 2^-2 / 2^0, mu = 4, seeds 42 and 1, one lr per (task, arm, width); 4h on 4 GPUs,
               pli-c under cses. Submitted 2026-11-15.
  llama3b_pli_grpo  GRPO-only relaunch of llama3b_pli's stage 3 (its 42 GRPO jobs died at startup): same run
               names and SFT runs, 4 GPUs and 10 CPUs per GPU per job, and the baseline gsm8k / numina groups pinned
               to the lr 5e-4 SFT run (`sft_pick`). Submitted 2026-11-12. `--gate task=jobid` makes a task's jobs
               wait (afterok) for a probe job.
  llama3b_pli_grpo_seeds  seed replicate (default seed 1) of llama3b_pli_grpo: same SFT aliases / pins, resources and
               limits, run names carrying mlp4_10B_pli_s<seed>. Submitted 2026-11-12, gated on the same probe jobs.
  depth_sweep  depth transfer at a FIXED width (`axis: depth`): width 256, depths 8/16/32/48, both arms,
               5B pretrain tokens, gsm8k only (one SFT run per group at the arm's pretrain LR, GRPO
               2^-16..2^-11), pli-c under cses with 4 GPUs per job, run dirs under outputs/ (CSES),
               tag mlp4_5B_depth. Submitted 2026-11-12. Use --depths (not --widths) to select a subset.
  llama3b_pli_if  instruction following on the 3B model: SFT 3-LR sweep + GRPO 2^-15..2^-11 (seed 42) from the finished
               3B pretrains, SFT as in llama3b_pli and GRPO as in llama3b_pli_grpo. Submitted 2026-11-13.
  llama3b_pli_if_sp_lr16  one more GRPO learning rate of llama3b_pli_if, 2^-16 for the baseline arm (same SFT alias, seed
               42 and settings; GRPO only). Submitted 2026-11-16.
  depth_sweep_sp_relr  stage 1 only (`pretrain_only`): baseline re-pretrain of depth_sweep at depths 32 / 48 with
               lr 1e-3 (picked by local 100- and 300-step probes; the first runs' 1e-4 / 5e-5 were undertrained). Same tag,
               so run names differ only by the LR. Submitted 2026-11-13.
  depth_sweep_sp_relr_post  stages 2 + 3 behind depth_sweep_sp_relr's pretrain jobs (`pretrain_from`): baseline
               depths 32 / 48, gsm8k SFT 4-LR sweep (`sft_grid` 3e-4 .. 3e-3) and GRPO 2^-16..2^-11 as in depth_sweep.
               SFT / GRPO run names and aliases carry mlp4_5B_depth_relr, so they do not collide with depth_sweep's
               baseline depth-32 / 48 runs (kept). Submitted 2026-11-14.
  depth_sweep_sp_lr4e-4  the same chain with the baseline pretrained at lr 4e-4 instead of 1e-3, all three stages:
               pretrain (depths 32 / 48), gsm8k SFT 4-LR sweep, GRPO 2^-16..2^-11. Pretrain names keep mlp4_5B_depth
               (they differ by the LR); SFT / GRPO names and aliases carry mlp4_5B_depth_pre4e-4. Submitted 2026-11-15.
  2026-11-16, WikiSQL and instruction following at every size with seeds 42 + 1, all under account pli (user request;
  see the comment block above these profiles for the SFT protocol and the measured times behind the limits):
  width_sweep_wikisql_seed1  seed 1 of the wikisql sweep for the baseline (all widths) and CompleteP 512; finished
               runs are kept (`skip_done`), `points_by_arm` restricts CompleteP to 512.
  width_sweep_wikisql_cpsft  CompleteP wikisql GRPO at 1024 / 2048 from the EXISTING lr 1e-3 SFT runs (the 512-best
               rate), seeds 42 + 1, under the new GRPO tag mlp4_10B_sft1e-3 (`sft_tag` keeps the SFT run names).
  llama3b_pli_wikisql / llama3b_pli_wikisql_seeds  wikisql on the 3B model: SFT (baseline 3-LR sweep, CompleteP 1e-3
               only via `sft_grid_by_arm`) + GRPO 2^-17..2^-11 seed 42; seed 1 behind the chain's SFT jobs.
  width_sweep_if_sp / width_sweep_if_sp_seeds  instruction following at widths 512 / 1024 / 2048, baseline arm: SFT
               3-LR sweep + GRPO 2^-16..2^-11 seed 42; seed 1 behind the chain's SFT jobs.
  llama3b_pli_if_seeds  seed 1 of the 3B instruction-following sweep, baseline arm, 2^-16..2^-11.
  width_sweep_if_cp / width_sweep_if_cp_seeds  the CompleteP arm of the same: ONE SFT run per width at lr 5e-4 (the
               user's choice, 2026-11-17) + GRPO 2^-16..2^-11 seed 42; seed 1 behind the chain's SFT jobs.
  llama3b_pli_if_cp_seeds  seed 1 of the 3B instruction-following sweep, CompleteP arm, 2^-15..2^-11 (from the
               existing lr 5e-4 SFT run).

Common to all profiles:
  pretrain  FineWeb-Edu, batch 256 x 2048 tokens, max_steps = ceil(10e9 / 524288) = 19074
            at every scale; the LR that produced the pretrain checkpoints used for SFT
            (CompleteP 1e-3, baseline 5e-4). The old CompleteP weight decays all satisfied
            wd * max_steps = 1100 (a fixed decay time-scale as a fraction of the run); with
            equal steps that rule gives the same wd everywhere (1100 / 19074 = 0.0577).
            Baseline keeps the flat 0.1 it always used.
  SFT       the same 3-LR grid per task as the original sweeps
            (gsm8k/numina 5e-4,1e-3,3e-3; kodcode 1e-4,3e-4,1e-3), afterok the pretrain.
  GRPO      the original power-of-two grids (512/1024: 2^-15..2^-9, numina 2^-15..2^-11;
            2048 and 3072: 2^-17..2^-11), afterany the three SFT jobs. Each GRPO job picks
            the best finished SFT run at start (scripts/select_best_sft.py via run_grpo.sh
            `sft_candidates`, lowest final eval_loss) and links it at a stable alias path
            that the run name is derived from.

Usage:
  python scripts/launch_mlp4_chain.py --profile llama3b --dry-run   # YAMLs + submit-script check
  python scripts/launch_mlp4_chain.py --profile llama3b             # submit the whole chain
  python scripts/launch_mlp4_chain.py --profile llama3b --account rse   # other SLURM account
Before an ailab launch re-check the fairshare ranking (sshare -u $USER -o Account,User,FairShare -n;
the launcher prints it and warns when a higher-fairshare account exists) and, if in doubt, the
per-account backfill estimate: sbatch --test-only -A <acct> -p ailab --gres=gpu:8 --cpus-per-gpu=8
--mem-per-gpu=100G --time=23:00:00 --wrap=true.
Dry runs write to scripts/config/<name>_dryrun/ and docs/<name>_chain_manifest.dryrun.json so
they never touch the artefacts of a submitted chain.
"""

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from decimal import Decimal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LINK_ROOT = os.path.join(REPO, "outputs")
ARMS = ("completep", "baseline")
TASKS = ("gsm8k", "numina", "kodcode")
FINEWEB_CACHE = "/scratch/gpfs/CSES/ydong/data/fineweb-edu-sample10BT-llama3.2-1B"
PROMPTS = "scripts/config/prompt_templates.json"

# ----------------------------------------------------------------------------- pretrain (shared)
TOTAL_BATCH = 256
SEQ_LEN = 2048
TOKENS_PER_STEP = TOTAL_BATCH * SEQ_LEN          # text packing: every sequence is a full block
TOKEN_BUDGET = 10_000_000_000                    # the same at every scale
PRETRAIN_STEPS = math.ceil(TOKEN_BUDGET / TOKENS_PER_STEP)   # 19074
WD_STEPS_PRODUCT = 1100.0                        # rule behind the old CompleteP wd values
PRETRAIN_WD = {"completep": round(WD_STEPS_PRODUCT / PRETRAIN_STEPS, 9), "baseline": 0.1}
PRETRAIN_LR = {"completep": "1e-3", "baseline": "5e-4"}
PRETRAIN_PROJECT = {"completep": "posttraining", "baseline": "posttraining-baseline"}

# ----------------------------------------------------------------------------- task settings (shared)
SFT = {
    "gsm8k": dict(
        ds_slug="GSM8k-Aug", lrs=["5e-4", "1e-3", "3e-3"],
        project={"completep": "posttraining-finetune", "baseline": "posttraining-finetune-baseline"},
        keys=dict(
            dataset_name="zen-E/GSM8k-Aug",
            dataset_path="/home/ydong/data/gsm8k-aug/train",
            eval_dataset_path="/home/ydong/data/gsm8k-aug/test",
            train_tokenized_cache="/home/ydong/data/gsm8k-aug_train_tokenized",
            eval_tokenized_cache="/home/ydong/data/gsm8k-aug_eval_tokenized",
            steps_column="cot", max_seq_length=512, max_new_tokens=256, max_steps=3000,
            total_batch_size=256, warmup_steps=200, weight_decay=0.01,
            eval_steps=500, save_steps=1000,
        ),
    ),
    "numina": dict(
        ds_slug="NuminaMath-CoT", lrs=["5e-4", "1e-3", "3e-3"],
        project={"completep": "posttraining-finetune", "baseline": "posttraining-finetune"},
        keys=dict(
            dataset_name="AI-MO/NuminaMath-CoT",
            train_tokenized_cache="/home/ydong/data/numina-cot-llama1b",
            max_steps=5000, total_batch_size=128, warmup_steps=200, weight_decay=0.01,
            eval_steps=500, save_steps=1000,
        ),
    ),
    "kodcode": dict(
        ds_slug="KodCode-Light-RL-10K", lrs=["1e-4", "3e-4", "1e-3"], tokenizer_from_model=True,
        project={"completep": "posttraining-finetune-kodcode", "baseline": "posttraining-finetune-kodcode-baseline"},
        keys=dict(
            task="kodcode", dataset_name="KodCode/KodCode-Light-RL-10K",
            train_tokenized_cache="data/kodcode/train_tokenized", seed=42,
            eval_holdout_size=500, max_seq_length=1024, max_new_tokens=512, max_steps=400,
            per_device_eval_batch_size=16, total_batch_size=128, warmup_steps=100,
            weight_decay=0.01, eval_steps=200, save_steps=500, max_eval_samples=250,
        ),
    ),
    # WikiSQL text-to-SQL (local splits from scripts/prepare_wikisql.py; the hub repo is script-based). Keys copied from
    # scripts/config/sweep_params_finetune_wikisql*.yaml; the tokenized caches are shared with those runs because every
    # pretrain (old and mlp4_10B) carries the byte-identical Llama-3.2-1B tokenizer. ds_slug "wikisql" matches the old
    # run names (run_finetune.sh takes the basename of dataset_name).
    "wikisql": dict(
        ds_slug="wikisql", lrs=["1e-4", "5e-4", "1e-3"], tokenizer_from_model=True,
        project={"completep": "posttraining-finetune-wikisql", "baseline": "posttraining-finetune-wikisql-baseline"},
        keys=dict(
            task="wikisql", dataset_name="Salesforce/wikisql",
            dataset_path="data/wikisql/train", eval_dataset_path="data/wikisql/validation",
            train_tokenized_cache="data/wikisql/train_tokenized", eval_tokenized_cache="data/wikisql/validation_tokenized",
            seed=42, max_seq_length=512, max_new_tokens=128, max_steps=1000,
            per_device_eval_batch_size=32, total_batch_size=256, warmup_steps=200, weight_decay=0.01,
            eval_steps=500, save_steps=1000, max_eval_samples=1000,
        ),
    ),
    # Instruction following (verified prompt/response pairs for allenai/IF_multi_constraints_upto5; local data from
    # scripts/prepare_if_sft.py). Keys and the LR grid copied from scripts/config/sweep_params_finetune_if*.yaml: task=if
    # renders "{prompt}\nResponse:" (the GRPO stage's if_response template) and the generation eval scores strict
    # constraint satisfaction with the GRPO reward's checkers. The eval batch of 12 is what those sweeps used on 80 GB
    # cards (fp32 logits of [batch, 1536, vocab]); profiles lower it for larger models via `extra_by_task`.
    "if": dict(
        ds_slug="IF_multi_constraints_upto5_SFT", lrs=["1e-4", "5e-4", "1e-3"], tokenizer_from_model=True,
        project={"completep": "posttraining-finetune-if", "baseline": "posttraining-finetune-if-baseline"},
        keys=dict(
            task="if", dataset_name="UniLu/IF_multi_constraints_upto5_SFT", dataset_path="data/if_sft/train",
            train_tokenized_cache="data/if_sft/train_tokenized", seed=42,
            eval_holdout_size=500, max_seq_length=1536, max_new_tokens=1024, max_steps=1000,
            per_device_eval_batch_size=12, total_batch_size=128, warmup_steps=100,
            weight_decay=0.01, eval_steps=200, save_steps=500, max_eval_samples=250,
        ),
    ),
}

GRPO = {
    "gsm8k": dict(
        max_steps={"completep": 3000, "baseline": 5000},
        project={"completep": "posttraining-grpo-gsm8k", "baseline": "posttraining-grpo-gsm8k-baseline"},
        keys=dict(
            dataset_name="zen-E/GSM8k-Aug",
            dataset_path="/home/ydong/data/gsm8k-aug/train",
            eval_dataset_path="/home/ydong/data/gsm8k-aug/test",
            train_tokenized_cache="/home/ydong/data/gsm8k-aug_grpo_train_tokenized",
            eval_tokenized_cache="/home/ydong/data/gsm8k-aug_grpo_eval_tokenized",
            reward_mode="gsm8k", prompt_template_path=PROMPTS, prompt_template_key="gsm8k_qa",
            num_generations=8, total_batch_size=128, max_prompt_length=512,
            max_completion_length=256, eval_steps=400, save_steps=500,
        ),
        postfix=lambda w, d, sfx, tag, lr: f"gsm8k_aug_gen8_depth{d}_{w}{sfx}_{tag}_lr{lr}",
        tag=lambda w, d, sfx, tag, n: f"gen8_depth{d}_{w}{sfx}_{tag}_lr2pow-{n}",
    ),
    "kodcode": dict(
        max_steps={"completep": 1000, "baseline": 1000},
        project={"completep": "posttraining-grpo-kodcode", "baseline": "posttraining-grpo-kodcode-baseline"},
        keys=dict(
            dataset_name="KodCode/KodCode-Light-RL-10K", reward_mode="auto",
            train_tokenized_cache="/scratch/gpfs/CSES/ydong/data/kodcode-grpo-llama", seed=42,
            num_generations=8, total_batch_size=128, filter_prompt_length="False",
            max_prompt_length=1024, max_completion_length=512, eval_holdout_size=500,
        ),
        postfix=lambda w, d, sfx, tag, lr: f"kodcode_sft_{w}_depth{d}{sfx}_{tag}_lr{lr}",
        tag=lambda w, d, sfx, tag, n: f"grpo_kodcode_sft_{w}_depth{d}{sfx}_{tag}_lr2pow-{n}",
    ),
    "numina": dict(
        max_steps={"completep": 500, "baseline": 500},
        project={"completep": "posttraining-grpo-math", "baseline": "posttraining-grpo-math"},
        keys=dict(
            dataset_name="AI-MO/NuminaMath-CoT", reward_mode="auto",
            prompt_template_path=PROMPTS, prompt_template_key="qwen_math_boxed",
            train_tokenized_cache="/scratch/gpfs/CSES/ydong/data/numina-grpo-llama1b",
            num_generations=8, total_batch_size=128, max_prompt_length=512,
            max_completion_length=1024, eval_holdout_size=500, eval_steps=100,
            save_steps=250, logging_steps=50,
        ),
        postfix=lambda w, d, sfx, tag, lr: f"numina_{w}_depth{d}{sfx}_500steps_{tag}_lr{lr}",
        tag=lambda w, d, sfx, tag, n: f"grpo_numina_{w}_depth{d}{sfx}_500steps_{tag}_lr2pow-{n}",
    ),
    # Keys copied from scripts/config/sweep_params_grpo_wikisql*.yaml (task=wikisql routes prompts and the exact-match
    # SQL reward through WikiSQLTask; reward_mode auto -> wikisql; the eval set is the full validation split, 8421
    # prompts). Both arms ran 3000 steps in every earlier sweep.
    "wikisql": dict(
        max_steps={"completep": 3000, "baseline": 3000},
        project={"completep": "posttraining-grpo-wikisql", "baseline": "posttraining-grpo-wikisql-baseline"},
        keys=dict(
            task="wikisql", dataset_name="Salesforce/wikisql",
            dataset_path="data/wikisql/train", eval_dataset_path="data/wikisql/validation",
            train_tokenized_cache="data/wikisql/train_prepared_grpo",
            eval_tokenized_cache="data/wikisql/validation_prepared_grpo",
            num_generations=8, total_batch_size=128, max_prompt_length=256, max_completion_length=128,
            eval_steps=400, save_steps=500,
        ),
        postfix=lambda w, d, sfx, tag, lr: f"wikisql_gen8_depth{d}_{w}{sfx}_{tag}_lr{lr}",
        tag=lambda w, d, sfx, tag, n: f"wikisql_gen8_depth{d}_{w}{sfx}_{tag}_lr2pow-{n}",
    ),
    # Keys copied from scripts/config/sweep_params_grpo_if*.yaml (reward_mode auto -> if: the fraction of the
    # ground-truth constraints a completion satisfies; run_grpo.sh sets prompt_column / solution_column for this
    # dataset; evals every 200 steps by the run_grpo.sh default). Both arms ran 1000 steps in every earlier sweep.
    "if": dict(
        max_steps={"completep": 1000, "baseline": 1000},
        project={"completep": "posttraining-grpo-if", "baseline": "posttraining-grpo-if-baseline"},
        keys=dict(
            dataset_name="allenai/IF_multi_constraints_upto5", reward_mode="auto",
            prompt_template_path=PROMPTS, prompt_template_key="if_response",
            train_tokenized_cache="/scratch/gpfs/CSES/ydong/data/if-multi-constraints-grpo-llama",
            num_generations=8, total_batch_size=128, max_prompt_length=512,
            max_completion_length=1024, eval_holdout_size=500,
        ),
        postfix=lambda w, d, sfx, tag, lr: f"if_sft_{w}_depth{d}{sfx}_{tag}_lr{lr}",
        tag=lambda w, d, sfx, tag, n: f"grpo_if_sft_{w}_depth{d}{sfx}_{tag}_lr2pow-{n}",
    ),
}

# ----------------------------------------------------------------------------- profiles
POW2_SMALL, POW2_LARGE, POW2_NUMINA_SMALL = (15, 9), (17, 11), (15, 11)
PROFILES = {
    "width_sweep": dict(
        name="mlp4_10B", tag="mlp4_10B", out_root="/scratch/gpfs/WSAWIN/posttraining", link=True,
        widths=(512, 1024, 2048), depth=8, template="meta-llama/Llama-3.2-1B",
        sbatch_common="",                      # pli partition: script-header defaults
        pretrain=dict(pdbs={512: 8, 1024: 8, 2048: 4}, gres="", segments=1,
                      # old 8-GPU runs: 0.9 / 0.82 / 1.16 s per step -> 4.8h / 4.3h / 6.1h for 19074 steps
                      time={512: "07:00:00", 1024: "07:00:00", 2048: "10:00:00"}, extra={}),
        sft=dict(pdbs={"gsm8k": {512: 64, 1024: 64, 2048: 16}, "numina": {512: 8, 1024: 8, 2048: 4},
                       "kodcode": {512: 16, 1024: 16, 2048: 8}},
                 time={"gsm8k": "02:00:00", "numina": "04:00:00", "kodcode": "01:30:00"},   # measured 1h / 2.4h / 0.75h
                 gres="", extra={"save_total_limit": 1}),
        grpo=dict(pdbs={"gsm8k": {512: 2, 1024: 2, 2048: 2}, "numina": {512: 2, 1024: 2, 2048: 1},
                        "kodcode": {512: 16, 1024: 16, 2048: 8}},
                  grid={"gsm8k": {512: POW2_SMALL, 1024: POW2_SMALL, 2048: POW2_LARGE},
                        "kodcode": {512: POW2_SMALL, 1024: POW2_SMALL, 2048: POW2_LARGE},
                        "numina": {512: POW2_NUMINA_SMALL, 1024: POW2_NUMINA_SMALL, 2048: POW2_LARGE}},
                  # measured: gsm8k CompleteP 2.5-7h / baseline 3.8-10.4h, kodcode 2-5h, numina 3.5-5.4h
                  time={"gsm8k": {"completep": "12:00:00", "baseline": "14:00:00"},
                        "kodcode": {"completep": "08:00:00", "baseline": "08:00:00"},
                        "numina": {"completep": "08:00:00", "baseline": "08:00:00"}},
                  gres="", extra={}),
    ),
    "llama3b": dict(
        name="llama3b", tag="mlp4_10B", out_root=os.path.join(REPO, "outputs"), link=False,
        widths=(3072,), depth=28, template="meta-llama/Llama-3.2-3B",
        # ailab H200 nodes: 64 CPUs / 8 GPUs. {account} is filled by resolve_account() from --account
        # (default: `account`). ailab priority is dominated by the account's fairshare (12000 of the
        # priority points), so this must be the account with the highest fairshare in
        # `sshare -u $USER -o Account,User,FairShare -n` (2026-11-08: jthompson 0.48 > rse 0.40 >
        # wsawin 0.24 > danqic 0.17 > arora 0.11 > cses 0.08). pli is rejected on ailab by a submit filter.
        account="jthompson",
        sbatch_common="--partition=ailab --account={account} --cpus-per-gpu=8",
        pretrain=dict(pdbs={3072: 4}, gres="--gres=gpu:4 --mem-per-gpu=100G", segments=6,
                      time={3072: "23:00:00"},
                      extra={"set_intermediate_size": 8192, "save_total_limit": 2, "auto_resume": 1}),
        sft=dict(pdbs={"gsm8k": {3072: 8}, "numina": {3072: 2}, "kodcode": {3072: 4}},
                 time={"gsm8k": "04:00:00", "numina": "07:00:00", "kodcode": "02:30:00"},
                 gres="--gres=gpu:4 --mem-per-gpu=60G", extra={"save_strategy": "no"}),
        grpo=dict(pdbs={"gsm8k": {3072: 2}, "numina": {3072: 1}, "kodcode": {3072: 4}},
                  grid={t: {3072: POW2_LARGE} for t in TASKS},
                  time={"gsm8k": {"completep": "14:00:00", "baseline": "22:00:00"},
                        "kodcode": {"completep": "12:00:00", "baseline": "12:00:00"},
                        "numina": {"completep": "14:00:00", "baseline": "14:00:00"}},
                  gres="--gres=gpu:4 --mem-per-gpu=60G", extra={"save_steps": 1000000}),
    ),
}
PROFILES["llama3b_pli"] = dict(
    name="llama3b_pli", tag="mlp4_10B_pli", out_root=os.path.join(REPO, "outputs"), link=False,
    widths=(3072,), depth=28, template="meta-llama/Llama-3.2-3B",
    # Duplicate of the llama3b chain on the pli-c partition (H100 80 GB), submitted 2026-11-08 so that whichever
    # cluster frees up first makes progress; its own tag keeps run dirs / W&B names / SFT aliases apart.
    # Account: on pli-c only cses and pli carry the pli-short QOS; cses had ~28x the fairshare of pli on
    # 2026-11-08 (0.078 vs 0.003), which put a test submission at the front of the queue (`--account pli` to override).
    account="cses", account_candidates=("cses", "pli"),
    sbatch_common="--partition=pli-c --account={account} --cpus-per-gpu=8",
    notes=("Every job is < 24h (pli-short). Pretrain: 4 GPUs with FSDP (full_shard, LlamaDecoderLayer auto-wrap, "
           "use_orig_params; bf16 compute, fp32 gradient reduction and buffers via pretrain.py's override): the fp32 "
           "master weights + AdamW state of the 3.6B model (~72 GB with DDP's gradient buckets) do not fit one 80 GB "
           "H100 at any per-device batch (local DDP probes OOM at 82 GB allocated). Per-device batch 4 -> gradient "
           "accumulation 16; checkpoints every 500 steps (consolidated FULL_STATE_DICT, ~43 GB, 2 kept) so a segment "
           "boundary loses < 3h. SFT/GRPO: 2 GPUs (gradient accumulation doubles), same per-device batches as ailab. "
           "GRPO numina uses generation_batch_size 64 (32 completions per device per generation round, two rounds "
           "per optimizer step; the policy does not change between rounds so the update is unchanged) and all GRPO "
           "runs use per_device_eval_batch_size 32 (4 prompts x 8 generations) to bound the full-batch log-prob pass "
           "that peaked at 94 GB for numina in a local probe with the default 64-completion batches (70.7 GB with 32; "
           "kodcode 59 GB and gsm8k 38 GB with the default)."),
    # Local 2-GPU FSDP probe: 21.6 s/step at per-device batch 4 -> ~12-13 s/step on 4 GPUs -> ~65-70 h for 19074
    # steps; 4 x 23h segments cover it with ~30% margin, the 5th is a spare that exits at once if training is done.
    pretrain=dict(pdbs={3072: 4}, gres="--gres=gpu:4 --mem-per-gpu=60G", segments=5,
                  time={3072: "23:00:00"},
                  extra={"set_intermediate_size": 8192, "save_total_limit": 2, "auto_resume": 1, "save_steps": 500,
                         "fsdp": "full_shard auto_wrap", "fsdp_config": "scripts/config/fsdp_llama3b.json",
                         "gradient_checkpointing_kwargs": '{"use_reentrant": false}'}),
    # SFT on 2 H100: local probe 8.9 s/step at 131k tokens/step (gsm8k 3000 steps ~7.5h, numina 5000 ~12.5h,
    # kodcode 400 ~1h) plus generation evals; numina's eval at the default eval batch 32 x 1024 tokens peaked at
    # 87 GB (fp32 logits for the loss), so the 1024-token tasks evaluate 8 sequences per device.
    sft=dict(pdbs={"gsm8k": {3072: 8}, "numina": {3072: 2}, "kodcode": {3072: 4}},
             time={"gsm8k": "10:00:00", "numina": "16:00:00", "kodcode": "06:00:00"},
             gres="--gres=gpu:2 --mem-per-gpu=60G", extra={"save_strategy": "no"},
             extra_by_task={"numina": {"per_device_eval_batch_size": 8}, "kodcode": {"per_device_eval_batch_size": 8}}),
    grpo=dict(pdbs={"gsm8k": {3072: 2}, "numina": {3072: 1}, "kodcode": {3072: 4}},
              grid={t: {3072: POW2_LARGE} for t in TASKS},
              # Worst-case local 2-GPU probes (random model, max-length completions): gsm8k 11.5 s/step (3000 steps
              # 9.6h, baseline 5000 steps 16h) + evals; numina 65.7 s/step with generation_batch_size 64 (500 steps
              # 9.1h) + 5 evals; kodcode 24.8 s/step (1000 steps 6.9h) + evals.
              time={"gsm8k": {"completep": "14:00:00", "baseline": "22:00:00"},
                    "kodcode": {"completep": "12:00:00", "baseline": "12:00:00"},
                    "numina": {"completep": "16:00:00", "baseline": "16:00:00"}},
              gres="--gres=gpu:2 --mem-per-gpu=60G",
              extra={"save_steps": 1000000, "per_device_eval_batch_size": 32},
              # numina peaked at 94 GB with the default 64-completion-per-device generation batch (70.7 GB with 32);
              # kodcode peaked at 59 GB with the default and keeps it.
              extra_by_task={"numina": {"generation_batch_size": 64}}),
)
# GRPO-only relaunch of the llama3b_pli chain's stage 3 (2026-11-12). All 42 GRPO jobs of that chain exited at startup
# (scripts/select_best_sft.py did not recognise the sharded weights of the 3B SFT runs; fixed the same day), so no 3B
# GRPO run existed. Same tag, run names, SFT runs, grids and steps as the chain (`seeds: (None,)` = the chain's own
# runs, seed 42), with the three changes the user asked for: 4 GPUs per job, 10 CPUs per GPU, and the baseline (SP)
# gsm8k and numina groups start from the lr 5e-4 SFT run instead of the lowest-eval-loss one (`sft_pick`, for GRPO
# stability: the SP SFT runs at 3e-3 diverged at 3B and the picker would take 1e-3 for gsm8k). The other four groups
# keep the picker (CompleteP gsm8k 3e-3, numina 3e-3, kodcode 1e-3; baseline kodcode 3e-4 by eval loss on 2026-11-12).
_L3P = PROFILES["llama3b_pli"]
PROFILES["llama3b_pli_grpo"] = dict(
    name="llama3b_pli_grpo", tag=_L3P["tag"], grpo_only=True, seeds=(None,),
    sft_pick={"gsm8k": {"baseline": "5e-4"}, "numina": {"baseline": "5e-4"}},
    out_root=_L3P["out_root"], link=False, widths=_L3P["widths"], depth=_L3P["depth"], template=_L3P["template"],
    # pli-c: only cses and pli carry the pli-short QOS. 2026-11-12: fairshare cses 0.074 vs pli 0.003; a 4-GPU 12h
    # test submission was estimated to start at once under cses, 3 days later under pli (ailab/jthompson: a week).
    account="cses", account_candidates=("cses", "pli"),
    sbatch_common="--partition=pli-c --account={account} --cpus-per-gpu=10",
    notes=("4 GPUs per job with the chain's per-device train batches (gsm8k 2, numina 1, kodcode 4), so gradient accumulation "
           "halves and the 128-completion optimizer step is unchanged. Each device handles 32 completions per step, which "
           "is the per-device load the chain's 2-GPU numina plan reached with generation_batch_size 64 (70.7 GB peak in the "
           "local worst-case probe, 80 GB cards); with 4 GPUs the default generation batch (128 = one round per optimizer "
           "step) gives the same 32 per device, so no generation_batch_size is set. Evals generate 8 completions per "
           "device (the HF default; a larger eval batch does not fit numina on 80 GB). No checkpoints at all (save_steps 1000000 > max_steps makes train_grpo.py switch "
           "checkpointing off): a finished run holds the final model (7 GB) and a top-level trainer_state.json. Time limits: see the "
           "comment on the profile's `time`."),
    pretrain=_L3P["pretrain"], sft=_L3P["sft"],
    grpo=dict(pdbs=_L3P["grpo"]["pdbs"], grid=_L3P["grpo"]["grid"],
              # Pre-measurement upper bounds (2026-11-12, the 64-GPU cap was full, so the 4-GPU probes were still
              # queued): a 4-GPU run is never slower than the chain's 2-GPU run, whose limits came from worst-case
              # local probes (random model, max-length completions): gsm8k 14h / 22h and kodcode 12h are kept; numina
              # runs exactly half the generation rounds and half the micro-steps of the 2-GPU plan (65.7 s/step ->
              # <= 33 s/step, 500 steps <= 4.6h, plus 6 evals of 32 rounds <= 1.8h) -> 10h.
              time={"gsm8k": {"completep": "14:00:00", "baseline": "22:00:00"},
                    "kodcode": {"completep": "12:00:00", "baseline": "12:00:00"},
                    "numina": {"completep": "14:00:00", "baseline": "14:00:00"}},
              # Measured by 4-GPU probes on pli-c (2026-11-12, jobs 17401198-200, real SFT checkpoints, evals at 8
              # completions per device): gsm8k 5.8 s/step at ~25-token completions and 5.8 min per eval (healthy run
              # ~6h CompleteP / ~9.6h baseline); numina 41.7 s/step (every batch reaches 1024 tokens) and 42 min per
              # eval (~10.4h); kodcode 21.3 s/step and 16.5 min per eval (~8h). A collapsed policy generates
              # max-length completions: gsm8k ~13.5 s/step and ~14 min per eval (~13.5h / ~22h), numina ~11.8h. The
              # learning rates that collapsed at widths 512-2048 (plus one octave for the baseline, whose optimum
              # drifts down with size) get the longer limits below. Jobs queued under the first limits (gsm8k 14h /
              # 22h everywhere, numina 10h) were cancelled and resubmitted with these.
              time_by_lr={"gsm8k": {"completep": {12: "18:00:00", 11: "18:00:00"},
                                    "baseline": {13: "23:59:00", 12: "23:59:00", 11: "23:59:00"}},
                          "numina": {"completep": {12: "16:00:00", 11: "16:00:00"},
                                     "baseline": {13: "16:00:00", 12: "16:00:00", 11: "16:00:00"}}},
              gres="--gres=gpu:4 --mem-per-gpu=60G",
              # no per_device_eval_batch_size: train_grpo.py does not forward it (evals run 8 completions per device),
              # and 32 would not fit the 3B numina eval on an 80 GB card (85-88 GB reserved in a local probe)
              extra={"save_steps": 1000000}),
)
# Seed replicate of the 3B GRPO sweep (2026-11-12): one more seed of every llama3b_pli_grpo run, as a comparison set.
# Same SFT aliases (hence the same starting checkpoints, including the pinned lr 5e-4 runs of the baseline gsm8k / numina
# groups), same 4 GPUs / 10 CPUs per GPU, grids, steps and limits; run names / W&B names carry `mlp4_10B_pli_s<seed>`
# (the sweep itself is seed 42). Its own `name` keeps configs, manifest and doc apart from the sweep's.
_L3G = PROFILES["llama3b_pli_grpo"]
PROFILES["llama3b_pli_grpo_seeds"] = dict(
    _L3G, name="llama3b_pli_grpo_seeds", grpo_tag="mlp4_10B_pli_s{seed}", seeds=(1,),
    notes=("One more seed of the 3B GRPO sweep (`llama3b_pli_grpo`, seed 42) from the SAME SFT checkpoints, for a seed-to-seed "
           "comparison at 3B. " + _L3G["notes"]),
)
# Instruction following on the 3B model (2026-11-13): SFT 3-LR sweep + GRPO pow2 sweep from the FINISHED 3B pretrains
# (`pretrain_done`, like width_sweep_wikisql), with the pipeline of the 3B gsm8k / kodcode runs: SFT as in llama3b_pli
# (2 GPUs, 8 CPUs per GPU, final model only), GRPO as in llama3b_pli_grpo (4 GPUs, 10 CPUs per GPU, no checkpoints,
# the picker chooses the SFT run with the lowest eval loss, seed 42 only). The user asked for the GRPO learning rates
# 2^-15..2^-11 and a single seed. Same tag as the 3B chain, so the runs sit next to gsm8k / numina / kodcode; its own
# `name` keeps configs, manifest and doc apart. CPUs per GPU differ between the two stages, so they are part of each
# stage's `gres` here instead of `sbatch_common`.
PROFILES["llama3b_pli_if"] = dict(
    name="llama3b_pli_if", tag=_L3P["tag"], tasks=("if",), pretrain_done=True,
    out_root=_L3P["out_root"], link=False, widths=_L3P["widths"], depth=_L3P["depth"], template=_L3P["template"],
    account="cses", account_candidates=("cses", "pli"),
    sbatch_common="--partition=pli-c --account={account}",
    notes=("Instruction following (allenai/IF_multi_constraints_upto5) on the 3B model, from the finished 3B pretrains. SFT: the "
           "IF sweeps' settings (1000 steps, batch 128, max_seq_length 1536, LR grid 1e-4 / 5e-4 / 1e-3, generation eval of 250 "
           "held-out prompts every 200 steps) on 2 GPUs with per-device batch 2 (3072 tokens per micro-batch, below the 4 x 1024 "
           "of the 3B kodcode SFT) and eval batch 8 as for the other long-sequence 3B tasks. GRPO: 1000 steps, ng 8, batch 128, "
           "prompts <= 512 and completions <= 1024 tokens, i.e. the shape of 3B numina, so the same per-device batch 1 on 4 GPUs "
           "(32 completions per device per step; numina peaked at 77 GB of 80 in the 4-GPU probe); learning rates 2^-15..2^-11, "
           "seed 42 only, the SFT run with the lowest eval loss is picked at job start, no checkpoints (final model only). "
           "Time limits are NOT from an IF probe (the local GPUs were in use by another user on 2026-11-13) but from the "
           "measured 3B runs: SFT trains ~1.1-1.6h at the gsm8k SFT token throughput and its 6 generation evals at twice "
           "kodcode's 512 new tokens add ~2.4-3.6h -> 8h; GRPO worst case (every completion 1024 tokens, as measured for numina: "
           "41.7 s/step, 42 min per eval of 500 prompts) is 11.6h + 5 evals 3.5h + start-up / W&B ~0.5h = 15.6h -> 19h. Healthy "
           "IF completions were ~110-170 tokens at width 2048, so most runs should finish well inside that."),
    pretrain=_L3P["pretrain"],
    sft=dict(pdbs={"if": {3072: 2}}, time={"if": "08:00:00"},
             gres="--gres=gpu:2 --cpus-per-gpu=8 --mem-per-gpu=60G", extra={"save_strategy": "no"},
             extra_by_task={"if": {"per_device_eval_batch_size": 8}}),
    grpo=dict(pdbs={"if": {3072: 1}}, grid={"if": {3072: (15, 11)}},
              time={"if": {"completep": "19:00:00", "baseline": "19:00:00"}},
              gres="--gres=gpu:4 --cpus-per-gpu=10 --mem-per-gpu=60G",
              extra={"save_steps": 1000000}),
)
# One more learning rate of the 3B instruction-following sweep (2026-11-16): the baseline's best reward sat at the lowest
# rate of its grid (2^-15), so the user asked for 2^-16 for that arm. A GRPO-only run with the chain's own run name and
# seed (42, run_grpo.sh's default; no `seed` key, as in the sweep), from the same SFT alias (picker over the same three
# candidates, which chose lr 1e-4), same 4 GPUs / 10 CPUs per GPU and settings. Time limit from the sweep's measured
# wall times: baseline 2^-15 / 2^-14 took 12.1h / 11.7h (the fully truncated runs 14.7-15.8h) -> 16h.
_L3I = PROFILES["llama3b_pli_if"]
PROFILES["llama3b_pli_if_sp_lr16"] = dict(
    _L3I, name="llama3b_pli_if_sp_lr16", grpo_only=True, seeds=(None,), arms=("baseline",),
    notes=("Instruction following on the 3B model, baseline arm only: the learning rate 2^-16, one octave below the grid of "
           "`llama3b_pli_if` (2^-15..2^-11), whose best baseline reward was at its lowest rate. Same SFT alias (the picker "
           "chose the lr 1e-4 SFT run), seed 42 and settings as that sweep; 1000 steps, final model only. Time limit 16h "
           "from the sweep's measured 11.7-12.1h for the two healthy baseline runs."),
    grpo=dict(_L3I["grpo"], grid={"if": {3072: (16, 16)}}, time={"if": {"baseline": "16:00:00"}}),
)
# GRPO-only seed replicates of the width_sweep chain (2026-11-09): more seeds per (task, arm, width, lr) from the SAME
# SFT checkpoints (the sft_best_mlp4_10B_* aliases), so that seed variability can be separated from width/transfer
# effects. Nothing is pretrained or fine-tuned; every job is an independent GRPO run with its own `seed`
# (HF/TRL: training RNG, sampling of completions AND the prompt order, since TRL's RepeatSampler is seeded from
# args.seed; the eval holdout split uses the fixed _SPLIT_SEED and is identical across seeds). Run names / W&B
# names carry `mlp4_10B_s<seed>`; the original runs are seed 42 (run_grpo.sh default).
_WS = PROFILES["width_sweep"]
PROFILES["width_sweep_seeds"] = dict(
    name="mlp4_10B_seeds", tag=_WS["tag"], grpo_tag="mlp4_10B_s{seed}", seeds=(1, 2), grpo_only=True,
    out_root=_WS["out_root"], link=True, widths=_WS["widths"], depth=_WS["depth"], template=_WS["template"],
    # pli-c: only cses and pli carry the pli-short QOS; cses has ~28x pli's fairshare (`--account pli` to override).
    account="cses", account_candidates=("cses", "pli"),
    sbatch_common="--partition=pli-c --account={account} --cpus-per-gpu=8",
    notes=("4 GPUs per run (the job-size priority factor favours larger allocations; PriorityWeightJobSize=10000, "
           "PriorityFavorSmall=no) with the per-device batches of the 2-GPU originals, so gradient accumulation halves "
           "and the 128-completion optimizer step is unchanged. Time limits are the measured 2-GPU wall times halved "
           "plus ~40%: gsm8k CompleteP 2.6h -> 2.5h (collapsed lr 2^-11: 6.5h -> 5h), baseline 3.8-4.3h -> 3.5h "
           "(collapsed 2^-12/2^-11: 10.4h -> 8h), numina <= 5.2h -> 4h, kodcode <= 4h -> 4h. Only the newest checkpoint "
           "is kept and it holds model weights + trainer_state.json only (save_total_limit 1, save_only_model), since "
           "the seed study needs the eval history, not resumability."),
    pretrain=_WS["pretrain"], sft=_WS["sft"],
    grpo=dict(pdbs=_WS["grpo"]["pdbs"],
              grid={t: {w: (16, 11) for w in _WS["widths"]} for t in TASKS},
              time={"gsm8k": {"completep": "02:30:00", "baseline": "03:30:00"},
                    "kodcode": {"completep": "04:00:00", "baseline": "04:00:00"},
                    "numina": {"completep": "04:00:00", "baseline": "04:00:00"}},
              # per-lr overrides (key: n of 2^-n) for the learning rates whose runs collapse to max-length completions
              time_by_lr={"gsm8k": {"completep": {11: "05:00:00"}, "baseline": {12: "08:00:00", 11: "08:00:00"}}},
              gres="--gres=gpu:4 --mem-per-gpu=60G",
              extra={"save_total_limit": 1, "save_only_model": "True"}),
)
# GRPO clipping-coefficient (epsilon) sweep on the width_sweep chain's SFT checkpoints (2026-11-15): the mlp4_10B
# counterpart of scripts/gen_grpo_clip_sweep.py (which is tied to the pre-fix checkpoints). GRPO-only, numina + kodcode,
# seeds 42 and 1 (both spelled out in the run tag), mu = 4 optimizer steps per generation batch, one LR per
# (task, arm, width) (`clip.lr_pow2`) and the clip grid `clip.eps_pow2` in place of the LR grid.
PROFILES["width_sweep_clip"] = dict(
    name="mlp4_10B_clip", tag=_WS["tag"], grpo_tag="mlp4_10B_s{seed}", seeds=(42, 1), grpo_only=True,
    tasks=("numina", "kodcode"),
    clip=dict(num_iterations=4, eps_pow2=(-6, -4, -2, 0),
              lr_pow2={"numina": {"completep": {512: 13, 1024: 13, 2048: 13}, "baseline": {512: 13, 1024: 14, 2048: 14}},
                       "kodcode": {"completep": {512: 13, 1024: 13, 2048: 13}, "baseline": {512: 13, 1024: 14, 2048: 14}}}),
    out_root=_WS["out_root"], link=True, widths=_WS["widths"], depth=_WS["depth"], template=_WS["template"],
    account="cses", account_candidates=("cses", "pli"),
    sbatch_common="--partition=pli-c --account={account} --cpus-per-gpu=8",
    notes=("Learning rates follow the rule of the earlier clip sweeps, applied to this chain's LR sweep (late eval reward, "
           "mean over seeds 42 / 1 / 2, lr 2^-16..2^-11). CompleteP: ONE lr at all widths, the 512 optimum when it is also "
           "the 1024 optimum (it is, for both tasks) -> 2^-13 everywhere; the LR-sweep optima are 2^-13 / 2^-13 / 2^-12 on "
           "numina and 2^-13 at every width on kodcode, and the earlier matched-lr control showed that the mu = 1 optimum "
           "one octave up at 2048 is the wrong lr at mu = 4. Baseline: the per-width LR-sweep optimum, 2^-13 / 2^-14 / "
           "2^-14 on both tasks. The grid is every other octave of 2^-6..2^0, as in the earlier clip sweeps. 4 GPUs per run "
           "with the per-device batches of the LR sweep (128 completions per optimizer step). Time limit 4h: the mu = 1 "
           "twins took 2.1-3.3h of training on 4 GPUs plus ~0.4h of startup, final eval and W&B teardown; in the earlier "
           "clip sweeps a mu = 4 run took 0.65-0.85x its twin when healthy and up to 1.0x when it collapsed to max-length "
           "completions (the unclipped eps = 1 runs), never more. One model-only checkpoint is kept (save_total_limit 1, "
           "save_only_model) plus the final model."),
    pretrain=_WS["pretrain"], sft=_WS["sft"],
    grpo=dict(pdbs=_WS["grpo"]["pdbs"],
              time={"numina": {"completep": "04:00:00", "baseline": "04:00:00"},
                    "kodcode": {"completep": "04:00:00", "baseline": "04:00:00"}},
              gres="--gres=gpu:4 --mem-per-gpu=60G",
              extra={"save_total_limit": 1, "save_only_model": "True"}),
)
# WikiSQL on the width_sweep chain (2026-11-11): SFT 3-LR sweep + GRPO pow2 sweep from the FINISHED mlp4_10B pretrains.
# `pretrain_done` makes stage 1 verify train_results.json in each pretrain dir instead of submitting, so SFT has no
# dependency and GRPO depends (afterany) on its 3 SFT jobs as usual. Same tag / run-dir root / alias names as the chain
# (the runs sit next to gsm8k/numina/kodcode and plot_grpo_mlp4_lr_transfer.py picks them up); its own `name` keeps
# configs, manifest and doc apart from docs/mlp4_10B_chain*. pli-c under cses with 4 GPUs per job: on 2026-11-11 a
# 4-GPU 3h test submission was estimated to start the same evening (2-GPU: next day; ailab under jthompson: +8 days).
PROFILES["width_sweep_wikisql"] = dict(
    name="mlp4_10B_wikisql", tag=_WS["tag"], tasks=("wikisql",), pretrain_done=True,
    out_root=_WS["out_root"], link=True, widths=_WS["widths"], depth=_WS["depth"], template=_WS["template"],
    account="cses", account_candidates=("cses", "pli"),
    sbatch_common="--partition=pli-c --account={account} --cpus-per-gpu=8",
    notes=("4 GPUs per job (job-size priority factor; the 64-GPU pli-short cap is shared with the seed replicates) with the "
           "per-device batches of the old 2-GPU wikisql sweeps (SFT 32/32/16, GRPO 8/8/4 at widths 512/1024/2048), so only "
           "the gradient accumulation changes (SFT 256-sample batch, GRPO 128 completions per optimizer step). SFT LR grid "
           "{1e-4, 5e-4, 1e-3} at every width (the old sweeps ran it at 512/1024 and only 5e-4 at 2048), 1000 steps. GRPO "
           "grid 2^-17..2^-11 at every width (old optima: CompleteP 2^-13 at all widths, baseline 2^-14/2^-14/2^-15; 2^-11 "
           "collapsed everywhere, 2^-12 at 2048 and at 512 baseline), 3000 steps. Time limits from the old 2-GPU wall times "
           "x ~0.7 (the 4-GPU seed runs took 0.67x): SFT 25 min -> 1h; GRPO healthy 2.4-3.1h -> 4h, collapsed 2^-12/2^-11 "
           "5.8-11.5h -> 10h. GRPO keeps one model-only checkpoint (save_total_limit 1, save_only_model) plus the final model."),
    pretrain=_WS["pretrain"],
    sft=dict(pdbs={"wikisql": {512: 32, 1024: 32, 2048: 16}}, time={"wikisql": "01:00:00"},
             gres="--gres=gpu:4 --mem-per-gpu=60G", extra={"save_total_limit": 1}),
    grpo=dict(pdbs={"wikisql": {512: 8, 1024: 8, 2048: 4}},
              grid={"wikisql": {512: POW2_LARGE, 1024: POW2_LARGE, 2048: POW2_LARGE}},
              time={"wikisql": {"completep": "04:00:00", "baseline": "04:00:00"}},
              time_by_lr={"wikisql": {"completep": {12: "10:00:00", 11: "10:00:00"},
                                      "baseline": {12: "10:00:00", 11: "10:00:00"}}},
              gres="--gres=gpu:4 --mem-per-gpu=60G",
              extra={"save_total_limit": 1, "save_only_model": "True"}),
)
# GRPO-only seed replicates of the wikisql chain (2026-11-11), like width_sweep_seeds: seeds 1 and 2 of every (arm, width,
# lr) from the SAME SFT aliases. The wikisql SFT jobs were still queued at submission, so each group's jobs depend afterany on
# its 3 SFT jobs, read from the chain manifest (`sft_manifest`). Every job gets a flat 4h limit: the long 2^-12 / 2^-11 runs
# are collapsed policies (max-length completions), which the user chose not to pay for; a wall-time kill leaves the last
# model-only checkpoint with its trainer_state.json (evals so far) and the run reads as collapsed/incomplete.
_WWS = PROFILES["width_sweep_wikisql"]
PROFILES["width_sweep_wikisql_seeds"] = dict(
    name="mlp4_10B_wikisql_seeds", tag=_WWS["tag"], grpo_tag="mlp4_10B_s{seed}", seeds=(1, 2), grpo_only=True,
    tasks=("wikisql",), sft_manifest=os.path.join(REPO, "docs", "mlp4_10B_wikisql_chain_manifest.json"),
    out_root=_WWS["out_root"], link=True, widths=_WWS["widths"], depth=_WWS["depth"], template=_WWS["template"],
    account="cses", account_candidates=("cses", "pli"),
    sbatch_common=_WWS["sbatch_common"],
    notes=("Seeds 1 and 2 of the wikisql GRPO sweep (the chain's runs are seed 42), same SFT aliases, same per-device batches "
           "(8/8/4) and 4 GPUs. Every job has a 4h limit: healthy wikisql runs took 2.4-3.1h on 2 GPUs (~2.1h on 4), and the "
           "2^-12 / 2^-11 runs that need longer are collapsed policies generating max-length completions, deliberately not "
           "funded. Jobs depend afterany on the chain's 3 SFT jobs of their group (`sft_manifest`)."),
    pretrain=_WWS["pretrain"], sft=_WWS["sft"],
    grpo=dict(pdbs=_WWS["grpo"]["pdbs"], grid=_WWS["grpo"]["grid"],
              time={"wikisql": {"completep": "04:00:00", "baseline": "04:00:00"}},
              gres=_WWS["grpo"]["gres"], extra=_WWS["grpo"]["extra"]),
)
# ----------------------------------------------------------------------------- 2026-11-16: wikisql + if at every size, 2 seeds
# User request (2026-11-16): WikiSQL and instruction-following SFT + GRPO on the mlp4 pretrains at every size (widths
# 512 / 1024 / 2048 and the 3B model), two seeds (42 and 1) per GRPO learning rate, nothing that already ran repeated.
# SFT protocol: baseline = the light 3-LR sweep at every size (the picker takes the lowest eval loss); CompleteP = ONE
# learning rate at every size, the best one at width 512 (wikisql: 1e-3, eval loss 0.1857 vs 0.1880 at 5e-4). All of these
# run under the `pli` account at the user's request (lower priority than cses: fairshare 0.003 vs 0.075; a 4-GPU 10h test
# submission was estimated ~34h later under pli).
#
# wikisql, widths 512-2048, measured on 4 GPUs by the width_sweep_wikisql chain: healthy runs 1h30-1h51, 2^-13 up to
# 2h45, 2^-12 2h17-5h32, 2^-11 5h28-6h04 (collapsed policies generate max-length completions). Limits = those x ~1.25.
_WIKISQL_TIME = dict(time={"wikisql": {"completep": "02:30:00", "baseline": "02:30:00"}},
                     time_by_lr={"wikisql": {a: {13: "03:30:00", 12: "07:30:00", 11: "07:30:00"} for a in ARMS}})
# (a) Seed 1 of the wikisql sweep where the chain's seed-42 runs already follow the protocol: baseline at all three
# widths and CompleteP at 512 (its alias is the 1e-3 SFT run). Same aliases and run names as width_sweep_wikisql_seeds,
# whose seed-1 / seed-2 jobs were cancelled on 2026-11-12: the one seed-1 run that finished then (CompleteP 512, 2^-17)
# is kept (`skip_done`), the six cancelled partial dirs of that group were moved to <out_root>/archive first.
PROFILES["width_sweep_wikisql_seed1"] = dict(
    _WWS, name="mlp4_10B_wikisql_seed1", grpo_tag="mlp4_10B_s{seed}", seeds=(1,), grpo_only=True, skip_done=True,
    points_by_arm={"completep": (512,)}, account="cses",
    notes=("Seed 1 of the wikisql GRPO sweep (the chain's runs are seed 42) for the groups whose seed-42 runs already follow the "
           "2026-11-16 SFT protocol: baseline at widths 512 / 1024 / 2048 (3-LR SFT sweep, lowest eval loss) and CompleteP at "
           "512 (its best SFT rate, 1e-3). CompleteP at 1024 / 2048 is in `width_sweep_wikisql_cpsft` instead, because the "
           "chain started those from the 5e-4 SFT run. Same SFT aliases, per-device batches (8/8/4) and 4 GPUs as the chain; "
           "limits from the chain's measured wall times x ~1.25 (2^-12 / 2^-11 get 7h30, enough for a collapsed run to finish). "
           "The CompleteP 512 run at 2^-17 finished on 2026-11-12 before the first seed launch was cancelled and is kept. "
           "Submitted under account pli at the user's request; the jobs still pending on 2026-11-18 were moved to cses (scontrol update), also at their request."),
    grpo=dict(_WWS["grpo"], **_WIKISQL_TIME),
)
# (b) CompleteP at 1024 / 2048 from the SFT rate that is best at 512 (1e-3). The chain's runs at these widths started
# from the 5e-4 SFT run (lowest eval loss at that width: 0.1677 vs 0.1733 at 1024, 0.1508 vs 0.1656 at 2048), which is
# not the protocol above, so both seeds are new runs here from the EXISTING 1e-3 SFT runs (no SFT job). A new GRPO tag
# gives them their own alias (sft_best_mlp4_10B_sft1e-3_wikisql_<width>_completep) and run names; `sft_tag` /
# `pretrain_tag` keep the names of the SFT and pretrain runs they start from. seeds (None, 1): the seed-42 runs carry the
# bare tag (the chain convention), seed 1 carries `_s1`.
PROFILES["width_sweep_wikisql_cpsft"] = dict(
    _WWS, name="mlp4_10B_wikisql_cpsft1e-3", tag="mlp4_10B_sft1e-3", pretrain_tag=_WS["tag"], sft_tag=_WS["tag"],
    grpo_tag="mlp4_10B_sft1e-3_s{seed}", seeds=(None, 1), grpo_only=True,
    arms=("completep",), widths=(1024, 2048), sft_pick={"wikisql": {"completep": "1e-3"}}, account="cses",
    notes=("WikiSQL GRPO for CompleteP at widths 1024 / 2048 from the SFT run at lr 1e-3, the rate that is best at width 512 "
           "(the user's 2026-11-16 protocol: CompleteP uses the 512-best SFT rate at every size). The `mlp4_10B` chain started "
           "these widths from the 5e-4 SFT run (lowest eval loss at that width); those runs are kept under their names. "
           "No SFT job: the 1e-3 SFT runs of the chain's sweep are reused (`sft_pick`, `sft_tag`). Seeds 42 (bare tag) and 1 "
           "(`_s1`), learning rates 2^-17..2^-11, 3000 steps, per-device batch 8 / 4, 4 GPUs. Limits from the chain's measured "
           "CompleteP wall times x ~1.25. Submitted under account pli at the user's request; the jobs still pending on 2026-11-18 were moved to cses (scontrol update), also at their request."),
    grpo=dict(_WWS["grpo"], **_WIKISQL_TIME),
)
# (c) WikiSQL on the 3B model: SFT (baseline 3-LR sweep, CompleteP 1e-3 only) + GRPO 2^-17..2^-11, seed 42 by the chain
# profile and seed 1 by the GRPO-only profile behind the chain's SFT jobs. Not probed (no 3B wikisql SFT checkpoint
# exists yet); limits are scaled from measured runs:
#   SFT   3B gsm8k SFT (3000 steps of 256 x <=512 tokens + 6 generation evals, 2 GPUs) took 2h07-2h19; wikisql is 1000
#         steps of the same batch shape + 2 evals of 1000 prompts -> ~1-1.3h -> 2h30 (generous: a failed SFT run leaves
#         its GRPO group without a candidate). Per-device batch 8 and the default eval batch 32, as 3B gsm8k SFT.
#   GRPO  the 3B / width-2048 wall-time ratio on 4 GPUs is ~3.0 (gsm8k CompleteP 4h55 vs 1h45, baseline 7h25 vs 2h36,
#         collapsed 20h30 vs 6h54), generation-bound and ~linear in depth. wikisql at 2048 took 1h40-1h51 healthy and up
#         to 6h04 collapsed -> ~5.5h healthy (limit 8h) and ~18h collapsed (limit 23:59) for the rates that collapsed
#         at 2048 (2^-12, 2^-11) plus, for the baseline, one octave more (its stable range shrinks with size). Per-device
#         batch 4 (4 x 384 tokens per micro-batch = gsm8k's 2 x 768, which fits; 32 completions per device per step).
#         One model-only checkpoint is kept while training so that a wall-time kill leaves the eval history
#         (trainer_state.json); a finished run removes it and holds the final model only.
PROFILES["llama3b_pli_wikisql"] = dict(
    name="llama3b_pli_wikisql", tag=_L3P["tag"], tasks=("wikisql",), pretrain_done=True,
    out_root=_L3P["out_root"], link=False, widths=_L3P["widths"], depth=_L3P["depth"], template=_L3P["template"],
    account="pli", account_candidates=("cses", "pli"),
    sbatch_common="--partition=pli-c --account={account}",
    sft_grid_by_arm={"wikisql": {"completep": ["1e-3"]}},
    notes=("WikiSQL on the 3B model from the finished 3B pretrains. SFT (1000 steps, batch 256, 2 GPUs, final model only): the "
           "baseline runs the 3-LR sweep 1e-4 / 5e-4 / 1e-3 and GRPO starts from the lowest eval loss; CompleteP runs a single "
           "SFT at lr 1e-3, the rate that is best at width 512 (the user's protocol: the 512-best CompleteP SFT rate at every "
           "size). GRPO: 2^-17..2^-11 as at the smaller widths, 3000 steps, ng 8, batch 128, per-device batch 4 on 4 GPUs, "
           "seed 42 here and seed 1 in `llama3b_pli_wikisql_seeds`. Limits are scaled from measured runs, not probed: SFT "
           "2h30 (3B gsm8k SFT, three times the steps, took 2h07-2h19); GRPO 8h for the rates expected to stay healthy "
           "(width-2048 wall time 1h40-1h51 x the 3B / 2048 ratio ~3.0 of the gsm8k runs = ~5.5h) and 23:59 for 2^-12 / 2^-11 "
           "(baseline also 2^-13), where a collapsed run would need ~18h. One model-only checkpoint is kept while training "
           "(removed when the run finishes) so a wall-time kill leaves the eval history. Account pli at the user's request "
           "(lower priority than cses)."),
    pretrain=_L3P["pretrain"],
    sft=dict(pdbs={"wikisql": {3072: 8}}, time={"wikisql": "02:30:00"},
             gres="--gres=gpu:2 --cpus-per-gpu=8 --mem-per-gpu=60G", extra={"save_strategy": "no"}),
    grpo=dict(pdbs={"wikisql": {3072: 4}}, grid={"wikisql": {3072: POW2_LARGE}},
              time={"wikisql": {"completep": "08:00:00", "baseline": "08:00:00"}},
              time_by_lr={"wikisql": {"completep": {12: "23:59:00", 11: "23:59:00"},
                                      "baseline": {13: "23:59:00", 12: "23:59:00", 11: "23:59:00"}}},
              gres="--gres=gpu:4 --cpus-per-gpu=10 --mem-per-gpu=60G",
              extra={"save_total_limit": 1, "save_only_model": "True"}),
)
_L3W = PROFILES["llama3b_pli_wikisql"]
PROFILES["llama3b_pli_wikisql_seeds"] = dict(
    _L3W, name="llama3b_pli_wikisql_seeds", grpo_only=True, grpo_tag="mlp4_10B_pli_s{seed}", seeds=(1,),
    sft_manifest=os.path.join(REPO, "docs", "llama3b_pli_wikisql_chain_manifest.json"),
    notes=("Seed 1 of the 3B wikisql GRPO sweep (`llama3b_pli_wikisql`, seed 42) from the same SFT aliases, with the same "
           "resources and limits; each group waits (afterany) for that chain's SFT jobs. " + _L3W["notes"]),
)
# (d) Instruction following at widths 512 / 1024 / 2048 on the mlp4_10B pretrains (the earlier IF runs at these widths
# are pre-fix checkpoints). BASELINE ARM ONLY for now: SFT 3-LR sweep (1e-4 / 5e-4 / 1e-3, the IF sweeps' settings) and
# GRPO 2^-16..2^-11 (the 3B baseline grid), seed 42 by the chain profile and seed 1 by the GRPO-only profile. The
# CompleteP arm has its own profiles, (f) below, so that this one's manifest stays intact. Measured on 2 GPUs by the pre-fix sweeps (generation-bound, so the same at every width): SFT 49-54 min
# -> 1h15 on 4 GPUs; GRPO 4h41-4h52 healthy, 6h02-6h55 fully truncated; 4-GPU runs take ~0.7x -> ~3.3h / ~4.8h ->
# 5h, and 6h30 for the rates that truncated at 3B (2^-13 and above for the baseline).
_IF_SP = dict(
    tag=_WS["tag"], tasks=("if",), arms=("baseline",), pretrain_done=True,
    out_root=_WS["out_root"], link=True, widths=_WS["widths"], depth=_WS["depth"], template=_WS["template"],
    account="cses", account_candidates=("cses", "pli"),
    sbatch_common="--partition=pli-c --account={account} --cpus-per-gpu=8",
    pretrain=_WS["pretrain"],
    sft=dict(pdbs={"if": {512: 16, 1024: 16, 2048: 8}}, time={"if": "01:15:00"},
             gres="--gres=gpu:4 --mem-per-gpu=60G", extra={"save_total_limit": 1}),
    grpo=dict(pdbs={"if": {512: 16, 1024: 16, 2048: 8}}, grid={"if": {w: (16, 11) for w in _WS["widths"]}},
              time={"if": {"completep": "05:00:00", "baseline": "05:00:00"}},
              time_by_lr={"if": {"completep": {12: "06:30:00", 11: "06:30:00"},
                                 "baseline": {13: "06:30:00", 12: "06:30:00", 11: "06:30:00"}}},
              gres="--gres=gpu:4 --mem-per-gpu=60G",
              extra={"save_total_limit": 1, "save_only_model": "True"}),
)
PROFILES["width_sweep_if_sp"] = dict(
    _IF_SP, name="mlp4_10B_if_sp",
    notes=("Instruction following (allenai/IF_multi_constraints_upto5) at widths 512 / 1024 / 2048 from the finished mlp4_10B "
           "pretrains, baseline arm. SFT: the IF sweeps' settings (1000 steps, batch 128, max_seq_length 1536, generation "
           "eval of 250 held-out prompts every 200 steps), LR sweep 1e-4 / 5e-4 / 1e-3, per-device batch 16 / 16 / 8 and eval "
           "batch 12 as in the pre-fix sweeps, 4 GPUs. GRPO: 1000 steps, ng 8, batch 128, prompts <= 512 and completions "
           "<= 1024 tokens, learning rates 2^-16..2^-11, per-device batch 16 / 16 / 8 on 4 GPUs, seed 42 here and seed 1 in "
           "`width_sweep_if_sp_seeds`; each job starts from the SFT run with the lowest eval loss. Limits from the pre-fix "
           "2-GPU runs (SFT 49-54 min; GRPO 4h41-4h52 healthy, up to 6h55 fully truncated) x ~0.7 for 4 GPUs x ~1.35. One "
           "model-only checkpoint while training, final model only when finished. The CompleteP arm is not in this profile. "
           "Submitted under account pli at the user's request; the jobs still pending on 2026-11-18 were moved to cses (scontrol update), also at their request."),
)
PROFILES["width_sweep_if_sp_seeds"] = dict(
    _IF_SP, name="mlp4_10B_if_sp_seeds", grpo_only=True, grpo_tag="mlp4_10B_s{seed}", seeds=(1,),
    sft_manifest=os.path.join(REPO, "docs", "mlp4_10B_if_sp_chain_manifest.json"),
    notes=("Seed 1 of the baseline instruction-following GRPO sweep at widths 512 / 1024 / 2048 (`width_sweep_if_sp`, seed "
           "42) from the same SFT aliases, with the same resources and limits; each group waits (afterany) for that chain's "
           "3 SFT jobs. Submitted under account pli at the user's request; the jobs still pending on 2026-11-18 were moved to cses (scontrol update), also at their request."),
)
# (e) Seed 1 of the 3B instruction-following sweep, baseline arm: 2^-16..2^-11 (the sweep's 2^-15..2^-11 plus the 2^-16
# of llama3b_pli_if_sp_lr16), same SFT alias (the picker chose lr 1e-4). Measured seed-42 wall times: 11h41-12h07 for
# the two healthy runs (2^-15, 2^-14) -> 16h; 14h42-15h11 for the truncated ones (2^-13..2^-11) -> 19h. The CompleteP
# arm at 3B is (g) below.
PROFILES["llama3b_pli_if_seeds"] = dict(
    _L3I, name="llama3b_pli_if_seeds", grpo_only=True, grpo_tag="mlp4_10B_pli_s{seed}", seeds=(1,), arms=("baseline",),
    account="pli",
    notes=("Seed 1 of the 3B instruction-following GRPO sweep for the baseline arm (seed 42: `llama3b_pli_if` 2^-15..2^-11 and "
           "`llama3b_pli_if_sp_lr16` 2^-16), from the same SFT alias (lr 1e-4 SFT run) with the same settings: 1000 steps, 4 GPUs, "
           "10 CPUs per GPU, final model only. Limits from the seed-42 wall times: 16h for 2^-16..2^-14 (healthy runs took "
           "11h41-12h07), 19h for 2^-13..2^-11 (truncated runs took 14h42-15h11). Account pli at the user's request (lower "
           "priority than cses)."),
    grpo=dict(_L3I["grpo"], grid={"if": {3072: (16, 11)}}, time={"if": {"baseline": "16:00:00"}},
              time_by_lr={"if": {"baseline": {13: "19:00:00", 12: "19:00:00", 11: "19:00:00"}}}),
)
# (f) The CompleteP arm of (d), 2026-11-17: the user set its SFT rate to 5e-4 at every width (first named 2^-13; 1e-4 was
# the worst CompleteP rate in every IF SFT sweep and 5e-4 the best: pre-fix 512 2.58 vs 2.19, 1024 2.41 vs 2.02, 3B
# 2.10 vs 1.82, and the 3B CompleteP GRPO runs started from the 5e-4 SFT run). One SFT run per width, so each GRPO
# alias has a single candidate. Same resources and limits as (d); its SFT jobs took 41-47 min on 4 GPUs.
_IF_CP = dict(_IF_SP, arms=("completep",), sft_grid_by_arm={"if": {"completep": ["5e-4"]}})
PROFILES["width_sweep_if_cp"] = dict(
    _IF_CP, name="mlp4_10B_if_cp",
    notes=("Instruction following (allenai/IF_multi_constraints_upto5) at widths 512 / 1024 / 2048 from the finished mlp4_10B "
           "pretrains, CompleteP arm. SFT: ONE run per width at lr 5e-4 (the user's choice, 2026-11-17: the best CompleteP "
           "rate in every earlier IF sweep and the rate the 3B CompleteP runs started from), the IF sweeps' settings (1000 "
           "steps, batch 128, max_seq_length 1536, generation eval of 250 held-out prompts every 200 steps), per-device "
           "batch 16 / 16 / 8, 4 GPUs. GRPO: 1000 steps, ng 8, batch 128, prompts <= 512 and completions <= 1024 tokens, "
           "learning rates 2^-16..2^-11, per-device batch 16 / 16 / 8 on 4 GPUs, seed 42 here and seed 1 in "
           "`width_sweep_if_cp_seeds`. Limits as for the baseline arm (`width_sweep_if_sp`, whose SFT jobs took 41-47 min): "
           "SFT 1h15, GRPO 5h, 6h30 for 2^-12 / 2^-11. One model-only checkpoint while training, final model only when "
           "finished. Submitted under account pli at the user's request; the jobs still pending on 2026-11-18 were moved to cses (scontrol update), also at their request."),
)
PROFILES["width_sweep_if_cp_seeds"] = dict(
    _IF_CP, name="mlp4_10B_if_cp_seeds", grpo_only=True, grpo_tag="mlp4_10B_s{seed}", seeds=(1,),
    sft_manifest=os.path.join(REPO, "docs", "mlp4_10B_if_cp_chain_manifest.json"),
    notes=("Seed 1 of the CompleteP instruction-following GRPO sweep at widths 512 / 1024 / 2048 (`width_sweep_if_cp`, seed "
           "42) from the same SFT runs (lr 5e-4), with the same resources and limits; each group waits (afterany) for that "
           "chain's SFT job. Submitted under account pli at the user's request; the jobs still pending on 2026-11-18 were moved to cses (scontrol update), also at their request, and the five width-2048 jobs still pending on 2026-11-19 (2^-15..2^-11) back to pli."),
)
# (g) Seed 1 of the 3B instruction-following sweep, CompleteP arm: the sweep's 2^-15..2^-11 from the same SFT alias (the
# lr 5e-4 SFT run, which is also the rate the user set for this arm). Seed-42 wall times: 12h37-14h04 for 2^-15..2^-13,
# 15h45-15h49 for 2^-12 / 2^-11 -> the sweep's 19h limit for all five.
PROFILES["llama3b_pli_if_cp_seeds"] = dict(
    _L3I, name="llama3b_pli_if_cp_seeds", grpo_only=True, grpo_tag="mlp4_10B_pli_s{seed}", seeds=(1,), arms=("completep",),
    account="pli",
    notes=("Seed 1 of the 3B instruction-following GRPO sweep for the CompleteP arm (seed 42: `llama3b_pli_if`, 2^-15..2^-11), "
           "from the same SFT alias (lr 5e-4 SFT run) with the same settings: 1000 steps, 4 GPUs, 10 CPUs per GPU, final model "
           "only. Limit 19h as in the sweep (seed-42 runs took 12h37-15h49). Account pli at the user's request (lower "
           "priority than cses)."),
)
# Depth transfer at a FIXED width (2026-11-12): CompleteP vs baseline at width 256, depths 8 / 16 / 32 / 48, 5B pretrain tokens,
# gsm8k SFT at the arm's pretrain LR (one run per group) and gsm8k GRPO 2^-16..2^-11. `axis: depth` makes every per-point table
# below keyed by depth; run names carry both width and depth, SFT aliases are sft_best_<tag>_gsm8k_256_depth<d>_<arm>.
_DEPTHS = (8, 16, 32, 48)
PROFILES["depth_sweep"] = dict(
    name="mlp4_5B_depth", tag="mlp4_5B_depth", axis="depth", width=256, depths=_DEPTHS, depth=None,
    out_root=os.path.join(REPO, "outputs"), link=False, template="meta-llama/Llama-3.2-1B",
    tasks=("gsm8k",), token_budget=5_000_000_000,
    # Pretrain LRs chosen by the user: CompleteP eta0 1e-3 at every depth (alpha = 1 depth-muP: residual branches x 1/L, no
    # depth factor on the hidden LR), baseline lowered with depth. SFT uses the same LR as the pretrain of its arm / depth.
    pretrain_lr={"completep": {d: "1e-3" for d in _DEPTHS},
                 "baseline": {8: "5e-4", 16: "3e-4", 32: "1e-4", 48: "5e-5"}},
    sft_lr="pretrain",
    account="cses", account_candidates=("cses", "pli"),
    sbatch_common="--partition=pli-c --account={account} --cpus-per-gpu=8",
    notes=("Width 256 with the Llama-3.2-1B template keeps 32 query heads x head_dim 64 / 8 KV heads (a 2048-wide attention block, "
           "as at every width of the width sweep) and a 1024-wide MLP (mlp_ratio 4); base_hidden_size stays 512, so CompleteP's "
           "width multipliers are those of a model narrower than the base. Pretrain: 5B FineWeb-Edu tokens = 9537 steps of 256 x 2048, "
           "warmup 500, cosine to 0.1, CompleteP wd 1100 / 9537 = 0.11534 (the chain's wd x steps rule), baseline wd 0.1; one segment "
           "per run, 2 checkpoints kept. SFT: gsm8k only, 3000 steps, batch 256, a single run per (arm, depth) at the pretrain LR. "
           "GRPO: gsm8k 2^-16..2^-11, 3000 (CompleteP) / 5000 (baseline) steps, ng 8, batch 128, model-only checkpoints, 1 kept. "
           "4 GPUs per job on pli-c under cses (the 64-GPU pli-short cap is shared with the other chains). Time limits grow with depth: "
           "local 1-GPU probes (2026-11-12) measured pretrain 5.8 -> 8.3 s/step and worst-case GRPO 5.3 -> 26.9 s/step from depth 8 "
           "to 48, i.e. GRPO wall time is generation-bound and ~linear in depth. Healthy-run limits are ~1.35x the estimate; "
           "collapse-edge GRPO runs (CompleteP 2^-11, baseline 2^-12 / 2^-11) that would need more than a day at depths 32 / 48 "
           "are capped at 23:59 and read as collapsed if killed."),
    # Local 1-GPU probes 2026-11-12 (pdbs 8, 30 steps): 5.8 s/step at depth 8 (82M params, 25 GB peak), 8.3 s/step at depth
    # 48 (166M, 27 GB) -> ~3.8h / ~5.5h on 4 GPUs for 9537 steps; limits = estimate x ~1.35.
    pretrain=dict(pdbs={d: 8 for d in _DEPTHS}, gres="--gres=gpu:4 --mem-per-gpu=40G", segments=1,
                  time={8: "05:00:00", 16: "05:30:00", 32: "06:30:00", 48: "07:30:00"},
                  extra={"save_total_limit": 2}),
    # gsm8k SFT took 30 min on 2 GPUs at width 512 depth 8 (3000 steps + 6 generation evals); the evals scale with depth
    # like GRPO generation (x5 at depth 48). Generous: an SFT failure leaves its GRPO group without a candidate.
    sft=dict(pdbs={"gsm8k": {d: 64 for d in _DEPTHS}},
             time={"gsm8k": {8: "01:30:00", 16: "02:00:00", 32: "02:30:00", 48: "03:00:00"}},
             gres="--gres=gpu:4 --mem-per-gpu=40G", extra={"save_total_limit": 1}),
    # GRPO wall time is generation-bound (HF generate, launch-bound kernels): 4-GPU depth-8 gsm8k runs took 1.75h healthy /
    # 4.5h collapsed (CompleteP, 3000 steps) and 2.6h / 6.9h (baseline, 5000 steps) independent of width; local 1-GPU probes
    # with worst-case ~225-token completions took 5.3 s/step at depth 8 and 26.9 s/step at depth 48 (x1.8 / x3.5 / x5.1 at
    # depths 16 / 32 / 48 by the linear fit). Healthy limits = estimate x ~1.35; collapse-edge runs (max-length completions)
    # are capped at 23:59 where the estimate exceeds a day (baseline 2^-12 / 2^-11 at depths 32 / 48 would need ~24-35h):
    # a wall-time kill leaves the last model-only checkpoint with its trainer_state.json and the run reads as collapsed.
    grpo=dict(pdbs={"gsm8k": {d: 2 for d in _DEPTHS}}, grid={"gsm8k": {d: (16, 11) for d in _DEPTHS}},
              time={"gsm8k": {"completep": {8: "02:30:00", 16: "04:30:00", 32: "08:00:00", 48: "12:00:00"},
                              "baseline": {8: "03:30:00", 16: "06:30:00", 32: "12:00:00", 48: "18:00:00"}}},
              time_by_lr={"gsm8k": {"completep": {11: {8: "05:00:00", 16: "10:00:00", 32: "18:00:00", 48: "23:59:00"}},
                                    "baseline": {12: {8: "08:00:00", 16: "15:00:00", 32: "23:59:00", 48: "23:59:00"},
                                                 11: {8: "08:00:00", 16: "15:00:00", 32: "23:59:00", 48: "23:59:00"}}}},
              gres="--gres=gpu:4 --mem-per-gpu=40G",
              extra={"save_total_limit": 1, "save_only_model": "True"}),
)
# Baseline re-pretrain at depths 32 / 48 with a re-tuned learning rate (2026-11-13). depth_sweep's baseline LRs there
# (1e-4 / 5e-5) left the models undertrained at 5B tokens (pretrain eval loss 4.13 / 4.85 against 3.64 at depth 8, SFT eval
# loss 0.87 / 1.89), so their GRPO runs had no reward signal and were cancelled. Local 100-step probes on one H100 each (2026-11-13; the chain's pretrain settings with warmup 20
# then a constant lr, so 80 steps run at the peak) compared 1e-4 and 4e-4 as the user asked: step-100 train / held-out loss
# 8.90 / 8.78 (1e-4) vs 7.79 / 7.77 (4e-4) at depth 32 and 8.92 / 8.80 vs 7.79 / 7.77 at depth 48, no divergence, so 4e-4 at
# both depths. Caveat: both 4e-4 runs sat at 7.79 from step 70 with the gradient norm down from 1.3 to 0.1, and 100 steps do
# not show them leaving that plateau. The same probes at 7e-4 and 1e-3 (user's follow-up) reach the same plateau by step
# 40-50 and tie with 4e-4 at step 100 (held-out loss 7.766 / 7.765 / 7.767 at depth 32, 7.767 / 7.765 / 7.768 at depth 48,
# no divergence), so the 100-step probe cannot rank 4e-4 .. 1e-3. 300-step runs of the same probe at depth 48 separate them:
# 1e-3 leaves the plateau at step ~190 and 4e-4 at step ~270 (step-300 train / held-out loss 6.92 / 6.84 vs 7.49 / 7.42; no
# loss spike in either, one gradient-norm spike of 4.1 at 4e-4). The 4e-4 jobs submitted first (17477880 / 17477881, never
# started; records in docs/*_cancelled_2026-11-13_lr4e-4.*) were therefore replaced by 1e-3 at both depths. Not covered by
# the probes: depth 32 beyond step 100 (identical to depth 48 up to there), 7e-4 beyond step 100, and stability over a
# full run at a peak of 1e-3, which is above the 5e-4 / 3e-4 the depth-8 / 16 baselines were pretrained with.
# Stage 1 only (`pretrain_only`); same tag as depth_sweep, so the new run names differ from the old pretrains only by the
# LR. Limits from the measured depth_sweep baseline wall times (5h22 / 7h16 on 4 GPUs) x ~1.25.
_DS = PROFILES["depth_sweep"]
PROFILES["depth_sweep_sp_relr"] = dict(
    _DS, name="mlp4_5B_depth_sp_relr", depths=(32, 48), arms=("baseline",), pretrain_only=True,
    pretrain_lr={"baseline": {32: "1e-3", 48: "1e-3"}},
    pretrain=dict(_DS["pretrain"], time={32: "07:00:00", 48: "09:00:00"}),
    notes=("Baseline re-pretrain at depths 32 / 48 with lr 1e-3 instead of depth_sweep's 1e-4 / 5e-5, which left the models "
           "undertrained at 5B tokens (pretrain eval loss 4.13 / 4.85 against 3.64 at depth 8; SFT eval loss 0.87 / 1.89; GRPO "
           "reward 0). The lr was picked by local 100-step probes of 1e-4 vs 4e-4 (warmup 20, then constant lr): step-100 train / "
           "held-out loss 8.90 / 8.78 vs 7.79 / 7.77 at depth 32 and 8.92 / 8.80 vs 7.79 / 7.77 at depth 48, no divergence. Both "
           "4e-4 probes sat at 7.79 from step 70 on with the gradient norm down from 1.3 to 0.1; 7e-4 and 1e-3 reach the same "
           "plateau by step 40-50 and tie with 4e-4 at step 100 (held-out 7.766 / 7.765 / 7.767 at depth 32, 7.767 / 7.765 / 7.768 "
           "at depth 48). 300-step probes at depth 48 separate them: 1e-3 leaves the plateau at step ~190, 4e-4 at step ~270 "
           "(step-300 train / held-out loss 6.92 / 6.84 vs 7.49 / 7.42), so 1e-3 is used at both depths and the 4e-4 jobs "
           "submitted first (17477880 / 17477881, never started) were cancelled. Untested: depth 32 and 7e-4 beyond step 100, and "
           "stability of a full run at a 1e-3 peak (the depth-8 / 16 baselines used 5e-4 / 3e-4). "
           "Everything else is depth_sweep's stage 1 (5B tokens = 9537 steps, warmup 500, cosine to 0.1, wd 0.1, 4 GPUs on pli-c "
           "under cses, 2 checkpoints kept); limits 7h / 9h from the measured 5h22 / 7h16 of the first baseline pretrains."),
)
# SFT + GRPO behind the re-pretrains above (2026-11-14, user request: a small SFT sweep for SP, then depth_sweep's GRPO
# sweep). `pretrain_from` takes stage 1 from depth_sweep_sp_relr's manifest: a pretrain with train_results.json is reused,
# otherwise its SFT jobs wait (afterok) for the queued / running pretrain job. `pretrain_tag` keeps the pretrain run names
# of that launch, while SFT / GRPO names and the sft_best alias carry the new tag: depth_sweep's baseline depth-32 / 48
# SFT alias and GRPO run dirs (zero reward, kept for the record) have the names this profile would otherwise produce.
# SFT grid: the gsm8k grid of the width sweeps (5e-4, 1e-3, 3e-3) plus 3e-4, since the SFT LRs that worked for the
# baseline at depths 8 / 16 were 5e-4 / 3e-4; the GRPO jobs pick the lowest final eval loss as everywhere else.
# SFT limits from the measured depth_sweep SFT wall times on 4 GPUs (42-48 min at depth 32, 50-52 min at depth 48) x ~1.5.
# GRPO limits are depth_sweep's: healthy baseline runs need ~9.5h / ~13.5h at depths 32 / 48 (5/3 of the measured
# CompleteP 5h35 / 8h10, and depth 8 -> 16 scaled 2h30 -> 4h35 for the baseline), collapsed ones ~2.7x that.
PROFILES["depth_sweep_sp_relr_post"] = dict(
    _DS, name="mlp4_5B_depth_sp_relr_post", tag="mlp4_5B_depth_relr", pretrain_tag=_DS["tag"],
    depths=(32, 48), arms=("baseline",),
    pretrain_lr={"baseline": {32: "1e-3", 48: "1e-3"}}, pretrain_from="depth_sweep_sp_relr",
    pretrain=PROFILES["depth_sweep_sp_relr"]["pretrain"],   # not submitted here; its limits go into the manifest / doc
    sft_lr=None, sft_grid={"gsm8k": ["3e-4", "5e-4", "1e-3", "3e-3"]},
    sft=dict(_DS["sft"], time={"gsm8k": {32: "01:10:00", 48: "01:20:00"}}),
    notes=("SFT and GRPO from the baseline depth-32 / 48 re-pretrains at lr 1e-3 (profile depth_sweep_sp_relr, jobs 17482954 / "
           "17482955). The first baseline runs at these depths (pretrain and SFT at 1e-4 / 5e-5) were undertrained (SFT eval loss "
           "0.87 / 1.89 against 0.49 / 0.53 at depths 8 / 16) and their GRPO sweeps had no reward signal. SFT is a 4-LR sweep "
           "(3e-4, 5e-4, 1e-3, 3e-3; 3000 steps, batch 256) instead of the single run at the pretrain lr; each GRPO job starts "
           "from the finished SFT run with the lowest eval loss. GRPO is depth_sweep's baseline sweep unchanged: 2^-16..2^-11, "
           "5000 steps, ng 8, batch 128, limits 12h / 18h (2^-12 and 2^-11 capped at 23:59; a wall-time kill leaves the last "
           "model-only checkpoint and the run reads as stopped). SFT / GRPO run names and the alias carry `mlp4_5B_depth_relr`; "
           "the pretrain run names keep `mlp4_5B_depth`. Not checked by the chain: the quality of the 1e-3 pretrains (compare "
           "their final eval loss with 3.64 at depth 8 before trusting the GRPO runs)."),
)
# The same chain from a baseline pretrain at lr 4e-4 (2026-11-15, user request), all three stages in one launch. 4e-4 is
# the rate the 100-step probes tied with 1e-3 and the 300-step probe showed to leave the loss plateau later; it is close
# to the 5e-4 / 3e-4 of the depth-8 / 16 baselines. Everything but the pretrain lr and the SFT / GRPO tag is the 1e-3
# chain's: pretrain as in depth_sweep_sp_relr (limits 7h / 9h; the 1e-3 runs go at ~2.1-2.2 s/step, ~5.5-6h), SFT grid,
# GRPO grid and limits as in depth_sweep_sp_relr_post.
PROFILES["depth_sweep_sp_lr4e-4"] = dict(
    PROFILES["depth_sweep_sp_relr_post"], name="mlp4_5B_depth_sp_lr4e-4", tag="mlp4_5B_depth_pre4e-4",
    pretrain_lr={"baseline": {32: "4e-4", 48: "4e-4"}}, pretrain_from=None,
    notes=("Baseline depths 32 / 48 pretrained at lr 4e-4, the counterpart of the lr 1e-3 chain (profiles depth_sweep_sp_relr "
           "and depth_sweep_sp_relr_post), to compare the two baseline pretrain rates end to end. Pretrain: 5B tokens = 9537 "
           "steps, warmup 500, cosine to 0.1, wd 0.1, 4 GPUs, limits 7h / 9h, 2 checkpoints kept. SFT: gsm8k 4-LR sweep (3e-4, "
           "5e-4, 1e-3, 3e-3; 3000 steps, batch 256); each GRPO job starts from the finished SFT run with the lowest eval loss. "
           "GRPO: baseline sweep of depth_sweep, 2^-16..2^-11, 5000 steps, ng 8, batch 128, limits 12h / 18h (2^-12 and 2^-11 "
           "capped at 23:59). SFT / GRPO run names and the alias carry `mlp4_5B_depth_pre4e-4`; the pretrain run names carry "
           "`mlp4_5B_depth` and differ from the other baseline pretrains by the lr."),
)
P = None   # active profile, set in main()


def cfg_dir(dry):
    return os.path.join(REPO, "scripts", "config", P["name"] + ("_dryrun" if dry else ""))


def manifest_path(dry):
    return os.path.join(REPO, "docs", f"{P['name']}_chain_manifest{'.dryrun' if dry else ''}.json")


def doc_path(dry):
    return os.path.join(REPO, "docs", f"{P['name']}_chain{'.dryrun' if dry else ''}.md")


# ----------------------------------------------------------------------------- account
AILAB_REJECTED_ACCOUNTS = ("pli",)   # ailab's submit filter rejects pli ("use your PI account")


def fairshare_by_account():
    """This user's fairshare per SLURM account from sshare, highest first ({} if sshare is unavailable)."""
    try:
        out = subprocess.run(["sshare", "-u", os.environ.get("USER", ""), "-n", "-P", "-o", "Account,User,FairShare"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    fs = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split("|")]
        if len(parts) >= 3 and parts[1] and parts[2]:
            try:
                fs[parts[0]] = float(parts[2])
            except ValueError:
                pass
    return dict(sorted(fs.items(), key=lambda kv: -kv[1]))


def resolve_account(profile, requested):
    """Put the SLURM account into profile['sbatch_common'] (the {account} placeholder, else appended) and
    warn when another account has a higher fairshare, which on ailab means a much earlier start."""
    acct = requested or profile.get("account")
    if acct is None:
        return
    profile["account"] = acct
    if "{account}" in profile["sbatch_common"]:
        profile["sbatch_common"] = profile["sbatch_common"].format(account=acct)
    else:
        profile["sbatch_common"] = " ".join(x for x in (profile["sbatch_common"], f"--account={acct}") if x)
    cands = profile.get("account_candidates")   # e.g. pli-c: only cses/pli carry the pli-* QOS
    fs = {a: v for a, v in fairshare_by_account().items()
          if (a in cands if cands else a not in AILAB_REJECTED_ACCOUNTS)}
    if not fs:
        print(f"[account] {acct} (sshare unavailable, fairshare not checked)")
        return
    print(f"[account] {acct} (fairshare {fs.get(acct, float('nan')):.3f}); ranking: "
          + ", ".join(f"{a} {v:.3f}" for a, v in fs.items()))
    best = next(iter(fs))
    if best != acct and fs[best] > fs.get(acct, 0.0):
        print(f"[account] WARNING: {best} has a higher fairshare ({fs[best]:.3f}) than {acct} "
              f"({fs.get(acct, float('nan')):.3f}); priority is dominated by fairshare, "
              f"consider --account {best}", file=sys.stderr)


# ----------------------------------------------------------------------------- naming
def sfx(arm):
    return "_baseline" if arm == "baseline" else ""


def proper(arm):
    return "True" if arm == "completep" else "False"


# ----------------------------------------------------------------------------- scale axis
# A profile sweeps one scale axis. Width-axis profiles (the default) list `widths` at a fixed `depth`; a depth-axis
# profile (`axis: "depth"`) lists `depths` at a fixed `width`. Every per-point table (pdbs, grid, time, pretrain_lr)
# is keyed by the scale point `s`, which is the width or the depth respectively; run names always carry both.
def scale_points():
    return tuple(P["depths"]) if P.get("axis") == "depth" else tuple(P["widths"])


def dims(s):
    """(width, depth) of scale point s."""
    return (P["width"], s) if P.get("axis") == "depth" else (s, P["depth"])


def scale_label(s):
    """Scale part of alias / config-file names: `<width>` on the width axis, `<width>_depth<d>` on the depth axis."""
    w, d = dims(s)
    return f"{w}_depth{d}" if P.get("axis") == "depth" else f"{w}"


def scale_desc():
    return (f"width {P['width']}, depths {list(P['depths'])}" if P.get("axis") == "depth"
            else f"depth {P['depth']}, widths {list(P['widths'])}")


def token_budget():
    return int(P.get("token_budget", TOKEN_BUDGET))


def pretrain_steps():
    return math.ceil(token_budget() / TOKENS_PER_STEP)


def pretrain_wd(arm):
    """CompleteP: wd x max_steps = WD_STEPS_PRODUCT (the rule behind the old configs); baseline: flat 0.1."""
    return round(WD_STEPS_PRODUCT / pretrain_steps(), 9) if arm == "completep" else PRETRAIN_WD["baseline"]


def pretrain_lr(arm, s):
    """Pretrain LR of (arm, scale point): the profile's per-point table `pretrain_lr`, else the shared constants."""
    table = P.get("pretrain_lr")
    return table[arm][s] if table else PRETRAIN_LR[arm]


def sft_lrs(task, arm, s):
    """SFT LR grid of a group: only the pretrain LR when the profile sets sft_lr="pretrain", else the profile's grid for
    this task and arm (`sft_grid_by_arm`), else its grid for the task (`sft_grid`), else the task's shared grid."""
    if P.get("sft_lr") == "pretrain":
        return [pretrain_lr(arm, s)]
    by_arm = P.get("sft_grid_by_arm", {}).get(task, {}).get(arm)   # e.g. one fixed LR for CompleteP, a sweep for the baseline
    if by_arm is not None:
        return list(by_arm)
    return list(P.get("sft_grid", {}).get(task, SFT[task]["lrs"]))


def grpo_sft_lrs(task, arm, s):
    """SFT LRs whose runs a GRPO group may start from: the whole SFT grid (the picker takes the lowest eval loss), or
    the single LR pinned by the profile's `sft_pick[task][arm]`."""
    pick = P.get("sft_pick", {}).get(task, {}).get(arm)
    if pick is None:
        return sft_lrs(task, arm, s)
    if pick not in sft_lrs(task, arm, s):
        raise SystemExit(f"[ERROR] sft_pick {pick} for {task} {arm} is not in the SFT grid {sft_lrs(task, arm, s)}")
    return [pick]


def arm_points(arm, points):
    """Scale points of an arm: `points_by_arm` restricts an arm to a subset of the selected points (default: all)."""
    allowed = P.get("points_by_arm", {}).get(arm)
    return [s for s in points if allowed is None or s in allowed]


def grpo_finished(output_dir):
    """True for a GRPO run dir that holds a finished run (final metrics and final model written)."""
    if not os.path.isfile(os.path.join(output_dir, "all_results.json")):
        return False
    return any(f == "model.safetensors" or (f.startswith("model-") and f.endswith(".safetensors"))
               for f in os.listdir(output_dir))


def tval(v, s):
    """A time limit given either as one string or as a dict keyed by scale point."""
    return v[s] if isinstance(v, dict) else v


def pow2_lr(n):
    """Exact decimal string for 2^-n, matching the quoted LRs of the old sweeps."""
    return format(Decimal(2) ** -n, "f")


def sbatch_args(gres, time):
    return " ".join(x for x in (P["sbatch_common"], gres, f"--time={time}") if x)


def pretrain_run(arm, s):
    w, d = dims(s)
    lr, steps, tag = pretrain_lr(arm, s), pretrain_steps(), P.get("pretrain_tag", P["tag"])
    postfix = f"{w}_depth{d}{sfx(arm)}_{steps}steps_fineweb_{tag}_lr{lr}"
    name = f"pretrain_llama_lr{lr}_{postfix}"
    run_tag = f"pretrain_llama{sfx(arm)}_{tag}_{steps}steps_fineweb_lr{lr}_{w}_depth{d}"
    return dict(arm=arm, width=w, depth=d, scale=s, lr=lr, steps=steps, wd=pretrain_wd(arm), postfix=postfix,
                name=name, tag=run_tag, output_dir=os.path.join(P["out_root"], name))


def submitted_pretrain_job(r):
    """Stage 1 launched by another profile (`pretrain_from`): None once the run has finished, else the id of its last
    segment job from that profile's manifest, which must still be queued or running."""
    if os.path.isfile(os.path.join(r["output_dir"], "train_results.json")):
        return None
    src = PROFILES[P["pretrain_from"]]["name"]
    path = os.path.join(REPO, "docs", f"{src}_chain_manifest.json")
    with open(path) as f:
        jobs = {p["output_dir"]: p["job"] for p in json.load(f)["pretrain"]}
    job = jobs.get(r["output_dir"])
    if job is None:
        raise SystemExit(f"[ERROR] {path} has no pretrain job for {r['output_dir']}")
    state = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True).stdout.strip()
    if state not in ("PENDING", "RUNNING"):
        raise SystemExit(f"[ERROR] pretrain {r['name']} has no train_results.json and its job {job} is not queued or "
                         f"running (squeue state: {state or 'not in the queue'})")
    return job


def sft_run(task, arm, s, lr):
    pre = pretrain_run(arm, s)
    w, d = dims(s)
    tag = P.get("sft_tag", P["tag"])   # `sft_tag`: SFT runs of another chain, reused under a new GRPO tag / alias
    postfix = f"{task}_{w}_depth{d}{sfx(arm)}_{tag}_lr{lr}"
    name = f"finetune_{pre['name']}_{SFT[task]['ds_slug']}_lr{lr}_{postfix}"
    run_tag = f"finetune_llama_{task}_{w}_depth{d}{sfx(arm)}_{tag}_lr{lr}"
    return dict(task=task, arm=arm, width=w, depth=d, scale=s, lr=lr, postfix=postfix, name=name, tag=run_tag,
                pretrain=pre, output_dir=os.path.join(P["out_root"], name))


def alias_name(task, arm, s):
    """Stable alias of the SFT run a GRPO group starts from: the historical sft_best_<tag>_<task>_<width>_<arm> on the
    width axis, with _depth<d> after the (constant) width on the depth axis."""
    return f"sft_best_{P['tag']}_{task}_{scale_label(s)}_{arm}"


def eps_decimal(k):
    """Clip coefficient 2^k as the exact decimal string the old clip sweeps used (0.015625, 0.25, 1.0)."""
    return repr(2.0 ** k)


def grpo_cells(task, arm, s):
    """(lr exponent n of 2^-n, clip exponent k of 2^k) of every run of a GRPO group. LR sweeps: the group's pow2 LR
    grid with k None (run_grpo.sh's default clip, one optimizer step per generation batch). Clip profiles (`clip`):
    one LR per group and the profile's clip grid."""
    clip = P.get("clip")
    if clip:
        return [(clip["lr_pow2"][task][arm][s], k) for k in clip["eps_pow2"]]
    hi, lo = P["grpo"]["grid"][task][s]
    return [(n, None) for n in range(hi, lo - 1, -1)]


def grpo_run(task, arm, s, n, seed=None, eps=None):
    """seed=None: the chain's own GRPO run; otherwise a seed replicate (run tag P['grpo_tag'] with the seed filled in)
    that starts from the same SFT alias as the chain. eps (clip exponent, clip profiles only) puts `_mu<mu>_eps<eps>`
    right before the trailing `_lr<lr>` of the run name, as in the old clip sweeps."""
    lr = pow2_lr(n)
    w, d = dims(s)
    spec = GRPO[task]
    run_tag = P["tag"] if seed is None else P["grpo_tag"].format(seed=seed)
    name_tag = log_tag = run_tag
    if eps is not None:
        mu = P["clip"]["num_iterations"]
        name_tag, log_tag = f"{run_tag}_mu{mu}_eps{eps_decimal(eps)}", f"{run_tag}_mu{mu}_eps2pow{eps}"
    postfix = spec["postfix"](w, d, sfx(arm), name_tag, lr)
    alias = alias_name(task, arm, s)
    name = f"grpo_{alias}_lr{lr}_ng8_{postfix}"
    time = P["grpo"].get("time_by_lr", {}).get(task, {}).get(arm, {}).get(n, P["grpo"]["time"][task][arm])
    return dict(task=task, arm=arm, width=w, depth=d, scale=s, n=n, lr=lr, seed=seed, eps_pow2=eps, postfix=postfix,
                name=name, tag=spec["tag"](w, d, sfx(arm), log_tag, n), alias=alias,
                alias_path=os.path.join(P["out_root"], alias), output_dir=os.path.join(P["out_root"], name),
                time=tval(time, s))


# ----------------------------------------------------------------------------- YAML
def yval(v):
    if isinstance(v, bool):
        return json.dumps(str(v))
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v))


def write_yaml(path, header, runs):
    lines = [f"# {h}" for h in header.strip().splitlines()] + ["", "runs:"]
    for r in runs:
        lines.append(f'  - RUN_TAG: {yval(r["RUN_TAG"])}')
        for k, v in r.items():
            if k != "RUN_TAG":
                lines.append(f"    {k}: {yval(v)}")
        lines.append("")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


def pretrain_yaml_run(arm, s, segment):
    r = pretrain_run(arm, s)
    pp = P["pretrain"]
    y = {
        "RUN_TAG": r["tag"] + (f"_seg{segment}" if segment > 1 else ""),
        "model_name_or_path": "llama", "from_pretrained": "False",
        "template_config": P["template"],
        "proper_scaling": proper(arm), "data_mode": "text", "text_column": "text",
        "dataset_name": "HuggingFaceFW/fineweb-edu", "dataset_config": "sample-10BT",
        "train_tokenized_cache": FINEWEB_CACHE, "max_seq_length": SEQ_LEN,
        "learning_rate": r["lr"], "max_steps": r["steps"],
        "per_device_train_batch_size": pp["pdbs"][s], "total_batch_size": TOTAL_BATCH,
        "warmup_steps": 500, "weight_decay": r["wd"],
        "save_steps": 1000, "eval_steps": 1000, "eval_holdout_size": 1000,
        "set_hidden_size": r["width"], "set_num_hidden_layers": r["depth"], "mlp_ratio": 4,
        "run_name_postfix": r["postfix"], "project_name": PRETRAIN_PROJECT[arm],
        "output_dir": r["output_dir"],
    }
    y.update(pp["extra"])
    if pp["segments"] > 1:   # all segments share one W&B run
        y["WANDB_RESUME_RUN_ID"] = hashlib.md5(r["name"].encode()).hexdigest()[:16]
    y["SBATCH_ARGS"] = sbatch_args(pp["gres"], pp["time"][s])
    return y


def sft_yaml_runs(arm, s, tasks):
    runs = []
    ps = P["sft"]
    for task in tasks:
        spec = SFT[task]
        for lr in sft_lrs(task, arm, s):
            r = sft_run(task, arm, s, lr)
            y = {"RUN_TAG": r["tag"], "model_name_or_path": r["pretrain"]["output_dir"]}
            if spec.get("tokenizer_from_model"):
                y["tokenizer_name_or_path"] = r["pretrain"]["output_dir"]
            y.update({"from_pretrained": "True", "proper_scaling": proper(arm)})
            y.update(spec["keys"])
            y.update({"learning_rate": lr, "per_device_train_batch_size": ps["pdbs"][task][s]})
            y.update(ps["extra"])
            y.update(ps.get("extra_by_task", {}).get(task, {}))
            y.update({
                "run_name_postfix": r["postfix"], "project_name": spec["project"][arm],
                "output_dir": r["output_dir"], "SBATCH_ARGS": sbatch_args(ps["gres"], tval(ps["time"][task], s)),
            })
            runs.append(y)
    return runs


def grpo_yaml_runs(task, arm, s, seed=None):
    spec, pg = GRPO[task], P["grpo"]
    cands = ",".join(sft_run(task, arm, s, lr)["output_dir"] for lr in grpo_sft_lrs(task, arm, s))
    runs = []
    for n, eps in grpo_cells(task, arm, s):
        r = grpo_run(task, arm, s, n, seed, eps)
        y = {"RUN_TAG": r["tag"], "model_name_or_path": r["alias_path"], "sft_candidates": cands,
             "proper_scaling": proper(arm)}
        y.update(spec["keys"])
        y.update({"learning_rate": r["lr"], "max_steps": spec["max_steps"][arm],
                  "per_device_train_batch_size": pg["pdbs"][task][s]})
        if eps is not None:   # symmetric clip (epsilon_high unset); mu optimizer steps per generation batch
            y.update({"epsilon": eps_decimal(eps), "num_iterations": P["clip"]["num_iterations"]})
        y.update(pg["extra"])
        y.update(pg.get("extra_by_task", {}).get(task, {}))
        if seed is not None:
            y["seed"] = seed
        y.update({
            "run_name_postfix": r["postfix"], "project_name": spec["project"][arm],
            "output_dir": r["output_dir"], "SBATCH_ARGS": sbatch_args(pg["gres"], r["time"]),
        })
        runs.append(y)
    return runs


# ----------------------------------------------------------------------------- dirs
STARTUP_LEFTOVERS = {"selected_sft.json"}   # written by run_grpo.sh before training starts, rewritten by every job


def prepare_dir(name, dry):
    """Create the real run dir (and the outputs/ symlink when out_root is elsewhere); refuse a non-empty dir. A dir
    holding only the SFT picker's scoring file belongs to a job that died before training and is reused."""
    real, link = os.path.join(P["out_root"], name), os.path.join(LINK_ROOT, name)
    if os.path.isdir(real) and set(os.listdir(real)) - STARTUP_LEFTOVERS:
        raise SystemExit(f"[ERROR] refusing to reuse non-empty run dir: {real}")
    if P["link"] and os.path.lexists(link) and not (os.path.islink(link) and os.readlink(link) == real):
        raise SystemExit(f"[ERROR] {link} exists and is not a symlink to {real}")
    if dry:
        return
    os.makedirs(real, exist_ok=True)
    if P["link"] and not os.path.lexists(link):
        os.symlink(real, link)


def prepare_alias(alias, dry):
    real, link = os.path.join(P["out_root"], alias), os.path.join(LINK_ROOT, alias)
    if os.path.lexists(real) and not os.path.islink(real):
        raise SystemExit(f"[ERROR] alias path {real} exists and is not a symlink")
    if P["link"] and os.path.lexists(link) and not (os.path.islink(link) and os.readlink(link) == real):
        raise SystemExit(f"[ERROR] {link} exists and is not a symlink to {real}")
    if not dry and P["link"] and not os.path.lexists(link):
        os.symlink(real, link)   # dangling until the first GRPO job links the chosen SFT run


# ----------------------------------------------------------------------------- submit
JOBID_RE = re.compile(r"Train job id: (\d+)\s+\(tag: (.+?)\)")


def submit(script, yaml_path, sbatch_base, expected_tags, dry):
    env = dict(os.environ, SWEEP_PARAMS_YAML=yaml_path, SBATCH_ARGS_BASE=sbatch_base)
    if dry:
        env["SUBMIT_TRAIN"] = "0"
    r = subprocess.run([os.path.join(REPO, "scripts", script)], cwd=REPO, env=env,
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    if r.returncode != 0:
        print(out, file=sys.stderr)
        raise SystemExit(f"[ERROR] {script} failed on {yaml_path}")
    m = re.search(r"Processed (\d+) run\(s\)", out)
    n_proc = int(m.group(1)) if m else -1
    if n_proc != len(expected_tags):
        print(out, file=sys.stderr)
        raise SystemExit(f"[ERROR] {script} processed {n_proc} runs, expected {len(expected_tags)}")
    if dry:
        return {t: None for t in expected_tags}
    ids = {tag: int(jid) for jid, tag in JOBID_RE.findall(out)}
    missing = [t for t in expected_tags if t not in ids]
    if missing:
        print(out, file=sys.stderr)
        raise SystemExit(f"[ERROR] no job id parsed for tags: {missing}")
    return ids


def dep(kind, ids):
    return f"--dependency={kind}:" + ":".join(str(i or 0) for i in ids) + " --kill-on-invalid-dep=yes"


def save_manifest(manifest, dry):
    os.makedirs(os.path.dirname(manifest_path(dry)), exist_ok=True)
    with open(manifest_path(dry), "w") as f:
        json.dump(manifest, f, indent=2)


# ----------------------------------------------------------------------------- doc
def write_doc(m, dry):
    def rng(ids):
        ids = sorted(i for i in ids if i)
        if not ids:
            return "-"
        return f"{ids[0]}-{ids[-1]}" if len(ids) > 1 else str(ids[0])

    pp, ps, pg = P["pretrain"], P["sft"], P["grpo"]
    budget, steps = token_budget(), pretrain_steps()
    L = [f"# {P['name']} chain: pretrain (fixed {budget/1e9:g}B tokens) -> SFT -> GRPO after the intermediate-size fix", "",
         f"Submitted {m['submitted_at']}{' (DRY RUN)' if m['dry_run'] else ''} by `scripts/launch_mlp4_chain.py --profile {m['profile']}` "
         f"(manifest with every job id / run dir: `docs/{os.path.basename(manifest_path(dry))}`).", "",
         "## Why", "",
         "Until 2026-11-06 `configure_custom_llama_config` left `intermediate_size` at the Llama-3.2-1B template value (8192) at "
         "every width, so every existing checkpoint has an 8192-wide MLP (ratio 16 / 8 / 4 at widths 512 / 1024 / 2048) and, under "
         "CompleteP, `down_proj` was never width-scaled. The fix derives `intermediate_size = mlp_ratio (4) x hidden_size` "
         "(or `set_intermediate_size`) and `base_intermediate_size = 4 x base_hidden_size`. This chain uses the fixed model family, "
         f"the same data and post-training hyper-parameters as the original runs, and pretrains on a fixed {budget/1e9:g}B-token budget. "
         f"All run names carry `{P['tag']}`.", "",
         "## Model / partition / storage", "",
         f"Template config `{P['template']}`, {scale_desc()}"
         + (f", extra pretrain keys {pp['extra']}" if pp["extra"] else "") + ". "
         + (f"Jobs run with `{P['sbatch_common']}`; pretrain `{pp['gres']}`, SFT/GRPO `{ps['gres']}`. " if P["sbatch_common"] else "Jobs use the pli defaults of the run-script headers. ")
         + f"Run dirs are real directories under `{P['out_root']}`"
         + (" and are symlinked into `outputs/` under the same name. " if P["link"] else ". ")
         + f"SFT extra keys {ps['extra']}" + (f" (per task {ps['extra_by_task']})" if ps.get("extra_by_task") else "")
         + f"; GRPO extra keys {pg['extra']}"
         + (f"; GRPO per-task extras {pg['extra_by_task']}" if pg.get("extra_by_task") else "") + ".", "",
         ] + ([P["notes"], ""] if P.get("notes") else []) + [
         f"## Stage 1: pretrain (FineWeb-Edu sample-10BT, batch {TOTAL_BATCH} x {SEQ_LEN} = {TOKENS_PER_STEP} tokens/step)", "",
         f"`max_steps = ceil({budget/1e9:g}e9 / {TOKENS_PER_STEP}) = {steps}` "
         f"({steps * TOKENS_PER_STEP / 1e9:.4f}B tokens). CompleteP weight decay follows the rule of the old configs, "
         f"`wd x max_steps = {WD_STEPS_PRODUCT:g}` (a fixed decay time-scale as a fraction of the run): "
         f"{WD_STEPS_PRODUCT:g} / {steps} = {pretrain_wd('completep')}. Baseline keeps its flat 0.1. "
         + (f"Pretrain learning rates per arm and scale point (`pretrain_lr`): {P['pretrain_lr']}. " if P.get("pretrain_lr")
            else "Learning rates are the ones that produced the checkpoints the old SFT runs started from. ")
         + (f"Each pretrain is submitted as {pp['segments']} chained segments (`afterany`, `auto_resume=1`): a segment that finds "
            "`train_results.json` exits immediately, otherwise it resumes from the newest complete checkpoint; SFT depends on the last segment. "
            if pp["segments"] > 1 else "")
         + ("**Stage 1 was not submitted**: the pretrains below had already finished (`train_results.json` verified at launch) and are reused; "
            "SFT jobs therefore carry no dependency. " if P.get("pretrain_done") else "")
         + ("**Only stage 1 is submitted by this profile** (`pretrain_only`): the SFT / GRPO tables below are empty. "
            if P.get("pretrain_only") else "")
         + (f"**Stage 1 was not submitted by this profile**: the pretrains below belong to `{P['pretrain_from']}` (`pretrain_from`); "
            "the job column is the job the SFT runs wait for, empty where the pretrain had already finished. "
            if P.get("pretrain_from") else ""), "",
         "| arm | width | depth | lr | wd | steps | time/segment | jobs (segments) | run dir |", "|---|---|---|---|---|---|---|---|---|"]
    for r in m["pretrain"]:
        L.append(f"| {r['arm']} | {r['width']} | {r['depth']} | {r['lr']} | {r['wd']} | {r['steps']} | {r['time']} | "
                 f"{', '.join(str(j) for j in r['segments'])} | `{r['run_name']}` |")
    L += ["", "## Stage 2: SFT (`afterok` the pretrain, `--kill-on-invalid-dep=yes`)", "",
          ("One SFT run per group at the arm's pretrain learning rate (`sft_lr: pretrain`), so the GRPO alias has a single candidate. "
           if P.get("sft_lr") == "pretrain" else
           f"LR grid fixed per task and arm (`sft_grid_by_arm`): {P['sft_grid_by_arm']}; every other group runs its task's 3-LR sweep "
           f"({ {t: SFT[t]['lrs'] for t in P['sft_grid_by_arm']} }). A group with one SFT run gives its GRPO alias a single candidate. "
           if P.get("sft_grid_by_arm") else
           f"LR sweep per task with this profile's own grids (`sft_grid`): {P['sft_grid']}. " if P.get("sft_grid") else
           "3-LR sweep per task; grids are the ones the original sweeps used: gsm8k / numina 5e-4, 1e-3, 3e-3; kodcode 1e-4, 3e-4, 1e-3; "
           "wikisql 1e-4, 5e-4, 1e-3 (both arms, all scale points). ")
          + f"Per-device batch: {ps['pdbs']}. Time limits: {ps['time']}.", "",
          "| arm | width | depth | tasks x LRs | jobs | after pretrain |", "|---|---|---|---|---|---|"]
    g = collections.defaultdict(list)
    for r in m["sft"]:
        g[(r["arm"], r["width"], r["depth"])].append(r)
    for (arm, w, d), rs in g.items():
        L.append(f"| {arm} | {w} | {d} | {len(rs)} | {rng([r['job'] for r in rs])} | {rs[0]['after'] or '- (pretrain finished earlier)'} |")
    L += ["", "## Stage 3: GRPO power-of-two LR sweep (`afterany` the SFT jobs of the group)", "",
          "Steps: gsm8k 3000 (CompleteP) / 5000 (baseline), kodcode 1000, numina 500, wikisql 3000, if 1000; ng 8, total batch 128. "
          f"Per-device batch: {pg['pdbs']}. Time limits: {pg['time']}" + (f", per-lr overrides {pg['time_by_lr']}" if pg.get("time_by_lr") else "") + ".", "",
          "Each GRPO job starts by running `scripts/select_best_sft.py` over the group's SFT run dirs "
          "(`sft_candidates` in the YAML, handled in `scripts/run_grpo.sh`), picks the finished run with the lowest final `eval_loss` "
          "(the rule that chose every existing GRPO starting point; the numina launcher's accuracy rule agrees 12/12 on the old sweeps), "
          f"links it at the alias `sft_best_{P['tag']}_<task>_<width>{'_depth<d>' if P.get('axis') == 'depth' else ''}_<arm>` under the run-dir root "
          "and writes `selected_sft.json` into its run dir. Run names embed the alias, so they are stable regardless of which SFT LR wins.", "",
          "| task | arm | width | depth | LRs | jobs | after SFT jobs |", "|---|---|---|---|---|---|---|"]
    g = collections.defaultdict(list)
    for r in m["grpo"]:
        g[(r["task"], r["arm"], r["width"], r["depth"])].append(r)
    for (t, arm, w, d), rs in g.items():
        L.append(f"| {t} | {arm} | {w} | {d} | {len(rs)} (2^{max(r['lr_pow2'] for r in rs)}..2^{min(r['lr_pow2'] for r in rs)}) "
                 f"| {rng([r['job'] for r in rs])} | {':'.join(str(s) for s in rs[0]['after'])} |")
    L += ["", "## Monitoring / failure handling", "",
          f"- `squeue -u $USER -o \"%.9i %.9T %.22R %j\" | grep {P['tag']}` ; logs in `outputs/slurm/<RUN_TAG>/train-<jobid>.out`.",
          "- A failed pretrain (last segment) cancels its SFT jobs (`kill-on-invalid-dep`); its GRPO groups then start, find no finished SFT candidate and exit 1 quickly.",
          "- A failed SFT learning rate does not block GRPO: the group proceeds with the remaining finished candidates (`afterany`).",
          "- To resubmit part of the chain, delete the empty run dirs it would reuse (the launcher refuses non-empty dirs) and call "
          "the launcher with `--tasks/--arms/--widths` (`--depths` on a depth-axis profile); it always submits all three stages for the selection.",
          f"- Analysis: `src/plot_grpo_task_lr_transfer.py` does not know the `{P['tag']}` run names yet; add templates built from the manifest "
          "(`run_name` fields) before plotting.", ""]
    with open(doc_path(dry), "w") as f:
        f.write("\n".join(L))


# ----------------------------------------------------------------------------- GRPO-only seed replicates
def write_doc_grpo_only(m, dry):
    def rng(ids):
        ids = sorted(i for i in ids if i)
        return "-" if not ids else (f"{ids[0]}-{ids[-1]}" if len(ids) > 1 else str(ids[0]))

    pg = P["grpo"]
    if P.get("clip"):
        return write_doc_grpo_clip(m, dry, rng)
    if m["seeds"] == [None]:
        return write_doc_grpo_relaunch(m, dry, rng)
    L = [f"# {P['name']}: GRPO seed replicates of the `{P['tag']}` chain", "",
         f"Submitted {m['submitted_at']}{' (DRY RUN)' if m['dry_run'] else ''} by `scripts/launch_mlp4_chain.py --profile {m['profile']}` "
         f"(manifest with every job id / run dir: `docs/{os.path.basename(manifest_path(dry))}`).", "",
         "## Why", "",
         f"Seeds {[42 if x is None else x for x in m['seeds']]} of every GRPO run of the `{P['tag']}` chain (a seed-42 entry "
         "submitted here carries the chain's own run names, without a seed tag), started from the SAME SFT checkpoints "
         f"(the `sft_best_{P['tag']}_<task>_<width>_<arm>` aliases; the chain's own runs are seed 42), to measure "
         "seed-to-seed variability of the final evaluation reward and separate it from width / learning-rate effects. "
         "`seed` sets the HF/TRL training RNG, completion sampling and the prompt order (TRL's RepeatSampler is seeded from "
         "`args.seed`); the eval holdout split uses the fixed `_SPLIT_SEED` and is identical across seeds. Run names, run dirs "
         f"and W&B names carry `{P['grpo_tag']}`.", "",
         "## Settings", "",
         f"Jobs run with `{P['sbatch_common']}` and `{pg['gres']}`. Run dirs are real directories under `{P['out_root']}`"
         + (" and are symlinked into `outputs/` under the same name. " if P["link"] else ". ")
         + f"Steps: gsm8k 3000 (CompleteP) / 5000 (baseline), kodcode 1000, numina 500, wikisql 3000, if 1000; ng 8, total batch 128. "
         f"Per-device batch: {pg['pdbs']}. Time limits: {pg['time']}" + (f", per-lr overrides {pg['time_by_lr']}" if pg.get("time_by_lr") else "")
         + f". Extra keys: {pg['extra']}.", ""] + ([P["notes"], ""] if P.get("notes") else []) + [
         "| seed | task | arm | width | LRs | jobs | waits for |", "|---|---|---|---|---|---|---|"]
    g = collections.defaultdict(list)
    for r in m["grpo"]:
        g[(r["seed"], r["task"], r["arm"], r["width"])].append(r)
    for (seed, t, arm, w), rs in g.items():
        L.append(f"| {seed} | {t} | {arm} | {w} | {len(rs)} (2^{max(r['lr_pow2'] for r in rs)}..2^{min(r['lr_pow2'] for r in rs)}) "
                 f"| {rng([r['job'] for r in rs])}"
                 + (f" ({sum(1 for r in rs if r.get('reused'))} finished earlier, kept)" if any(r.get("reused") for r in rs) else "") + " | "
                 + (f"probe job {rs[0]['gate']} (afterok)" if rs[0].get("gate") else
                    ("SFT jobs " + ":".join(str(x) for x in rs[0]["after"]) if rs[0].get("after") else "-")) + " |")
    if m.get("sft_pick"):
        L += ["", f"Pinned SFT runs (`sft_pick`, as in the sweep these seeds replicate): {m['sft_pick']}; a pinned group's alias "
                  "has that single candidate."]
    L += ["", "## Monitoring / analysis", "",
          f"- `squeue -u $USER -o \"%.9i %.9T %.22R %j\" | grep _s[0-9]_` ; logs in `outputs/slurm/<RUN_TAG>/train-<jobid>.out`.",
          "- A missing SFT alias is created by the first job of its group (`sft_candidates` -> `scripts/select_best_sft.py`, lowest final eval_loss).",
          f"- `python src/plot_grpo_mlp4_lr_transfer.py` reads `outputs/grpo_sft_best_{P['tag']}_*` and therefore picks these runs up as well "
          "(the run dir name ends in the seed tag); group by `run_dir` containing `_s<seed>_` to separate seeds.", ""]
    with open(doc_path(dry), "w") as f:
        f.write("\n".join(L))


def write_doc_grpo_clip(m, dry, rng):
    pg, clip = P["grpo"], P["clip"]
    mu, eps = clip["num_iterations"], ", ".join(f"2^{k}" for k in clip["eps_pow2"])
    L = [f"# {P['name']}: GRPO clipping-coefficient sweep on the `{P['tag']}` chain", "",
         f"Submitted {m['submitted_at']}{' (DRY RUN)' if m['dry_run'] else ''} by `scripts/launch_mlp4_chain.py --profile {m['profile']}` "
         f"(manifest with every job id / run dir: `docs/{os.path.basename(manifest_path(dry))}`).", "",
         "## Design", "",
         f"Clip coefficient epsilon in {{{eps}}} (symmetric clip: `epsilon_high` unset), `num_iterations` (mu) = {mu}, seeds "
         f"{m['seeds']}. Every run starts from the `{P['tag']}` chain's SFT checkpoint of its (task, arm, width) (the "
         f"`sft_best_{P['tag']}_<task>_<width>_<arm>` alias the LR sweep used) and keeps every other setting of its LR-sweep "
         "twin (steps, batch geometry, eval cadence, prompt template, caches). mu > 1 is what lets the clip act: with one "
         "optimizer step per generation batch and no vLLM, TRL's policy ratio is identically 1 and the clip never fires. "
         "`max_steps` counts optimizer steps, so a run sees 1/mu as many generation batches as its LR-sweep twin, and the "
         "learning rates below were tuned at mu = 1.", ""]
    L += ([P["notes"], ""] if P.get("notes") else [])
    L += ["## Settings", "",
          f"Jobs run with `{P['sbatch_common']}` and `{pg['gres']}`. Run dirs are real directories under `{P['out_root']}`"
          + (" and are symlinked into `outputs/` under the same name. " if P["link"] else ". ")
          + f"Steps: kodcode 1000, numina 500; ng 8, total batch 128. Per-device batch: {pg['pdbs']}. Time limits: {pg['time']}. "
          f"Extra keys: {pg['extra']}.", "",
          "| seed | task | arm | width | lr | epsilons | jobs |", "|---|---|---|---|---|---|---|"]
    g = collections.defaultdict(list)
    for r in m["grpo"]:
        g[(r["seed"], r["task"], r["arm"], r["width"])].append(r)
    for (seed, t, arm, w), rs in g.items():
        L.append(f"| {seed} | {t} | {arm} | {w} | 2^{rs[0]['lr_pow2']} | " + ", ".join(f"2^{r['eps_pow2']}" for r in rs)
                 + f" | {rng([r['job'] for r in rs])} |")
    L += ["", "## Monitoring / analysis", "",
          f"- `squeue -u $USER -o \"%.9i %.9T %.22R %j\" | grep _mu{mu}_eps` ; logs in `outputs/slurm/<RUN_TAG>/train-<jobid>.out`.",
          f"- Run names: `grpo_sft_best_{P['tag']}_<task>_<width>_<arm>_lr<lr>_ng8_<...>_{P['grpo_tag'].format(seed='<seed>')}"
          f"_mu{mu}_eps<eps>_lr<lr>` (eps as an exact decimal; the slurm RUN_TAG carries `eps2pow<k>`).",
          "- These dirs share the LR sweep's name prefix; `src/plot_grpo_mlp4_lr_transfer.py` (and everything built on its "
          "`collect`) skips names carrying `_mu<k>_eps`, so the LR-transfer figures do not read them.",
          "- `src/plot_grpo_clip_transfer.py` / `src/analyze_grpo_clip_transfer.py` have no templates for these run names yet. "
          "The logged `clip_ratio/region_mean` averages all mu iterations; multiply by mu/(mu-1) for the mean clipped "
          "fraction per off-policy iteration.", ""]
    with open(doc_path(dry), "w") as f:
        f.write("\n".join(L))


def write_doc_grpo_relaunch(m, dry, rng):
    pg = P["grpo"]
    L = [f"# {P['name']}: GRPO stage of the `{P['tag']}` chain, relaunched", "",
         f"Submitted {m['submitted_at']}{' (DRY RUN)' if m['dry_run'] else ''} by `scripts/launch_mlp4_chain.py --profile {m['profile']}` "
         f"(manifest with every job id / run dir: `docs/{os.path.basename(manifest_path(dry))}`).", "",
         "## Settings", "",
         f"Jobs run with `{P['sbatch_common']}` and `{pg['gres']}`; run dirs are real directories under `{P['out_root']}` with the "
         f"`{P['tag']}` chain's run names (seed 42). Steps: gsm8k 3000 (CompleteP) / 5000 (baseline), kodcode 1000, numina 500; "
         f"ng 8, total batch 128. Per-device batch: {pg['pdbs']}. Time limits: {pg['time']}. Extra keys: {pg['extra']}.", ""]
    L += ([P["notes"], ""] if P.get("notes") else [])
    L += ["## Starting SFT runs", "",
          "A group starts from the lowest-eval-loss finished SFT run among its candidates (`scripts/select_best_sft.py` at job "
          "start, linked at the `sft_best_*` alias) unless the profile pins one LR (`sft_pick`); a pinned group has a single candidate.", "",
          "| task | arm | width | SFT candidates (lr) | LRs | jobs | waits for |", "|---|---|---|---|---|---|---|"]
    g = collections.defaultdict(list)
    for r in m["grpo"]:
        g[(r["task"], r["arm"], r["width"])].append(r)
    for (t, arm, w), rs in g.items():
        lrs = [re.search(r"_lr([0-9.e-]+)$", c).group(1) for c in rs[0]["sft_candidates"]]
        cand = f"pinned {rs[0]['sft_pick']}" if rs[0].get("sft_pick") else "picker over " + ", ".join(lrs)
        L.append(f"| {t} | {arm} | {w} | {cand} | {len(rs)} (2^{max(r['lr_pow2'] for r in rs)}..2^{min(r['lr_pow2'] for r in rs)}) "
                 f"| {rng([r['job'] for r in rs])} | {('probe job ' + str(rs[0]['gate']) + ' (afterok)') if rs[0].get('gate') else '-'} |")
    L += ["", "## Monitoring", "",
          f"- `squeue -u $USER -p pli-c | grep {P['tag']}` ; logs in `outputs/slurm/<RUN_TAG>/train-<jobid>.out`.",
          "- A gated group stays pending (DependencyNeverSatisfied, not cancelled) if its probe job fails; clear it with "
          "`scontrol update JobId=<id> Dependency=` once the cause is understood.",
          "- Each finished run holds the final model, `eval_results.json` (final eval) and `trainer_state.json` (eval history).", ""]
    with open(doc_path(dry), "w") as f:
        f.write("\n".join(L))


def sft_jobs_from_manifest(path, dry=False):
    """(task, arm, width, depth) -> SFT job ids of a submitted chain manifest (for GRPO-only profiles whose SFT is still queued).
    A dry run of a profile whose chain is not submitted yet rehearses against the chain's dry-run manifest (ids None)."""
    if dry and not os.path.isfile(path):
        path = path.replace("_chain_manifest.json", "_chain_manifest.dryrun.json")
    with open(path) as f:
        m = json.load(f)
    if m.get("dry_run") and not dry:
        raise SystemExit(f"[ERROR] {path} is a dry-run manifest (no job ids)")
    jobs = collections.defaultdict(list)
    for r in m["sft"]:
        jobs[(r["task"], r["arm"], r["width"], r.get("depth", m.get("depth")))].append(r["job"])
    return dict(jobs)


def parse_gates(items):
    """--gate task=jobid ... -> {task: jobid}: a task's GRPO jobs start only after that (probe) job succeeded."""
    gates = {}
    for item in items or []:
        task, _, jid = item.partition("=")
        if task not in GRPO or not jid.isdigit():
            raise SystemExit(f"[ERROR] --gate expects task=jobid, got {item!r}")
        gates[task] = int(jid)
    return gates


def check_sft_pick(task, arm, s):
    """A pinned SFT run must be finished at submission (the picker would otherwise find no candidate at job start)."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    from select_best_sft import load_metrics
    run_dir = sft_run(task, arm, s, grpo_sft_lrs(task, arm, s)[0])["output_dir"]
    m = load_metrics(run_dir)
    if not (m["complete"] and m["loss"] is not None):
        raise SystemExit(f"[ERROR] pinned SFT run for {task} {arm} is not finished: {run_dir}")
    return m


def grpo_only_main(args, dry, points, arms, tasks):
    seeds = tuple(args.seeds) if args.seeds else tuple(P["seeds"])
    relaunch = seeds == (None,)   # the chain's own GRPO runs (seed 42, the chain's run names), not seed replicates
    clip = P.get("clip")          # clip-coefficient sweep: one LR per group, the clip grid instead of the LR grid
    gates = parse_gates(args.gate)
    sft_jobs = sft_jobs_from_manifest(P["sft_manifest"], dry) if P.get("sft_manifest") else {}
    manifest = {"profile": args.profile, "tag": P["tag"], "grpo_tag": P.get("grpo_tag"), "seeds": list(seeds),
                "clip": clip,
                "submitted_at": dt.datetime.now().isoformat(timespec="seconds"), "dry_run": dry,
                "out_root": P["out_root"], "template": P["template"], "axis": P.get("axis", "width"),
                "depth": P.get("depth"), "width": P.get("width"), "points": list(points),
                "account": P.get("account"), "sbatch_common": P["sbatch_common"],
                "sft_pick": P.get("sft_pick", {}), "gates": gates, "grpo": []}
    kind = ("relaunch" if relaunch else
            f"clip sweep eps=2^{list(clip['eps_pow2'])} mu={clip['num_iterations']} seeds={list(seeds)}" if clip else
            "seed replicates seeds=" + str(list(seeds)))
    print(f"[plan] profile={args.profile} GRPO-only {kind} of tag={P['tag']} "
          f"points={list(points)} arms={arms} tasks={tasks} | out_root={P['out_root']} | sbatch_common='{P['sbatch_common']}' "
          f"| gres='{P['grpo']['gres']}'")
    for seed in seeds:
        for task in tasks:
            for arm in arms:
                for s in arm_points(arm, points):
                    w, d = dims(s)
                    alias_path = os.path.join(P["out_root"], alias_name(task, arm, s))
                    if not os.path.lexists(alias_path):
                        print(f"[note] {alias_path} does not exist yet; the first job of the group links the best finished SFT run")
                    prepare_alias(alias_name(task, arm, s), dry)
                    all_runs = grpo_yaml_runs(task, arm, s, seed)
                    # `skip_done`: a run that finished in an earlier launch is kept and not resubmitted
                    finished = [bool(P.get("skip_done")) and grpo_finished(r["output_dir"]) for r in all_runs]
                    runs = [r for r, f in zip(all_runs, finished) if not f]
                    for r in runs:
                        prepare_dir(os.path.basename(r["output_dir"]), dry)
                    sids = sft_jobs.get((task, arm, w, d), [])
                    if P.get("sft_manifest") and not sids:
                        raise SystemExit(f"[ERROR] no SFT jobs for {task} {arm} {w}x{d} in {P['sft_manifest']}")
                    gate = gates.get(task)
                    if gate and sids:
                        raise SystemExit("[ERROR] --gate cannot be combined with a profile that depends on SFT jobs")
                    pick = P.get("sft_pick", {}).get(task, {}).get(arm)
                    pinned = check_sft_pick(task, arm, s) if pick else None
                    sft_note = (f"SFT run pinned to lr {pick} (eval loss {pinned['loss']:.4f}) instead of the lowest-eval-loss run"
                                if pick else "best finished SFT run picked at job start (lowest eval loss)")
                    after_note = (f"afterany SFT jobs {sids}" if sids else
                                  f"afterok probe job {gate}" if gate else "no dependencies")
                    cells = grpo_cells(task, arm, s)
                    sweep = (f"GRPO clip-coefficient sweep (mu {clip['num_iterations']}, lr 2^-{cells[0][0]}), " if clip
                             else "GRPO pow2 LR sweep, ")
                    ids = {}
                    if runs:
                        y = write_yaml(os.path.join(cfg_dir(dry), f"grpo_{task}_{arm}_{scale_label(s)}"
                                                    + ("" if seed is None else f"_s{seed}") + ".yaml"),
                                       f"{P['name']}: {sweep}" + ("" if seed is None else f"seed {seed}, ")
                                       + f"{task} {arm} width {w} depth {d}\n"
                                       f"(same SFT alias as the {P['tag']} chain; {sft_note}; {after_note})", runs)
                        # a failed probe must not cancel the group: the jobs stay pending (DependencyNeverSatisfied)
                        base = (dep("afterany", sids) if sids else
                                f"--dependency=afterok:{gate} --kill-on-invalid-dep=no" if gate else "")
                        ids = submit("submit_grpo.sh", y, base, [r["RUN_TAG"] for r in runs], dry)
                    for (n, eps), kept in zip(cells, finished):
                        r = grpo_run(task, arm, s, n, seed, eps)
                        clip_fields = ({} if eps is None else
                                       dict(eps_pow2=eps, epsilon=eps_decimal(eps), num_iterations=clip["num_iterations"]))
                        manifest["grpo"].append(dict(seed=seed, task=task, arm=arm, width=w, depth=d, lr_pow2=-n, lr=r["lr"],
                                                     **clip_fields,
                                                     tag=r["tag"], job=None if kept else ids[r["tag"]], reused=kept,
                                                     after=sids, gate=gate, sft_pick=pick,
                                                     sft_candidates=all_runs[0]["sft_candidates"].split(","),
                                                     alias=r["alias_path"],
                                                     run_name=r["name"], output_dir=r["output_dir"], time=r["time"]))
                    save_manifest(manifest, dry)
                    print(f"[{'relaunch' if seed is None else 'seed ' + str(seed)}] GRPO {task} {arm} {w}x{d}: {len(runs)} jobs "
                          f"{sorted(v for v in ids.values() if v)} ({sft_note}; {after_note})"
                          + (f"; {sum(finished)} run(s) finished earlier and kept" if any(finished) else ""))
    write_doc_grpo_only(manifest, dry)
    print(f"\n{'DRY RUN: ' if dry else ''}runs: {len(manifest['grpo'])}; manifest: {manifest_path(dry)}; doc: {doc_path(dry)}")
    return 0


# ----------------------------------------------------------------------------- main
def main():
    global P
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--widths", type=int, nargs="+", default=None, help="width-axis profiles: subset of the widths")
    ap.add_argument("--depths", type=int, nargs="+", default=None, help="depth-axis profiles: subset of the depths")
    ap.add_argument("--arms", nargs="+", default=None, help="default: the profile's `arms`, else both")
    ap.add_argument("--tasks", nargs="+", default=None, help="default: the profile's `tasks`, else gsm8k numina kodcode")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="GRPO-only profiles: seeds to replicate (default: the profile's)")
    ap.add_argument("--gate", nargs="+", default=None, metavar="TASK=JOBID",
                    help="GRPO-only profiles: a task's jobs start only after this (probe) job succeeded (afterok, "
                         "kept pending rather than cancelled if it fails)")
    ap.add_argument("--account", default=None,
                    help="SLURM account (default: the profile's, llama3b -> jthompson). On ailab use the account with "
                         "the highest fairshare (sshare -u $USER -o Account,User,FairShare -n); pli is rejected there.")
    args = ap.parse_args()
    P = dict(PROFILES[args.profile])
    resolve_account(P, args.account)
    dry = args.dry_run
    depth_axis = P.get("axis") == "depth"
    if (args.widths if depth_axis else args.depths):
        raise SystemExit("[ERROR] select scale points with --depths on a depth-axis profile and --widths on a width-axis one")
    points = list((args.depths if depth_axis else args.widths) or scale_points())
    bad = [s for s in points if s not in scale_points()]
    if bad:
        raise SystemExit(f"[ERROR] scale points {bad} are not in the profile's {list(scale_points())}")
    arms, tasks = args.arms or list(P.get("arms", ARMS)), args.tasks or list(P.get("tasks", TASKS))
    if P.get("grpo_only"):
        return grpo_only_main(args, dry, points, arms, tasks)
    pp = P["pretrain"]
    budget, steps = token_budget(), pretrain_steps()

    manifest = {"profile": args.profile, "tag": P["tag"], "submitted_at": dt.datetime.now().isoformat(timespec="seconds"),
                "dry_run": dry, "out_root": P["out_root"], "template": P["template"], "axis": P.get("axis", "width"),
                "depth": P.get("depth"), "width": P.get("width"), "points": points,
                "account": P.get("account"), "sbatch_common": P["sbatch_common"], "token_budget": budget,
                "tokens_per_step": TOKENS_PER_STEP, "pretrain_steps": steps,
                "pretrain": [], "sft": [], "grpo": []}
    print(f"[plan] profile={args.profile} tag={P['tag']} template={P['template']} {scale_desc()} -> points {points} "
          f"| {budget/1e9:g}B tokens -> {steps} steps; wd completep={pretrain_wd('completep')} baseline={pretrain_wd('baseline')} "
          f"| pretrain segments={pp['segments']} | out_root={P['out_root']} | sbatch_common='{P['sbatch_common']}'")

    # ---- 1. pretrain: one YAML per (arm, point, segment); segment k afterany segment k-1 --------
    pre_last = {}
    for arm in arms:
        for s in arm_points(arm, points):
            r = pretrain_run(arm, s)
            w, d = r["width"], r["depth"]
            if P.get("pretrain_done"):   # reuse a finished pretrain: verify, no job, no dependency for SFT
                done = os.path.join(r["output_dir"], "train_results.json")
                if not os.path.isfile(done):
                    raise SystemExit(f"[ERROR] profile expects a finished pretrain but {done} is missing")
                pre_last[(arm, s)] = None
                manifest["pretrain"].append(dict(arm=arm, width=w, depth=d, lr=r["lr"], wd=r["wd"], steps=r["steps"], tag=r["tag"],
                                                 segments=[], job=None, reused=True, run_name=r["name"],
                                                 output_dir=r["output_dir"], time=pp["time"][s]))
                save_manifest(manifest, dry)
                print(f"[stage 1] pretrain {arm} {w}x{d}: finished earlier, reused ({r['output_dir']})")
                continue
            if P.get("pretrain_from"):   # stage 1 belongs to another profile: reuse the run or wait for its job
                job = submitted_pretrain_job(r)
                pre_last[(arm, s)] = job
                manifest["pretrain"].append(dict(arm=arm, width=w, depth=d, lr=r["lr"], wd=r["wd"], steps=r["steps"], tag=r["tag"],
                                                 segments=[job] if job else [], job=job, reused=job is None,
                                                 submitted_by=P["pretrain_from"], run_name=r["name"],
                                                 output_dir=r["output_dir"], time=pp["time"][s]))
                save_manifest(manifest, dry)
                print(f"[stage 1] pretrain {arm} {w}x{d}: launched by {P['pretrain_from']}, "
                      + (f"job {job} still queued or running" if job else "finished") + f" ({r['output_dir']})")
                continue
            prepare_dir(os.path.basename(r["output_dir"]), dry)
            seg_ids = []
            for seg in range(1, pp["segments"] + 1):
                run = pretrain_yaml_run(arm, s, seg)
                y = write_yaml(os.path.join(cfg_dir(dry), f"pretrain_{arm}_{scale_label(s)}" + (f"_seg{seg}" if seg > 1 else "") + ".yaml"),
                               f"{P['name']} chain, stage 1: FineWeb-Edu pretrain, {arm} width {w} depth {d}, lr {r['lr']}, "
                               f"{budget/1e9:g}B tokens, segment {seg}/{pp['segments']} (generated by launch_mlp4_chain.py)", [run])
                base = dep("afterany", [seg_ids[-1]]) if seg_ids else ""
                ids = submit("submit_pretrain.sh", y, base, [run["RUN_TAG"]], dry)
                seg_ids.append(ids[run["RUN_TAG"]])
            pre_last[(arm, s)] = seg_ids[-1]
            manifest["pretrain"].append(dict(arm=arm, width=w, depth=d, lr=r["lr"], wd=r["wd"], steps=r["steps"],
                                             tag=r["tag"], segments=seg_ids, job=seg_ids[-1], run_name=r["name"],
                                             output_dir=r["output_dir"], time=pp["time"][s]))
            save_manifest(manifest, dry)
            print(f"[stage 1] pretrain {arm} {w}x{d}: {len(seg_ids)} segment job(s) {seg_ids}")

    if P.get("pretrain_only"):   # stage 1 only: SFT / GRPO from these pretrains are launched separately
        write_doc(manifest, dry)
        print(f"\n{'DRY RUN: ' if dry else ''}pretrain only: {len(manifest['pretrain'])} runs, "
              f"{sum(len(r['segments']) for r in manifest['pretrain'])} jobs; manifest: {manifest_path(dry)}; doc: {doc_path(dry)}")
        return 0

    # ---- 2. SFT (one YAML per (arm, point): tasks x LRs, afterok the last pretrain segment) ----
    sft_ids = {}
    for arm in arms:
        for s in arm_points(arm, points):
            w, d = dims(s)
            runs = sft_yaml_runs(arm, s, tasks)
            for r in runs:
                prepare_dir(os.path.basename(r["output_dir"]), dry)
            y = write_yaml(os.path.join(cfg_dir(dry), f"sft_{arm}_{scale_label(s)}.yaml"),
                           f"{P['name']} chain, stage 2: SFT, {arm} width {w} depth {d} (afterok pretrain)", runs)
            pid = pre_last[(arm, s)]
            ids = submit("submit_finetune.sh", y, dep("afterok", [pid]) if pid else "", [r["RUN_TAG"] for r in runs], dry)
            sft_ids.update(ids)
            for task in tasks:
                for lr in sft_lrs(task, arm, s):
                    r = sft_run(task, arm, s, lr)
                    manifest["sft"].append(dict(task=task, arm=arm, width=w, depth=d, lr=lr, tag=r["tag"],
                                                job=ids[r["tag"]], after=pid, run_name=r["name"],
                                                output_dir=r["output_dir"], time=tval(P["sft"]["time"][task], s)))
            save_manifest(manifest, dry)
            print(f"[stage 2] SFT {arm} {w}x{d}: {len(runs)} jobs {sorted(v for v in ids.values() if v)} "
                  f"({'afterok ' + str(pid) if pid else 'no dependency, pretrain finished earlier'})")

    # ---- 3. GRPO (one YAML per (task, arm, point), afterany the group's SFT jobs) ------------
    for task in tasks:
        for arm in arms:
            for s in arm_points(arm, points):
                w, d = dims(s)
                runs = grpo_yaml_runs(task, arm, s)
                prepare_alias(alias_name(task, arm, s), dry)
                for r in runs:
                    prepare_dir(os.path.basename(r["output_dir"]), dry)
                y = write_yaml(os.path.join(cfg_dir(dry), f"grpo_{task}_{arm}_{scale_label(s)}.yaml"),
                               f"{P['name']} chain, stage 3: GRPO pow2 LR sweep, {task} {arm} width {w} depth {d}\n"
                               f"(afterany the group's SFT jobs; best finished SFT run picked at job start)", runs)
                sids = [sft_ids[sft_run(task, arm, s, lr)["tag"]] for lr in sft_lrs(task, arm, s)]
                ids = submit("submit_grpo.sh", y, dep("afterany", sids), [r["RUN_TAG"] for r in runs], dry)
                for n, _ in grpo_cells(task, arm, s):
                    r = grpo_run(task, arm, s, n)
                    manifest["grpo"].append(dict(task=task, arm=arm, width=w, depth=d, lr_pow2=-n, lr=r["lr"],
                                                 tag=r["tag"], job=ids[r["tag"]], after=sids,
                                                 alias=r["alias_path"], run_name=r["name"],
                                                 output_dir=r["output_dir"], time=r["time"]))
                save_manifest(manifest, dry)
                print(f"[stage 3] GRPO {task} {arm} {w}x{d}: {len(runs)} jobs "
                      f"{sorted(v for v in ids.values() if v)} (afterany {sids})")

    write_doc(manifest, dry)
    n = {k: len(v) for k, v in manifest.items() if isinstance(v, list) and k in ("pretrain", "sft", "grpo")}
    n_jobs = sum(len(r["segments"]) for r in manifest["pretrain"] if not r.get("submitted_by")) + n["sft"] + n["grpo"]
    print(f"\n{'DRY RUN: ' if dry else ''}runs: {n}; jobs: {n_jobs}; manifest: {manifest_path(dry)}; doc: {doc_path(dry)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
