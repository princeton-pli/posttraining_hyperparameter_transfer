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


def pow2_lr(n):
    """Exact decimal string for 2^-n, matching the quoted LRs of the old sweeps."""
    return format(Decimal(2) ** -n, "f")


def sbatch_args(gres, time):
    return " ".join(x for x in (P["sbatch_common"], gres, f"--time={time}") if x)


def pretrain_run(arm, w):
    lr, steps, d, tag = PRETRAIN_LR[arm], PRETRAIN_STEPS, P["depth"], P["tag"]
    postfix = f"{w}_depth{d}{sfx(arm)}_{steps}steps_fineweb_{tag}_lr{lr}"
    name = f"pretrain_llama_lr{lr}_{postfix}"
    run_tag = f"pretrain_llama{sfx(arm)}_{tag}_{steps}steps_fineweb_lr{lr}_{w}_depth{d}"
    return dict(arm=arm, width=w, lr=lr, steps=steps, wd=PRETRAIN_WD[arm], postfix=postfix,
                name=name, tag=run_tag, output_dir=os.path.join(P["out_root"], name))


def sft_run(task, arm, w, lr):
    pre = pretrain_run(arm, w)
    postfix = f"{task}_{w}_depth{P['depth']}{sfx(arm)}_{P['tag']}_lr{lr}"
    name = f"finetune_{pre['name']}_{SFT[task]['ds_slug']}_lr{lr}_{postfix}"
    run_tag = f"finetune_llama_{task}_{w}_depth{P['depth']}{sfx(arm)}_{P['tag']}_lr{lr}"
    return dict(task=task, arm=arm, width=w, lr=lr, postfix=postfix, name=name, tag=run_tag,
                pretrain=pre, output_dir=os.path.join(P["out_root"], name))


def alias_name(task, arm, w):
    return f"sft_best_{P['tag']}_{task}_{w}_{arm}"


def grpo_run(task, arm, w, n):
    lr = pow2_lr(n)
    spec = GRPO[task]
    postfix = spec["postfix"](w, P["depth"], sfx(arm), P["tag"], lr)
    alias = alias_name(task, arm, w)
    name = f"grpo_{alias}_lr{lr}_ng8_{postfix}"
    return dict(task=task, arm=arm, width=w, n=n, lr=lr, postfix=postfix, name=name,
                tag=spec["tag"](w, P["depth"], sfx(arm), P["tag"], n), alias=alias,
                alias_path=os.path.join(P["out_root"], alias), output_dir=os.path.join(P["out_root"], name))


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


def pretrain_yaml_run(arm, w, segment):
    r = pretrain_run(arm, w)
    pp = P["pretrain"]
    d = {
        "RUN_TAG": r["tag"] + (f"_seg{segment}" if segment > 1 else ""),
        "model_name_or_path": "llama", "from_pretrained": "False",
        "template_config": P["template"],
        "proper_scaling": proper(arm), "data_mode": "text", "text_column": "text",
        "dataset_name": "HuggingFaceFW/fineweb-edu", "dataset_config": "sample-10BT",
        "train_tokenized_cache": FINEWEB_CACHE, "max_seq_length": SEQ_LEN,
        "learning_rate": r["lr"], "max_steps": r["steps"],
        "per_device_train_batch_size": pp["pdbs"][w], "total_batch_size": TOTAL_BATCH,
        "warmup_steps": 500, "weight_decay": r["wd"],
        "save_steps": 1000, "eval_steps": 1000, "eval_holdout_size": 1000,
        "set_hidden_size": w, "set_num_hidden_layers": P["depth"], "mlp_ratio": 4,
        "run_name_postfix": r["postfix"], "project_name": PRETRAIN_PROJECT[arm],
        "output_dir": r["output_dir"],
    }
    d.update(pp["extra"])
    if pp["segments"] > 1:   # all segments share one W&B run
        d["WANDB_RESUME_RUN_ID"] = hashlib.md5(r["name"].encode()).hexdigest()[:16]
    d["SBATCH_ARGS"] = sbatch_args(pp["gres"], pp["time"][w])
    return d


def sft_yaml_runs(arm, w, tasks):
    runs = []
    ps = P["sft"]
    for task in tasks:
        spec = SFT[task]
        for lr in spec["lrs"]:
            r = sft_run(task, arm, w, lr)
            d = {"RUN_TAG": r["tag"], "model_name_or_path": r["pretrain"]["output_dir"]}
            if spec.get("tokenizer_from_model"):
                d["tokenizer_name_or_path"] = r["pretrain"]["output_dir"]
            d.update({"from_pretrained": "True", "proper_scaling": proper(arm)})
            d.update(spec["keys"])
            d.update({"learning_rate": lr, "per_device_train_batch_size": ps["pdbs"][task][w]})
            d.update(ps["extra"])
            d.update(ps.get("extra_by_task", {}).get(task, {}))
            d.update({
                "run_name_postfix": r["postfix"], "project_name": spec["project"][arm],
                "output_dir": r["output_dir"], "SBATCH_ARGS": sbatch_args(ps["gres"], ps["time"][task]),
            })
            runs.append(d)
    return runs


def grpo_yaml_runs(task, arm, w):
    spec, pg = GRPO[task], P["grpo"]
    hi, lo = pg["grid"][task][w]
    cands = ",".join(sft_run(task, arm, w, lr)["output_dir"] for lr in SFT[task]["lrs"])
    runs = []
    for n in range(hi, lo - 1, -1):
        r = grpo_run(task, arm, w, n)
        d = {"RUN_TAG": r["tag"], "model_name_or_path": r["alias_path"], "sft_candidates": cands,
             "proper_scaling": proper(arm)}
        d.update(spec["keys"])
        d.update({"learning_rate": r["lr"], "max_steps": spec["max_steps"][arm],
                  "per_device_train_batch_size": pg["pdbs"][task][w]})
        d.update(pg["extra"])
        d.update(pg.get("extra_by_task", {}).get(task, {}))
        d.update({
            "run_name_postfix": r["postfix"], "project_name": spec["project"][arm],
            "output_dir": r["output_dir"], "SBATCH_ARGS": sbatch_args(pg["gres"], pg["time"][task][arm]),
        })
        runs.append(d)
    return runs


# ----------------------------------------------------------------------------- dirs
def prepare_dir(name, dry):
    """Create the real run dir (and the outputs/ symlink when out_root is elsewhere); refuse a non-empty dir."""
    real, link = os.path.join(P["out_root"], name), os.path.join(LINK_ROOT, name)
    if os.path.isdir(real) and os.listdir(real):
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
    L = [f"# {P['name']} chain: pretrain (fixed {TOKEN_BUDGET/1e9:g}B tokens) -> SFT -> GRPO after the intermediate-size fix", "",
         f"Submitted {m['submitted_at']}{' (DRY RUN)' if m['dry_run'] else ''} by `scripts/launch_mlp4_chain.py --profile {m['profile']}` "
         f"(manifest with every job id / run dir: `docs/{os.path.basename(manifest_path(dry))}`).", "",
         "## Why", "",
         "Until 2026-11-06 `configure_custom_llama_config` left `intermediate_size` at the Llama-3.2-1B template value (8192) at "
         "every width, so every existing checkpoint has an 8192-wide MLP (ratio 16 / 8 / 4 at widths 512 / 1024 / 2048) and, under "
         "CompleteP, `down_proj` was never width-scaled. The fix derives `intermediate_size = mlp_ratio (4) x hidden_size` "
         "(or `set_intermediate_size`) and `base_intermediate_size = 4 x base_hidden_size`. This chain uses the fixed model family, "
         f"the same data and post-training hyper-parameters as the original runs, and pretrains on a fixed {TOKEN_BUDGET/1e9:g}B-token budget. "
         f"All run names carry `{P['tag']}`.", "",
         "## Model / partition / storage", "",
         f"Template config `{P['template']}`, depth {P['depth']}, widths {list(P['widths'])}"
         + (f", extra pretrain keys {pp['extra']}" if pp["extra"] else "") + ". "
         + (f"Jobs run with `{P['sbatch_common']}`; pretrain `{pp['gres']}`, SFT/GRPO `{ps['gres']}`. " if P["sbatch_common"] else "Jobs use the pli defaults of the run-script headers. ")
         + f"Run dirs are real directories under `{P['out_root']}`"
         + (" and are symlinked into `outputs/` under the same name. " if P["link"] else ". ")
         + f"SFT extra keys {ps['extra']}" + (f" (per task {ps['extra_by_task']})" if ps.get("extra_by_task") else "")
         + f"; GRPO extra keys {pg['extra']}"
         + (f"; GRPO per-task extras {pg['extra_by_task']}" if pg.get("extra_by_task") else "") + ".", "",
         ] + ([P["notes"], ""] if P.get("notes") else []) + [
         f"## Stage 1: pretrain (FineWeb-Edu sample-10BT, batch {TOTAL_BATCH} x {SEQ_LEN} = {TOKENS_PER_STEP} tokens/step)", "",
         f"`max_steps = ceil({TOKEN_BUDGET/1e9:g}e9 / {TOKENS_PER_STEP}) = {PRETRAIN_STEPS}` "
         f"({PRETRAIN_STEPS * TOKENS_PER_STEP / 1e9:.4f}B tokens). CompleteP weight decay follows the rule of the old configs, "
         f"`wd x max_steps = {WD_STEPS_PRODUCT:g}` (a fixed decay time-scale as a fraction of the run): "
         f"{WD_STEPS_PRODUCT:g} / {PRETRAIN_STEPS} = {PRETRAIN_WD['completep']}. Baseline keeps its flat 0.1. "
         "Learning rates are the ones that produced the checkpoints the old SFT runs started from. "
         + (f"Each pretrain is submitted as {pp['segments']} chained segments (`afterany`, `auto_resume=1`): a segment that finds "
            "`train_results.json` exits immediately, otherwise it resumes from the newest complete checkpoint; SFT depends on the last segment. "
            if pp["segments"] > 1 else ""), "",
         "| arm | width | lr | wd | steps | time/segment | jobs (segments) | run dir |", "|---|---|---|---|---|---|---|---|"]
    for r in m["pretrain"]:
        L.append(f"| {r['arm']} | {r['width']} | {r['lr']} | {r['wd']} | {r['steps']} | {r['time']} | "
                 f"{', '.join(str(j) for j in r['segments'])} | `{r['run_name']}` |")
    L += ["", "## Stage 2: SFT, 3-LR sweep per task (`afterok` the pretrain, `--kill-on-invalid-dep=yes`)", "",
          "Grids are the ones the original sweeps used: gsm8k / numina 5e-4, 1e-3, 3e-3; kodcode 1e-4, 3e-4, 1e-3 (both arms, all widths). "
          f"Per-device batch: {ps['pdbs']}. Time limits: {ps['time']}.", "",
          "| arm | width | tasks x LRs | jobs | after pretrain |", "|---|---|---|---|---|"]
    g = collections.defaultdict(list)
    for r in m["sft"]:
        g[(r["arm"], r["width"])].append(r)
    for (arm, w), rs in g.items():
        L.append(f"| {arm} | {w} | {len(rs)} | {rng([r['job'] for r in rs])} | {rs[0]['after']} |")
    L += ["", "## Stage 3: GRPO power-of-two LR sweep (`afterany` the 3 SFT jobs of the group)", "",
          "Steps: gsm8k 3000 (CompleteP) / 5000 (baseline), kodcode 1000, numina 500; ng 8, total batch 128. "
          f"Per-device batch: {pg['pdbs']}. Time limits: {pg['time']}.", "",
          "Each GRPO job starts by running `scripts/select_best_sft.py` over the group's three SFT run dirs "
          "(`sft_candidates` in the YAML, handled in `scripts/run_grpo.sh`), picks the finished run with the lowest final `eval_loss` "
          "(the rule that chose every existing GRPO starting point; the numina launcher's accuracy rule agrees 12/12 on the old sweeps), "
          f"links it at the alias `sft_best_{P['tag']}_<task>_<width>_<arm>` under the run-dir root and writes `selected_sft.json` into its run dir. "
          "Run names embed the alias, so they are stable regardless of which SFT LR wins.", "",
          "| task | arm | width | LRs | jobs | after SFT jobs |", "|---|---|---|---|---|---|"]
    g = collections.defaultdict(list)
    for r in m["grpo"]:
        g[(r["task"], r["arm"], r["width"])].append(r)
    for (t, arm, w), rs in g.items():
        L.append(f"| {t} | {arm} | {w} | {len(rs)} (2^{max(r['lr_pow2'] for r in rs)}..2^{min(r['lr_pow2'] for r in rs)}) "
                 f"| {rng([r['job'] for r in rs])} | {':'.join(str(s) for s in rs[0]['after'])} |")
    L += ["", "## Monitoring / failure handling", "",
          f"- `squeue -u $USER -o \"%.9i %.9T %.22R %j\" | grep {P['tag']}` ; logs in `outputs/slurm/<RUN_TAG>/train-<jobid>.out`.",
          "- A failed pretrain (last segment) cancels its 9 SFT jobs (`kill-on-invalid-dep`); its GRPO groups then start, find no finished SFT candidate and exit 1 quickly.",
          "- A failed SFT learning rate does not block GRPO: the group proceeds with the remaining finished candidates (`afterany`).",
          "- To resubmit part of the chain, delete the empty run dirs it would reuse (the launcher refuses non-empty dirs) and call "
          "the launcher with `--tasks/--arms/--widths`; it always submits all three stages for the selection.",
          f"- Analysis: `src/plot_grpo_task_lr_transfer.py` does not know the `{P['tag']}` run names yet; add templates built from the manifest "
          "(`run_name` fields) before plotting.", ""]
    with open(doc_path(dry), "w") as f:
        f.write("\n".join(L))


# ----------------------------------------------------------------------------- main
def main():
    global P
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--widths", type=int, nargs="+", default=None)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--account", default=None,
                    help="SLURM account (default: the profile's, llama3b -> jthompson). On ailab use the account with "
                         "the highest fairshare (sshare -u $USER -o Account,User,FairShare -n); pli is rejected there.")
    args = ap.parse_args()
    P = dict(PROFILES[args.profile])
    resolve_account(P, args.account)
    dry = args.dry_run
    widths, arms, tasks = args.widths or list(P["widths"]), args.arms, args.tasks
    pp = P["pretrain"]

    manifest = {"profile": args.profile, "tag": P["tag"], "submitted_at": dt.datetime.now().isoformat(timespec="seconds"),
                "dry_run": dry, "out_root": P["out_root"], "template": P["template"], "depth": P["depth"],
                "account": P.get("account"), "sbatch_common": P["sbatch_common"], "token_budget": TOKEN_BUDGET, "tokens_per_step": TOKENS_PER_STEP, "pretrain_steps": PRETRAIN_STEPS,
                "pretrain": [], "sft": [], "grpo": []}
    print(f"[plan] profile={args.profile} tag={P['tag']} template={P['template']} widths={widths} depth={P['depth']} "
          f"| {TOKEN_BUDGET/1e9:g}B tokens -> {PRETRAIN_STEPS} steps; wd completep={PRETRAIN_WD['completep']} baseline=0.1 "
          f"| pretrain segments={pp['segments']} | out_root={P['out_root']} | sbatch_common='{P['sbatch_common']}'")

    # ---- 1. pretrain: one YAML per (arm, width, segment); segment k afterany segment k-1 --------
    pre_last = {}
    for arm in arms:
        for w in widths:
            r = pretrain_run(arm, w)
            prepare_dir(os.path.basename(r["output_dir"]), dry)
            seg_ids = []
            for seg in range(1, pp["segments"] + 1):
                run = pretrain_yaml_run(arm, w, seg)
                y = write_yaml(os.path.join(cfg_dir(dry), f"pretrain_{arm}_{w}" + (f"_seg{seg}" if seg > 1 else "") + ".yaml"),
                               f"{P['name']} chain, stage 1: FineWeb-Edu pretrain, {arm} width {w} depth {P['depth']}, "
                               f"{TOKEN_BUDGET/1e9:g}B tokens, segment {seg}/{pp['segments']} (generated by launch_mlp4_chain.py)", [run])
                base = dep("afterany", [seg_ids[-1]]) if seg_ids else ""
                ids = submit("submit_pretrain.sh", y, base, [run["RUN_TAG"]], dry)
                seg_ids.append(ids[run["RUN_TAG"]])
            pre_last[(arm, w)] = seg_ids[-1]
            manifest["pretrain"].append(dict(arm=arm, width=w, lr=r["lr"], wd=r["wd"], steps=r["steps"],
                                             tag=r["tag"], segments=seg_ids, job=seg_ids[-1], run_name=r["name"],
                                             output_dir=r["output_dir"], time=pp["time"][w]))
            save_manifest(manifest, dry)
            print(f"[stage 1] pretrain {arm} {w}: {len(seg_ids)} segment job(s) {seg_ids}")

    # ---- 2. SFT (one YAML per (arm, width): 3 tasks x 3 LRs, afterok the last pretrain segment) ----
    sft_ids = {}
    for arm in arms:
        for w in widths:
            runs = sft_yaml_runs(arm, w, tasks)
            for r in runs:
                prepare_dir(os.path.basename(r["output_dir"]), dry)
            y = write_yaml(os.path.join(cfg_dir(dry), f"sft_{arm}_{w}.yaml"),
                           f"{P['name']} chain, stage 2: SFT 3-LR sweep, {arm} width {w} (afterok pretrain)", runs)
            pid = pre_last[(arm, w)]
            ids = submit("submit_finetune.sh", y, dep("afterok", [pid]), [r["RUN_TAG"] for r in runs], dry)
            sft_ids.update(ids)
            for task in tasks:
                for lr in SFT[task]["lrs"]:
                    r = sft_run(task, arm, w, lr)
                    manifest["sft"].append(dict(task=task, arm=arm, width=w, lr=lr, tag=r["tag"],
                                                job=ids[r["tag"]], after=pid, run_name=r["name"],
                                                output_dir=r["output_dir"], time=P["sft"]["time"][task]))
            save_manifest(manifest, dry)
            print(f"[stage 2] SFT {arm} {w}: {len(runs)} jobs {sorted(v for v in ids.values() if v)} (afterok {pid})")

    # ---- 3. GRPO (one YAML per (task, arm, width), afterany the 3 SFT jobs) ------------------
    for task in tasks:
        for arm in arms:
            for w in widths:
                runs = grpo_yaml_runs(task, arm, w)
                prepare_alias(alias_name(task, arm, w), dry)
                for r in runs:
                    prepare_dir(os.path.basename(r["output_dir"]), dry)
                y = write_yaml(os.path.join(cfg_dir(dry), f"grpo_{task}_{arm}_{w}.yaml"),
                               f"{P['name']} chain, stage 3: GRPO pow2 LR sweep, {task} {arm} width {w}\n"
                               f"(afterany the 3 SFT jobs; best finished SFT run picked at job start)", runs)
                sids = [sft_ids[sft_run(task, arm, w, lr)["tag"]] for lr in SFT[task]["lrs"]]
                ids = submit("submit_grpo.sh", y, dep("afterany", sids), [r["RUN_TAG"] for r in runs], dry)
                hi, lo = P["grpo"]["grid"][task][w]
                for n in range(hi, lo - 1, -1):
                    r = grpo_run(task, arm, w, n)
                    manifest["grpo"].append(dict(task=task, arm=arm, width=w, lr_pow2=-n, lr=r["lr"],
                                                 tag=r["tag"], job=ids[r["tag"]], after=sids,
                                                 alias=r["alias_path"], run_name=r["name"],
                                                 output_dir=r["output_dir"], time=P["grpo"]["time"][task][arm]))
                save_manifest(manifest, dry)
                print(f"[stage 3] GRPO {task} {arm} {w}: {len(runs)} jobs "
                      f"{sorted(v for v in ids.values() if v)} (afterany {sids})")

    write_doc(manifest, dry)
    n = {k: len(v) for k, v in manifest.items() if isinstance(v, list)}
    n_jobs = sum(len(r["segments"]) for r in manifest["pretrain"]) + n["sft"] + n["grpo"]
    print(f"\n{'DRY RUN: ' if dry else ''}runs: {n}; jobs: {n_jobs}; manifest: {manifest_path(dry)}; doc: {doc_path(dry)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
