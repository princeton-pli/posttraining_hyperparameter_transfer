#!/usr/bin/env python
"""From-scratch width-transfer chain: stand-alone alignment parametrization vs CompleteP.

    pretrain (20 tokens per parameter)  ->  KodCode SFT  ->  KodCode GRPO learning-rate sweep

at widths 256 and 1024, once per arm.  The arms share everything except the width scaling:

    completep   CompleteP, as in every earlier chain (base width 512)
    align       the alignment-exponent rule of arXiv 2604.27077 as the whole width parametrization
                (``standalone`` spec, see alignment_lr.py): no CompleteP width factor in any stage

Both arms are the same model and optimizer at the base width 512, so the base learning rates tuned
there for CompleteP (pretrain 1e-3, KodCode SFT 1e-3) are the tuned values of both; the test is
which rule carries a GRPO learning rate from width 256 to width 1024 (analyze_chain.py).

Recipe, following the earlier 20-tokens-per-parameter chain (9650 / 19301 / 38601 steps at widths
512 / 1024 / 2048) with the current architecture (MLP = 4 x hidden):
  pretrain  FineWeb-Edu, 256 x 2048 tokens per step, max_steps = round(20 x parameters / 524288),
            lr 1e-3, weight decay with wd x max_steps = 1100, warmup 500, cosine to 10 %.
  SFT       KodCode-Light-RL-10K, the usual 3-LR grid (1e-4, 3e-4, 1e-3), 400 steps.
  GRPO      KodCode, 1000 steps, 8 generations, batch 128, lr 2^-16 .. 2^-11, seed 42, starting
            from the lr 1e-3 SFT run of its own (arm, width): the learning rate CompleteP's picker
            chose at widths 512 / 1024 / 2048 of the fixed-budget chain.  A fixed SFT learning rate
            (not a per-cell pick) keeps the comparison a transfer test at every stage.

Jobs are chained with afterok dependencies (SFT behind its pretrain, GRPO behind its lr 1e-3 SFT
run) and submitted through the existing scripts/submit_*.sh.  Re-running the launcher is safe: a
finished run is skipped, a run whose job is still queued or running is depended on, anything else
is (re)submitted.

    python src/practical/chain.py --dry-run                  # write the YAMLs, check the submit scripts
    python src/practical/chain.py --account ailab-c-rse      # submit (partition from --partition)
    python src/practical/chain.py --stages grpo --arms align # a subset
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"
CONFIG_DIR = REPO / "scripts" / "config" / "practical"
FINEWEB_CACHE = "/scratch/gpfs/CSES/ydong/data/fineweb-edu-sample10BT-llama3.2-1B"

TOTAL_BATCH, SEQ_LEN = 256, 2048
TOKENS_PER_STEP = TOTAL_BATCH * SEQ_LEN          # 524288: text packing fills every sequence
VOCAB = 128256                                   # Llama-3.2-1B tokenizer
HEADS, KV_HEADS, HEAD_DIM = 32, 8, 64            # template values, the same at every width
WD_STEPS_PRODUCT = 1100.0                        # the rule behind every CompleteP pretrain weight decay

CHAIN = {
    "name": "kodcode_tpp20_w256_w1024",
    "title": "KodCode, 20 tokens per parameter, widths 256 and 1024: alignment parametrization vs CompleteP",
    "tag": "tpp20",
    "task": "kodcode",
    "widths": (256, 1024),
    "depth": 8,
    "base_width": 512,
    "mlp_ratio": 4,
    "template": "meta-llama/Llama-3.2-1B",
    "tokens_per_param": 20,
    "arms": {
        "completep": {"label": "CompleteP", "tag": "", "spec": None},
        "align": {"label": "alignment exponents (3/4), stand-alone", "tag": "align-mid",
                  "spec": "scripts/config/practical/align_mid_standalone_w512base_mlp4.json"},
    },
    "pretrain": {
        "lr": "1e-3", "warmup_steps": 500,
        "pdbs": {256: 8, 1024: 8}, "gpus": {256: 4, 1024: 4},
        # Local H100 probes (2026-12-04, 40 steps incl. start-up): width 256 5.3 s/step on 1 GPU -> ~1.3 s on 4
        # (3145 steps ~1.2 h); width 1024 4.15 s/step on 2 GPUs -> ~2.1 s on 4 (15461 steps ~9 h; the earlier
        # 8-GPU runs' 0.71 s/step would give 6.1 h). Checkpoints every 1000 steps + auto_resume cover a timeout.
        "time": {256: "02:00:00", 1024: "11:30:00"},
        # Model-only snapshots for measuring alignment exponents along the run (step 0 = initial weights).
        "snapshot_steps": "0,30,100,300,1000,3000",
        "project": "posttraining",
    },
    "sft": {
        "lrs": ["1e-4", "3e-4", "1e-3"], "grpo_from": "1e-3", "ds_slug": "KodCode-Light-RL-10K",
        "pdbs": 16, "gpus": 2, "time": "01:30:00",          # measured 0.75 h on 2 H100 at widths 512-2048
        "project": "posttraining-finetune-kodcode",
        "keys": dict(
            task="kodcode", dataset_name="KodCode/KodCode-Light-RL-10K",
            train_tokenized_cache="data/kodcode/train_tokenized", seed=42,
            eval_holdout_size=500, max_seq_length=1024, max_new_tokens=512, max_steps=400,
            per_device_eval_batch_size=16, total_batch_size=128, warmup_steps=100,
            weight_decay=0.01, eval_steps=200, save_steps=500, max_eval_samples=250, save_total_limit=1,
        ),
    },
    "grpo": {
        "grid": (16, 11),                                   # lr = 2^-16 .. 2^-11
        "pdbs": 16, "gpus": 2, "time": "06:00:00",          # measured 2.4-4.3 h of training + <= 18 min final eval
        "project": "posttraining-grpo-kodcode",
        "keys": dict(
            dataset_name="KodCode/KodCode-Light-RL-10K", reward_mode="auto",
            train_tokenized_cache="/scratch/gpfs/CSES/ydong/data/kodcode-grpo-llama", seed=42,
            max_steps=1000, num_generations=8, total_batch_size=128, filter_prompt_length="False",
            max_prompt_length=1024, max_completion_length=512, eval_holdout_size=500,
            save_steps=2000,                                # > max_steps: final model + trainer_state.json only
        ),
    },
}
CHAINS = {CHAIN["name"]: CHAIN}


# ----------------------------------------------------------------------------- sizes
def n_params(width: int, depth: int, mlp_ratio: int = 4) -> int:
    """Parameter count of the scaled Llama (untied embeddings, no biases), as pretrain.py reports it."""
    attn = width * HEADS * HEAD_DIM * 2 + width * KV_HEADS * HEAD_DIM * 2        # q, o + k, v
    mlp = 3 * width * (mlp_ratio * width)
    return 2 * VOCAB * width + depth * (attn + mlp + 2 * width) + width


def pretrain_steps(c: dict, width: int) -> int:
    return round(c["tokens_per_param"] * n_params(width, c["depth"], c["mlp_ratio"]) / TOKENS_PER_STEP)


def pretrain_wd(c: dict, width: int) -> float:
    return round(WD_STEPS_PRODUCT / pretrain_steps(c, width), 9)


def pow2_lr(n: int) -> str:
    """Exact decimal of 2^-n, the form used in run names."""
    return format(Decimal(2) ** -n, "f")


# ----------------------------------------------------------------------------- names
def arm_tag(c: dict, arm: str, sep: str = "_") -> str:
    t = c["arms"][arm]["tag"]
    return f"{c['tag']}{sep}{t}" if t else c["tag"]


def pretrain_run(c: dict, arm: str, w: int) -> dict:
    lr, steps, d = c["pretrain"]["lr"], pretrain_steps(c, w), c["depth"]
    postfix = f"{w}_depth{d}_{steps}steps_fineweb_{arm_tag(c, arm)}_lr{lr}"
    name = f"pretrain_llama_lr{lr}_{postfix}"
    return dict(stage="pretrain", arm=arm, width=w, lr=lr, steps=steps, wd=pretrain_wd(c, w), postfix=postfix,
                name=name, tag=f"llama_{arm_tag(c, arm)}_{steps}steps_lr{lr}_{w}_depth{d}", output_dir=str(OUTPUTS / name))


def sft_run(c: dict, arm: str, w: int, lr: str) -> dict:
    pre, d = pretrain_run(c, arm, w), c["depth"]
    postfix = f"{c['task']}_{w}_depth{d}_{arm_tag(c, arm)}_lr{lr}"
    name = f"finetune_{pre['name']}_{c['sft']['ds_slug']}_lr{lr}_{postfix}"
    return dict(stage="sft", arm=arm, width=w, lr=lr, postfix=postfix, name=name, pretrain=pre,
                tag=f"llama_{c['task']}_{w}_depth{d}_{arm_tag(c, arm)}_lr{lr}", output_dir=str(OUTPUTS / name))


def alias_name(c: dict, arm: str, w: int) -> str:
    """Stable short path of the SFT run a GRPO group starts from (run_grpo.sh links it at job start)."""
    return f"sft_{arm_tag(c, arm)}_{c['task']}_{w}"


def grpo_run(c: dict, arm: str, w: int, n: int) -> dict:
    lr, d = pow2_lr(n), c["depth"]
    postfix = f"{c['task']}_sft_{w}_depth{d}_{arm_tag(c, arm)}_lr{lr}"
    alias = alias_name(c, arm, w)
    name = f"grpo_{alias}_lr{lr}_ng{c['grpo']['keys']['num_generations']}_{postfix}"
    return dict(stage="grpo", arm=arm, width=w, n=n, lr=lr, postfix=postfix, name=name, alias=alias,
                tag=f"{c['task']}_{w}_{arm_tag(c, arm)}_lr2pow-{n}", output_dir=str(OUTPUTS / name))


def grpo_grid(c: dict):
    hi, lo = c["grpo"]["grid"]
    return list(range(hi, lo - 1, -1))


# ----------------------------------------------------------------------------- state of a run
WEIGHTS = ("model.safetensors", "pytorch_model.bin")


def finished(run: dict) -> bool:
    d = Path(run["output_dir"])
    marker = {"pretrain": "train_results.json", "sft": "eval_results.json", "grpo": "all_results.json"}[run["stage"]]
    return (d / marker).exists() and any((d / f).exists() for f in WEIGHTS)


def queue_state(job) -> str:
    if not job:
        return ""
    out = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True).stdout.strip()
    return out.splitlines()[0] if out else ""


# ----------------------------------------------------------------------------- YAML
def yval(v) -> str:
    return repr(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else json.dumps(str(v))


def write_yaml(path: Path, header: str, runs: list) -> None:
    lines = [f"# {h}" for h in header.strip().splitlines()] + ["", "runs:"]
    for r in runs:
        lines.append(f'  - RUN_TAG: {yval(r["RUN_TAG"])}')
        lines += [f"    {k}: {yval(v)}" for k, v in r.items() if k != "RUN_TAG"]
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def sbatch_args(common: str, gpus: int, time: str) -> str:
    return f"{common} --gres=gpu:{gpus} --time={time}"


def spec_keys(c: dict, arm: str) -> dict:
    spec = c["arms"][arm]["spec"]
    if spec and not (REPO / spec).exists():
        raise SystemExit(f"[ERROR] spec of arm {arm!r} is missing: {spec}")
    return {"alignment_spec": spec} if spec else {}


def pretrain_yaml(c: dict, r: dict, common: str) -> dict:
    p, w = c["pretrain"], r["width"]
    return {
        "RUN_TAG": r["tag"], "model_name_or_path": "llama", "from_pretrained": "False",
        "template_config": c["template"], "proper_scaling": "True", "base_hidden_size": c["base_width"],
        "data_mode": "text", "text_column": "text",
        "dataset_name": "HuggingFaceFW/fineweb-edu", "dataset_config": "sample-10BT",
        "train_tokenized_cache": FINEWEB_CACHE, "max_seq_length": SEQ_LEN,
        "learning_rate": r["lr"], "max_steps": r["steps"],
        "per_device_train_batch_size": p["pdbs"][w], "total_batch_size": TOTAL_BATCH,
        "warmup_steps": p["warmup_steps"], "weight_decay": r["wd"],
        "save_steps": 1000, "eval_steps": 1000, "eval_holdout_size": 1000, "save_total_limit": 2, "auto_resume": 1,
        "set_hidden_size": w, "set_num_hidden_layers": c["depth"], "mlp_ratio": c["mlp_ratio"],
        "snapshot_steps": p["snapshot_steps"], **spec_keys(c, r["arm"]),
        "run_name_postfix": r["postfix"], "project_name": p["project"], "output_dir": r["output_dir"],
        "SBATCH_ARGS": sbatch_args(common, p["gpus"][w], p["time"][w]),
    }


def sft_yaml(c: dict, r: dict, common: str) -> dict:
    s, pre = c["sft"], r["pretrain"]["output_dir"]
    return {
        "RUN_TAG": r["tag"], "model_name_or_path": pre, "tokenizer_name_or_path": pre,
        "from_pretrained": "True", "proper_scaling": "True", **s["keys"],
        "learning_rate": r["lr"], "per_device_train_batch_size": s["pdbs"], **spec_keys(c, r["arm"]),
        "run_name_postfix": r["postfix"], "project_name": s["project"], "output_dir": r["output_dir"],
        "SBATCH_ARGS": sbatch_args(common, s["gpus"], s["time"]),
    }


def grpo_yaml(c: dict, r: dict, common: str) -> dict:
    g = c["grpo"]
    start = sft_run(c, r["arm"], r["width"], c["sft"]["grpo_from"])
    return {
        "RUN_TAG": r["tag"], "model_name_or_path": str(OUTPUTS / r["alias"]), "sft_candidates": start["output_dir"],
        "proper_scaling": "True", **g["keys"],
        "learning_rate": r["lr"], "per_device_train_batch_size": g["pdbs"], **spec_keys(c, r["arm"]),
        "run_name_postfix": r["postfix"], "project_name": g["project"], "output_dir": r["output_dir"],
        "SBATCH_ARGS": sbatch_args(common, g["gpus"], g["time"]),
    }


# ----------------------------------------------------------------------------- submit
JOBID_RE = re.compile(r"Train job id: (\d+)\s+\(tag: (.+?)\)")
SCRIPTS = {"pretrain": "submit_pretrain.sh", "sft": "submit_finetune.sh", "grpo": "submit_grpo.sh"}


def submit(stage: str, yaml_path: Path, sbatch_base: str, tags: list, dry: bool) -> dict:
    env = dict(os.environ, SWEEP_PARAMS_YAML=str(yaml_path), SBATCH_ARGS_BASE=sbatch_base, REPO_ROOT=str(REPO))
    if dry:
        env["SUBMIT_TRAIN"] = "0"
    r = subprocess.run(["bash", str(REPO / "scripts" / SCRIPTS[stage])], cwd=REPO, env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    m = re.search(r"Processed (\d+) run\(s\)", out)
    if r.returncode != 0 or not m or int(m.group(1)) != len(tags):
        print(out, file=sys.stderr)
        raise SystemExit(f"[ERROR] {SCRIPTS[stage]} failed on {yaml_path}")
    if dry:
        return {t: None for t in tags}
    ids = {tag: int(jid) for jid, tag in JOBID_RE.findall(out)}
    missing = [t for t in tags if t not in ids]
    if missing:
        print(out, file=sys.stderr)
        raise SystemExit(f"[ERROR] no job id parsed for tags: {missing}")
    return ids


def dep(job) -> str:
    return f"--dependency=afterok:{job} --kill-on-invalid-dep=yes" if job else ""


def manifest_path(c: dict, dry: bool) -> Path:
    return REPO / "docs" / f"practical_{c['name']}_manifest{'.dryrun' if dry else ''}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chain", default=CHAIN["name"], choices=list(CHAINS))
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--widths", nargs="+", type=int, default=None)
    ap.add_argument("--stages", nargs="+", default=["pretrain", "sft", "grpo"], choices=["pretrain", "sft", "grpo"])
    ap.add_argument("--partition", default="ailab")
    ap.add_argument("--account", required=False, default=None,
                    help="SLURM account (pli-c: pli; ailab: the ailab-c-* account with the earliest test-only start)")
    ap.add_argument("--cpus-per-gpu", type=int, default=8)
    ap.add_argument("--mem-per-gpu", default="60G")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    c = CHAINS[args.chain]
    dry = args.dry_run
    if not dry and not args.account:
        raise SystemExit("[ERROR] --account is required to submit")
    arms = args.arms or list(c["arms"])
    widths = args.widths or list(c["widths"])
    common = (f"--partition={args.partition} --account={args.account or 'ACCOUNT'} "
              f"--cpus-per-gpu={args.cpus_per_gpu} --mem-per-gpu={args.mem_per_gpu}")
    cfg = CONFIG_DIR / (c["name"] + ("_dryrun" if dry else ""))

    mpath = manifest_path(c, dry)
    manifest = json.loads(mpath.read_text()) if mpath.exists() and not dry else {"chain": c["name"], "runs": {}}
    known = manifest["runs"]                         # run name -> record of the latest submission

    def live_job(run):
        """Job id of a run that is still queued or running, else None."""
        rec = known.get(run["name"])
        return rec["job"] if rec and queue_state(rec["job"]) in ("PENDING", "RUNNING", "CONFIGURING") else None

    def record(run, job, yaml_path, y):
        known[run["name"]] = dict(stage=run["stage"], arm=run["arm"], width=run["width"], lr=run["lr"], tag=y["RUN_TAG"],
                                  job=job, output_dir=run["output_dir"], yaml=str(yaml_path.relative_to(REPO)),
                                  sbatch=y["SBATCH_ARGS"], submitted=f"{datetime.now():%Y-%m-%d %H:%M}",
                                  spec=y.get("alignment_spec"))

    def launch(stage, arm, w, runs, to_yaml, upstream_job):
        """Submit the unfinished, unqueued runs of one (stage, arm, width) group behind upstream_job."""
        todo = []
        for run in runs:
            if finished(run):
                print(f"[skip] {run['name']}: finished")
            elif live_job(run):
                print(f"[skip] {run['name']}: job {live_job(run)} is {queue_state(live_job(run)).lower()}")
            else:
                leftovers = set(os.listdir(run["output_dir"])) - {"selected_sft.json"} if os.path.isdir(run["output_dir"]) else set()
                if leftovers and stage != "pretrain":      # an interrupted pretrain resumes from its last checkpoint
                    raise SystemExit(f"[ERROR] refusing to reuse the unfinished, non-empty run dir {run['output_dir']}")
                todo.append(run)
        if not todo:
            return
        ys = [to_yaml(c, run, common) for run in todo]
        path = cfg / f"{stage}_{arm}_{w}.yaml"
        write_yaml(path, f"{c['title']}\n{stage}, arm {arm}, width {w}. Generated by src/practical/chain.py on "
                         f"{datetime.now():%Y-%m-%d %H:%M}; do not edit by hand.", ys)
        ids = submit(stage, path, dep(upstream_job), [y["RUN_TAG"] for y in ys], dry)
        for run, y in zip(todo, ys):
            record(run, ids[y["RUN_TAG"]], path, y)
            print(f"[{'dry' if dry else 'job'}] {stage:8s} {arm:10s} w{w:<5d} {y['RUN_TAG']}: {ids[y['RUN_TAG']]}"
                  f"{'  after ' + str(upstream_job) if upstream_job else ''}")

    def upstream(run):
        """Dependency for jobs that need `run`: nothing if it finished, its live job id otherwise."""
        if finished(run):
            return None
        job = live_job(run)
        if job is None and not dry:
            raise SystemExit(f"[ERROR] {run['name']} is neither finished nor queued; include its stage in --stages")
        return job

    for arm in arms:
        for w in widths:
            pre = pretrain_run(c, arm, w)
            if "pretrain" in args.stages:
                launch("pretrain", arm, w, [pre], pretrain_yaml, None)
            if "sft" in args.stages:
                launch("sft", arm, w, [sft_run(c, arm, w, lr) for lr in c["sft"]["lrs"]], sft_yaml, upstream(pre))
            if "grpo" in args.stages:
                start = sft_run(c, arm, w, c["sft"]["grpo_from"])
                alias = OUTPUTS / alias_name(c, arm, w)
                if alias.exists() and not alias.is_symlink():
                    raise SystemExit(f"[ERROR] alias path {alias} exists and is not a symlink")
                launch("grpo", arm, w, [grpo_run(c, arm, w, n) for n in grpo_grid(c)], grpo_yaml, upstream(start))
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest -> {mpath.relative_to(REPO)}")


if __name__ == "__main__":
    main()
