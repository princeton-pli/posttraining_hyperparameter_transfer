#!/usr/bin/env python
"""Pick the best numina SFT checkpoint per (parameterization, width) and launch
the numina GRPO learning-rate sweeps.

Stage 1 (sweep_params_finetune_numina{,_baseline}.yaml) trains numina SFT at
three learning rates for each of CompleteP/baseline x width 512/1024. This
script waits for those twelve runs, selects one checkpoint per group, writes the
two GRPO sweep configs, and submits them.

Learning rates are emitted as quoted YAML strings: submit_grpo.sh runs the
values through yaml.safe_load and str(), so an unquoted 0.000030517578125 would
reach run_grpo.sh as "3.0517578125e-05" and land in a differently-named output
directory than the equivalent runs on the other tasks.
"""

import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SFT_LRS = ["5e-4", "1e-3", "3e-3"]
GRPO_LRS = [
    "0.000030517578125",   # 2^-15
    "0.00006103515625",    # 2^-14
    "0.0001220703125",     # 2^-13
    "0.000244140625",      # 2^-12
    "0.00048828125",       # 2^-11
]

PRETRAIN = {
    ("completep", 512): "pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3",
    ("completep", 1024): "pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3",
    ("baseline", 512): "pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4",
    ("baseline", 1024): "pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4",
}

# 500 held-out examples, so generation accuracy carries a standard error of
# about 1pp; differences below that are noise and fall through to eval_loss.
ACC_NOISE = 0.01


def sft_run_name(param, width, sft_lr):
    tag = "_baseline" if param == "baseline" else ""
    return (f"finetune_{PRETRAIN[(param, width)]}_NuminaMath-CoT_lr{sft_lr}"
            f"_{width}_depth8{tag}_5000steps_lr{sft_lr}")


def load_sft_metrics(run_dir):
    """Return (late_accuracy, final_eval_loss) or None if the run has no evals."""
    states = []
    for root, _, files in os.walk(run_dir):
        if "trainer_state.json" in files:
            states.append(os.path.join(root, "trainer_state.json"))
    if not states:
        return None
    best = max(states, key=lambda p: len(json.load(open(p))["log_history"]))
    hist = json.load(open(best))["log_history"]
    accs = [e["eval/generation_accuracy"] for e in hist if "eval/generation_accuracy" in e]
    losses = [e["eval_loss"] for e in hist if "eval_loss" in e]
    if not accs:
        return None
    late_acc = sum(accs[-2:]) / len(accs[-2:])
    return late_acc, (losses[-1] if losses else float("inf"))


def wait_for_sft(timeout_s, poll_s=300):
    deadline = time.time() + timeout_s
    while True:
        pending = []
        for param in ("completep", "baseline"):
            for width in (512, 1024):
                for lr in SFT_LRS:
                    d = os.path.join(REPO, "outputs", sft_run_name(param, width, lr))
                    if not os.path.exists(os.path.join(d, "all_results.json")):
                        pending.append(os.path.basename(d))
        if not pending:
            print("[wait] all 12 numina SFT runs complete", flush=True)
            return True
        queued = subprocess.run(
            ["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j"],
            capture_output=True, text=True).stdout
        still_queued = any("numina" in line for line in queued.splitlines())
        print(f"[wait] {len(pending)} SFT run(s) incomplete, "
              f"{'jobs still in queue' if still_queued else 'NO numina jobs in queue'}",
              flush=True)
        if not still_queued:
            print("[wait] nothing left in the queue; proceeding with what finished",
                  flush=True)
            return False
        if time.time() > deadline:
            print("[wait] timed out", flush=True)
            return False
        time.sleep(poll_s)


def select_checkpoints():
    chosen = {}
    for param in ("completep", "baseline"):
        for width in (512, 1024):
            scored = []
            for lr in SFT_LRS:
                name = sft_run_name(param, width, lr)
                m = load_sft_metrics(os.path.join(REPO, "outputs", name))
                if m is None:
                    print(f"  [skip] {param} w{width} sft_lr={lr}: no eval data")
                    continue
                scored.append((lr, m[0], m[1], name))
            if not scored:
                print(f"  [ERROR] {param} w{width}: no usable SFT run")
                continue
            top_acc = max(s[1] for s in scored)
            contenders = [s for s in scored if s[1] >= top_acc - ACC_NOISE]
            pick = min(contenders, key=lambda s: s[2])
            for lr, acc, loss, _ in sorted(scored, key=lambda s: s[0]):
                mark = "  <-- chosen" if lr == pick[0] else ""
                print(f"  {param:9s} w{width:4d} sft_lr={lr:5s} "
                      f"late_acc={acc:.4f} eval_loss={loss:.4f}{mark}")
            if len(contenders) > 1:
                print(f"    ({len(contenders)} within {ACC_NOISE:.2f} accuracy; "
                      f"broke tie on eval_loss)")
            chosen[(param, width)] = pick[3]
    return chosen


def render_yaml(param, chosen):
    tag = "_baseline" if param == "baseline" else ""
    label = "baseline (standard parameterization)" if param == "baseline" else "CompleteP"
    head = f"""# GRPO Training Sweep — NuminaMath-CoT, {label}
# Generated by scripts/launch_numina_grpo.py.
#
# SFT checkpoints are the best learning rate per width from
# sweep_params_finetune_numina{tag}.yaml, selected on late generation accuracy
# with eval_loss breaking ties inside the +/-{ACC_NOISE:.2f} noise band.
#
# max_steps is 500 rather than the 1000-3000 used on the other tasks: numina
# runs at roughly 25 s/step with 1024-token completions, so a 3000-step run
# needs ~21h and the earlier sweep was killed by the 12h wall clock. 500 steps
# lands near 3.5h and fits the default limit. "500steps" is in the run name
# because max_steps is not otherwise part of it, so a longer rerun would
# silently overwrite these output directories.
#
# Usage:
#   SWEEP_PARAMS_YAML=scripts/config/sweep_params_grpo_numina{tag}.yaml ./scripts/submit_grpo.sh

runs:
"""
    body = []
    for width in (512, 1024):
        key = (param, width)
        if key not in chosen:
            continue
        body.append(f"\n### {width} depth 8\n")
        for lr in GRPO_LRS:
            postfix = f"numina_{width}_depth8{tag}_500steps_lr{lr}"
            body.append(f"""
  - RUN_TAG: "grpo_{postfix}"
    model_name_or_path: "outputs/{chosen[key]}"
    dataset_name: "AI-MO/NuminaMath-CoT"
    reward_mode: "auto"
    prompt_template_path: "scripts/config/prompt_templates.json"
    prompt_template_key: "qwen_math_boxed"
    train_tokenized_cache: "/scratch/gpfs/CSES/ydong/data/numina-grpo-llama1b"
    learning_rate: "{lr}"
    max_steps: 500
    num_generations: 8
    per_device_train_batch_size: 2
    total_batch_size: 128
    max_prompt_length: 512
    max_completion_length: 1024
    eval_holdout_size: 500
    eval_steps: 100
    save_steps: 250
    logging_steps: 50
    run_name_postfix: "{postfix}"
    project_name: "posttraining-grpo-math"
""")
    return head + "".join(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-hours", type=float, default=24.0)
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.no_wait:
        wait_for_sft(args.wait_hours * 3600)

    print("\n=== SFT checkpoint selection ===")
    chosen = select_checkpoints()
    if len(chosen) != 4:
        print(f"[ERROR] expected 4 checkpoints, got {len(chosen)}; not submitting")
        return 1

    for param in ("completep", "baseline"):
        tag = "_baseline" if param == "baseline" else ""
        path = os.path.join(REPO, "scripts", "config",
                            f"sweep_params_grpo_numina{tag}.yaml")
        with open(path, "w") as f:
            f.write(render_yaml(param, chosen))
        print(f"\nwrote {path}")
        if args.dry_run:
            continue
        env = dict(os.environ, SWEEP_PARAMS_YAML=path)
        r = subprocess.run([os.path.join(REPO, "scripts", "submit_grpo.sh")],
                           cwd=REPO, env=env, capture_output=True, text=True)
        print(r.stdout.strip())
        if r.returncode != 0:
            print(r.stderr.strip(), file=sys.stderr)
            return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
