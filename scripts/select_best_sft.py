#!/usr/bin/env python
"""Pick the best *finished* SFT run among candidate run directories.

Rule: lowest final eval_loss (eval_results.json).  Verified 2026-11-06 against the
twelve 3-LR SFT sweeps at widths 512/1024 (gsm8k, numina, kodcode x CompleteP,
baseline): this picks exactly the run every existing GRPO sweep started from, and
so does the late-generation-accuracy rule of scripts/launch_numina_grpo.py (12/12
each).  eval_loss is used because it needs no checkpoint trainer_state.json; the
late generation accuracy (mean of the last two `eval/generation_accuracy` entries
in the longest trainer_state.json) is recorded alongside for reference.

A candidate is eligible only when it finished: eval_results.json and the final
model weights exist in the run dir root.  Weights are either one file or, for
models above the 5 GB shard size (the 3B runs), an index plus every shard it lists.

CLI prints the chosen run dir on stdout (nothing on failure, exit 1) and a table
on stderr; --out writes the full scoring as JSON.  Used by scripts/run_grpo.sh
when `sft_candidates` is set, and by scripts/launch_mlp4_chain.py.
"""

import argparse
import json
import os
import sys

WEIGHT_FILES = ("pytorch_model.bin", "model.safetensors")
SHARD_INDEXES = ("pytorch_model.bin.index.json", "model.safetensors.index.json")
RULE = "lowest final eval_loss (eval_results.json)"


def _longest_state(run_dir):
    best, best_len = None, -1
    for root, _, files in os.walk(run_dir, followlinks=True):
        if "trainer_state.json" not in files:
            continue
        p = os.path.join(root, "trainer_state.json")
        try:
            n = len(json.load(open(p)).get("log_history", []))
        except Exception:
            continue
        if n > best_len:
            best, best_len = p, n
    return best


def has_final_weights(run_dir):
    """True if the run dir root holds the final model: a single weight file or a complete set of shards."""
    if any(os.path.exists(os.path.join(run_dir, f)) for f in WEIGHT_FILES):
        return True
    for index in SHARD_INDEXES:
        path = os.path.join(run_dir, index)
        if not os.path.exists(path):
            continue
        try:
            shards = set(json.load(open(path))["weight_map"].values())
        except Exception:
            continue
        if shards and all(os.path.exists(os.path.join(run_dir, shard)) for shard in shards):
            return True
    return False


def load_metrics(run_dir):
    """Return a dict with keys dir, complete, loss (final eval_loss or None), acc (or None)."""
    m = {"dir": run_dir, "complete": False, "acc": None, "loss": None}
    if not os.path.isdir(run_dir):
        return m
    has_weights = has_final_weights(run_dir)
    res_path = os.path.join(run_dir, "eval_results.json")
    if not (has_weights and os.path.exists(res_path)):
        return m
    m["complete"] = True
    try:
        m["loss"] = float(json.load(open(res_path))["eval_loss"])
    except Exception:
        m["loss"] = None
    state = _longest_state(run_dir)
    if state is not None:
        hist = json.load(open(state)).get("log_history", [])
        accs = [e["eval/generation_accuracy"] for e in hist if "eval/generation_accuracy" in e]
        if accs:
            m["acc"] = sum(accs[-2:]) / len(accs[-2:])
    return m


def select(candidates):
    """Return (chosen_dir_or_None, scored_list)."""
    scored = [load_metrics(c) for c in candidates]
    eligible = [s for s in scored if s["complete"] and s["loss"] is not None]
    if not eligible:
        return None, scored
    pick = min(eligible, key=lambda s: s["loss"])
    for s in scored:
        s["chosen"] = s is pick
    return pick["dir"], scored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, help="comma-separated SFT run dirs")
    ap.add_argument("--out", default="", help="write scoring JSON here")
    args = ap.parse_args()
    cands = [c for c in args.candidates.split(",") if c]
    chosen, scored = select(cands)
    print(f"[select_best_sft] rule: {RULE}", file=sys.stderr)
    for s in scored:
        acc = "   -  " if s["acc"] is None else f"{s['acc']:.4f}"
        loss = "   -  " if s["loss"] is None else f"{s['loss']:.4f}"
        flag = "chosen" if s.get("chosen") else ("" if s["complete"] else "incomplete")
        print(f"[select_best_sft]   loss={loss} acc={acc} {flag:10s} {s['dir']}", file=sys.stderr)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"chosen": chosen, "rule": RULE, "candidates": scored}, f, indent=2)
    if chosen is None:
        print("[select_best_sft] no finished candidate", file=sys.stderr)
        return 1
    print(chosen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
