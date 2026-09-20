#!/usr/bin/env python3
"""Pre-build prepared (formatted+filtered) GRPO Arrow caches in a single process.

train_grpo.py loads `--train_tokenized_cache` / `--eval_tokenized_cache` with
`load_from_disk` and skips all JSON loading and `.map` formatting when the cache
exists and its `grpo_prepare_config.json` metadata matches the run config. When
multiple ranks build that cache simultaneously they race on the HuggingFace JSON
builder cache (one rank's `.incomplete` arrow file disappears under another).

Building the cache once, here, avoids that race entirely. The formatting mirrors
train_grpo._prepare_split for the graph task: no prompt template (plain string
`f"{question}{sep}"`), no steps column (solution == answer), filter empty
solutions, filter prompts longer than max_prompt_length.

This script needs only `datasets` + `transformers` (no torch/trl/modeling).
"""
from __future__ import annotations

import argparse
import json
import os

from datasets import load_dataset
from transformers import AutoTokenizer


def build(raw_path, cache_path, tokenizer, *, sep, max_prompt_length,
          prompt_col="question", solution_col="answer", num_proc=8, label="train"):
    if os.path.exists(cache_path):
        print(f"[{label}] cache already exists, skipping: {cache_path}")
        return

    ds = load_dataset("json", data_files=raw_path, split="train", keep_in_memory=True)
    print(f"[{label}] loaded {len(ds)} raw examples from {raw_path}")

    def _format(example):
        # Mirrors train_grpo._prepare_split: empty template -> plain string prompt.
        prompt = f"{example[prompt_col]}{sep}"
        return {"prompt": prompt, "solution": example[solution_col]}

    ds = ds.map(_format, remove_columns=ds.column_names, num_proc=num_proc)

    before = len(ds)
    ds = ds.filter(lambda x: bool(x["solution"]), num_proc=num_proc)
    print(f"[{label}] filtered missing solutions: {before} -> {len(ds)}")

    before = len(ds)
    def _within(example):
        return len(tokenizer.encode(example["prompt"])) <= max_prompt_length
    ds = ds.filter(_within, num_proc=num_proc)
    print(f"[{label}] filtered long prompts: {before} -> {len(ds)}")

    # Metadata MUST byte-for-byte match train_grpo.prepare_grpo_datasets's
    # cache_metadata dict for the cache to be accepted.
    metadata = {
        "prompt_col": prompt_col,
        "solution_col": solution_col,
        "steps_col": None,
        "sep": sep,
        "prompt_template": "",      # DEFAULT_PROMPT
        "is_chat": False,           # llama tokenizer has no chat template
        "filter_missing": True,
        "filter_length": True,
        "max_prompt_length": max_prompt_length,
    }

    ds.save_to_disk(cache_path)
    with open(os.path.join(cache_path, "grpo_prepare_config.json"), "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
    print(f"[{label}] saved prepared cache ({len(ds)} examples) -> {cache_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True, help="Tokenizer dir (a checkpoint).")
    p.add_argument("--train_json", required=True)
    p.add_argument("--eval_json", required=True)
    p.add_argument("--train_cache", required=True)
    p.add_argument("--eval_cache", required=True)
    p.add_argument("--sep", default="##")
    p.add_argument("--max_prompt_length", type=int, default=1024)
    p.add_argument("--num_proc", type=int, default=8)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    build(args.train_json, args.train_cache, tok, sep=args.sep,
          max_prompt_length=args.max_prompt_length, num_proc=args.num_proc, label="train")
    build(args.eval_json, args.eval_cache, tok, sep=args.sep,
          max_prompt_length=args.max_prompt_length, num_proc=args.num_proc, label="eval")


if __name__ == "__main__":
    main()
