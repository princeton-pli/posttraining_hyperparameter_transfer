#!/usr/bin/env python3
"""Pre-tokenize a plain-text corpus (e.g. FineWeb-Edu) into an Arrow cache.

pretrain.py (data_mode='text') loads `--train_tokenized_cache` with
`load_from_disk` and trains fully offline. Tokenization, however, needs to
download / read the raw dataset, so it is split out into this single-process
step (mirroring scripts/prebuild_grpo_cache.py). The produced cache has exactly
one `input_ids` column (one EOS-terminated row per document) — the same format
pretrain._tokenize_text emits and that TextPackingCollator consumes.

Example (builds the default sample-10BT cache used by the fineweb sweep):

    python scripts/prebuild_fineweb_cache.py \
        --dataset_name HuggingFaceFW/fineweb-edu \
        --dataset_config sample-10BT \
        --tokenizer meta-llama/Llama-3.2-1B \
        --cache /scratch/gpfs/CSES/ydong/data/fineweb-edu-sample10BT-llama3.2-1B
"""
from __future__ import annotations

import argparse
import os

from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_name", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset_config", default="sample-10BT")
    p.add_argument("--dataset_split", default="train")
    p.add_argument("--text_column", default="text")
    p.add_argument("--tokenizer", default="meta-llama/Llama-3.2-1B")
    p.add_argument("--cache", required=True, help="Output dir for save_to_disk.")
    p.add_argument("--num_proc", type=int, default=8)
    args = p.parse_args()

    if os.path.exists(args.cache):
        print(f"Cache already exists, skipping: {args.cache}")
        return

    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_id = tok.eos_token_id

    load_kwargs = {}
    if args.dataset_config:
        load_kwargs["name"] = args.dataset_config
    ds = load_dataset(args.dataset_name, split=args.dataset_split, **load_kwargs)
    print(f"Loaded {len(ds)} raw documents from {args.dataset_name} ({args.dataset_config})")

    def tokenize_fn(examples):
        tokenized = tok(examples[args.text_column], add_special_tokens=False, truncation=False)
        return {"input_ids": [ids + [eos_id] for ids in tokenized["input_ids"]]}

    ds = ds.map(
        tokenize_fn,
        batched=True,
        remove_columns=ds.column_names,
        desc="Tokenizing (text)",
        num_proc=args.num_proc,
    )

    ds.save_to_disk(args.cache)
    print(f"Saved tokenized cache ({len(ds)} documents) -> {args.cache}")


if __name__ == "__main__":
    main()
