"""Materialize GSM8k-Aug (zen-E/GSM8k-Aug) to disk as HF Arrow datasets.

The hub repo stores each split as one JSON object of column lists
({"question": [...], "cot": [...], "answer": [...]}), which `load_dataset`
cannot parse. This script downloads the two files and saves each split with
``save_to_disk`` so the SFT / GRPO pipeline can use it offline:

    python scripts/prepare_gsm8k_aug.py --out_dir data/gsm8k-aug

Produces data/gsm8k-aug/{train,test} (385620 / 1319 examples) with columns
question / cot / answer, consumable via dataset_path / eval_dataset_path
(see scripts/config/sample_sft_gsm8k.yaml and sample_grpo_gsm8k.yaml).
"""

import argparse
import json
import logging
import os

from datasets import Dataset
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_REPO = "zen-E/GSM8k-Aug"
_FILES = {"train": "gsm8k_aug_train.json", "test": "gsm8k_test.json"}
_COLUMNS = ("question", "cot", "answer")


def main():
    parser = argparse.ArgumentParser(description="Prepare GSM8k-Aug splits for offline use")
    parser.add_argument("--out_dir", default="data/gsm8k-aug",
                        help="Output directory; one subdir per split is written.")
    args = parser.parse_args()

    for split, filename in _FILES.items():
        path = hf_hub_download(_REPO, filename, repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            columns = json.load(f)
        ds = Dataset.from_dict({c: [str(v) for v in columns[c]] for c in _COLUMNS})
        out_path = os.path.join(args.out_dir, split)
        ds.save_to_disk(out_path)
        logger.info("Saved %d examples to %s", len(ds), out_path)


if __name__ == "__main__":
    main()
