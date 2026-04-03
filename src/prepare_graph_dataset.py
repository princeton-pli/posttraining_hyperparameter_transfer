"""Convert ProsQA graph JSON files to JSONL for GRPO training.

Each JSON record has:
  question  - the full logical-reasoning problem statement
  answer    - ground-truth answer, e.g. "Olivia is a dotarevus."

The output JSONL uses only these two columns; train_grpo.py loads them via
  --dataset_path <file> --prompt_column question --solution_column answer

Usage:
    python src/prepare_graph_dataset.py \
        --input_dir data/graph \
        --output_dir data/graph/processed \
        [--splits train valid test]
"""

import argparse
import json
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SPLIT_FILENAME = {
    "train": "prosqa_hard_train.json",
    "valid": "prosqa_hard_valid.json",
    "test": "prosqa_hard_test.json",
}


def convert_split(input_path: str, output_path: str) -> int:
    with open(input_path) as f:
        records = json.load(f)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as out:
        for rec in records:
            row = {
                "question": rec["question"],
                "answer": rec["answer"],
            }
            out.write(json.dumps(row) + "\n")

    return len(records)


def main():
    parser = argparse.ArgumentParser(description="Prepare ProsQA graph data for GRPO.")
    parser.add_argument(
        "--input_dir",
        default="data/graph",
        help="Directory containing prosqa_hard_{split}.json files.",
    )
    parser.add_argument(
        "--output_dir",
        default="data/graph/processed",
        help="Directory where processed JSONL files are written.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid", "test"],
        choices=list(SPLIT_FILENAME.keys()),
        help="Which splits to process.",
    )
    args = parser.parse_args()

    for split in args.splits:
        fname = SPLIT_FILENAME[split]
        input_path = os.path.join(args.input_dir, fname)
        output_path = os.path.join(args.output_dir, f"{split}.jsonl")

        if not os.path.exists(input_path):
            logger.warning("Input file not found, skipping: %s", input_path)
            continue

        n = convert_split(input_path, output_path)
        logger.info("%-6s  %5d examples  →  %s", split, n, output_path)


if __name__ == "__main__":
    main()
