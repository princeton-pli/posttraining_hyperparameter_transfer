"""Materialize the verified IF SFT dataset for offline finetuning.

Joins UniLu/IF_multi_constraints_upto5_SFT (prompt/response pairs generated
with Gemma and kept only when they pass the IFBench evaluator) with the
ground_truth constraint specs of allenai/IF_multi_constraints_upto5 on the
shared ``key`` column, and saves the result with ``save_to_disk``:

    python scripts/prepare_if_sft.py --out_dir data/if_sft

Produces data/if_sft/train with columns key / prompt / response /
ground_truth, consumable via dataset_path in run_finetune.sh (task=if).
ground_truth is carried through so the SFT generation eval can score
completions with the same constraint checkers the GRPO reward uses
(components/if_reward.score_if_response).

Both hub datasets must already be in the local HF cache (or run on a node
with internet access).
"""

import argparse
import logging
import os

from datasets import load_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_SFT_DATASET = "UniLu/IF_multi_constraints_upto5_SFT"
_RLVR_DATASET = "allenai/IF_multi_constraints_upto5"


def main():
    parser = argparse.ArgumentParser(description="Prepare the verified IF SFT split")
    parser.add_argument("--out_dir", default="data/if_sft",
                        help="Output directory; the joined split is written to <out_dir>/train.")
    args = parser.parse_args()

    sft = load_dataset(_SFT_DATASET, split="train")
    rlvr = load_dataset(_RLVR_DATASET, split="train")
    logger.info("Loaded %s (%d rows) and %s (%d rows)",
                _SFT_DATASET, len(sft), _RLVR_DATASET, len(rlvr))

    # ground_truth is stored as its string repr — the same raw form the GRPO
    # pipeline passes as the solution column (if_reward parses it).
    gt_by_key = {}
    prompt_by_key = {}
    for row in rlvr:
        gt_by_key.setdefault(row["key"], str(row["ground_truth"]))
        msgs = row["messages"] or []
        prompt_by_key.setdefault(row["key"], msgs[0]["content"] if msgs else "")

    missing = [k for k in sft["key"] if k not in gt_by_key]
    if missing:
        raise RuntimeError(
            f"{len(missing)} SFT keys have no ground_truth in {_RLVR_DATASET} "
            f"(first: {missing[:3]}); refusing to write a partial join.")

    prompt_mismatches = sum(
        1 for k, p in zip(sft["key"], sft["prompt"]) if prompt_by_key.get(k) != p)
    logger.info("Prompt text differs from the RLVR messages content in %d/%d rows",
                prompt_mismatches, len(sft))

    joined = sft.map(
        lambda ex: {"ground_truth": gt_by_key[ex["key"]]},
        desc="Joining ground_truth by key",
    )

    out_path = os.path.join(args.out_dir, "train")
    joined.save_to_disk(out_path)
    logger.info("Saved %d examples to %s (columns: %s)",
                len(joined), out_path, joined.column_names)


if __name__ == "__main__":
    main()
