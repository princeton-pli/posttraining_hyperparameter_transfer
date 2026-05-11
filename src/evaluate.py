"""Evaluate a checkpoint on a test file by greedy-generating the answer and
checking whether the ground-truth `answer` string appears in the model output.

Prompt format matches `pretrain.py`: `f"{question}{sep}"`. The model is expected
to continue with the answer (and optionally reasoning steps before it).

Example:

  python -m src.evaluate \
      --model_name_or_path outputs/pretrain_llama_lr5e-4_256_depth4_graph \
      --test_file data/graph/graph_simple_min_depth2_per_depth_target6_nodes15_test.json
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import List

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Allow `python -m src.evaluate` and `python src/evaluate.py` both.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeling_llama_nov20 import ScaledLlamaForCausalLM  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("evaluate")


def _is_scaled_llama_checkpoint(config) -> bool:
    archs = getattr(config, "architectures", None) or []
    if any("ScaledLlamaForCausalLM" in a for a in archs):
        return True
    return bool(getattr(config, "proper_scaling", False))


def load_model_and_tokenizer(model_path: str, tokenizer_path: str, bf16: bool):
    logger.info("Loading tokenizer from: %s", tokenizer_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
    # Left-pad so generation works on a padded batch.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading model from: %s", model_path)
    config = AutoConfig.from_pretrained(model_path)
    torch_dtype = torch.bfloat16 if bf16 else None

    if _is_scaled_llama_checkpoint(config):
        logger.info("Detected ScaledLlamaForCausalLM checkpoint — using custom class.")
        model = ScaledLlamaForCausalLM.from_pretrained(
            model_path, config=config, torch_dtype=torch_dtype,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, config=config, torch_dtype=torch_dtype,
        )

    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    logger.info("Model on %s, dtype=%s", device, next(model.parameters()).dtype)
    return model, tokenizer, device


@torch.no_grad()
def generate_batch(
    model,
    tokenizer,
    device: str,
    prompts: List[str],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> List[str]:
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    enc = {k: v.to(device) for k, v in enc.items()}
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else 1.0,
        top_p=top_p if do_sample else 1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    # Strip the prompt prefix from each row.
    prompt_len = enc["input_ids"].shape[1]
    gen_ids = out[:, prompt_len:]
    return tokenizer.batch_decode(gen_ids, skip_special_tokens=True)


def _normalize(s: str) -> str:
    return " ".join(s.lower().split())


def is_correct(generation: str, gold_answer: str) -> bool:
    """Substring match after whitespace/case normalization."""
    return _normalize(gold_answer) in _normalize(generation)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", required=True,
                   help="Path to checkpoint dir (or HF hub id).")
    p.add_argument("--tokenizer_name_or_path", default=None,
                   help="Defaults to model_name_or_path.")
    p.add_argument("--test_file", required=True,
                   help="JSON file: list of {question, answer, steps}.")
    p.add_argument("--question_column", default="question")
    p.add_argument("--answer_column", default="answer")
    p.add_argument("--question_answer_sep", default="##",
                   help="Matches pretrain.py's default '##'.")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_samples", type=int, default=0,
                   help="If >0, only evaluate the first N examples.")
    p.add_argument("--do_sample", action="store_true")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no_bf16", dest="bf16", action="store_false")
    p.add_argument("--output_file", default=None,
                   help="Path to write per-example predictions (JSONL). "
                        "Defaults to <model_name_or_path>/evals/<test_file_stem>.jsonl.")
    p.add_argument("--print_every", type=int, default=50)
    args = p.parse_args()

    tokenizer_path = args.tokenizer_name_or_path or args.model_name_or_path

    if args.output_file is None and os.path.isdir(args.model_name_or_path):
        test_stem = os.path.splitext(os.path.basename(args.test_file))[0]
        args.output_file = os.path.join(args.model_name_or_path, "evals", f"{test_stem}.jsonl")

    with open(args.test_file) as f:
        examples = json.load(f)
    if args.max_samples and args.max_samples > 0:
        examples = examples[: args.max_samples]
    logger.info("Loaded %d test examples from %s", len(examples), args.test_file)

    model, tokenizer, device = load_model_and_tokenizer(
        args.model_name_or_path, tokenizer_path, args.bf16
    )

    prompts = [f"{ex[args.question_column]}{args.question_answer_sep}" for ex in examples]
    golds = [ex[args.answer_column] for ex in examples]

    n = len(prompts)
    n_correct = 0
    results = []
    t0 = time.time()

    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        batch_prompts = prompts[start:end]
        batch_golds = golds[start:end]

        gens = generate_batch(
            model, tokenizer, device,
            batch_prompts,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
        )

        for i, (gen, gold) in enumerate(zip(gens, batch_golds)):
            ok = is_correct(gen, gold)
            # breakpoint()
            n_correct += int(ok)
            results.append({
                "index": start + i,
                "question": examples[start + i][args.question_column],
                "gold_answer": gold,
                "generation": gen,
                "correct": ok,
            })

        done = end
        if done % args.print_every == 0 or done == n:
            elapsed = time.time() - t0
            logger.info(
                "%d/%d  acc=%.4f  (%.1fs, %.1f ex/s)",
                done, n, n_correct / done, elapsed, done / max(elapsed, 1e-9),
            )

    acc = n_correct / n if n else 0.0
    print(f"\nAccuracy: {n_correct}/{n} = {acc:.4f}")

    if args.output_file:
        os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
        with open(args.output_file, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
            f.write(json.dumps({"summary": {"n": n, "correct": n_correct, "accuracy": acc}}) + "\n")
        logger.info("Wrote per-example predictions to %s", args.output_file)


if __name__ == "__main__":
    main()
