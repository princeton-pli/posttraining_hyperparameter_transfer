"""
Finetuning evaluation utilities: answer extraction and a generation-based
exact-match eval callback.

Consolidates the GSM-8K ('####'/'###' numerical markers) and MATH/NuminaMath
('\\boxed{...}') answer-extraction styles used by finetune.py. The extraction
style is selected per dataset (see ``select_extractor``) so the same finetuning
script can train and evaluate on GSM-8K or NuminaMath-style data.

Task-specific prompt building and scoring beyond math (e.g. WikiSQL
text-to-SQL) live in components/tasks; both the training-time
``GenerationEvalCallback`` and the standalone ``evaluate_task`` engine are
task-driven, so any registered task evaluates through the same code path.

Prompt formatting (``format_prompt_text`` / ``encode_prompt``) is shared between
training tokenization and generation eval so the prompt prefix seen at train
time matches the one used at generation time.
"""

import re
import logging
from typing import Optional

import numpy as np
import torch
from transformers import TrainerCallback

logger = logging.getLogger(__name__)

_SPECIAL_TOKENS = ["<|eot_id|>", "<|endoftext|>", "<|end|>"]


def _clean_special_tokens(text: str) -> str:
    """Strip common special-token artifacts from decoded text."""
    for tok in _SPECIAL_TOKENS:
        if tok in text:
            text = text.split(tok)[0]
    return text.strip()


# =============================================================================
# Prompt formatting (shared by training tokenization and generation eval)
# =============================================================================

def format_prompt_text(question: str) -> str:
    """Plain-text prompt prefix. The answer is appended right after this."""
    return f"Question: {question}\nAnswer:"


def encode_prompt(tokenizer, question: str, use_chat_template: bool,
                  render_fn=None) -> list:
    """Encode a single question into prompt token ids for generation.

    Mirrors the prefix used during training tokenization (see
    ``finetune._format_example``) so the model sees a consistent prompt.
    ``render_fn`` maps the prompt content to the plain-text prefix; it defaults
    to ``format_prompt_text`` (tasks pass their own, e.g. WikiSQL's `SQL:`
    marker).
    """
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": question}]
        return tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
        )
    render_fn = render_fn or format_prompt_text
    return tokenizer.encode(render_fn(question), add_special_tokens=False)


# =============================================================================
# Answer extraction
# =============================================================================

def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract the final numerical answer from a GSM-8K-style response.

    Tries '####' then '###' markers, falling back to the last non-empty line.
    """
    for marker in ("####", "###"):
        if marker in text:
            candidate = _clean_special_tokens(text.rsplit(marker, 1)[-1])
            if candidate:
                return candidate.replace(",", "")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        candidate = _clean_special_tokens(lines[-1])
        if candidate:
            return candidate.replace(",", "")
    return None


def normalize_number(s: Optional[str]) -> Optional[str]:
    """Normalize a number string for comparison (e.g. '42' == '42.0')."""
    if s is None:
        return None
    try:
        return str(float(s))
    except (ValueError, TypeError):
        return s


def _extract_boxed(text: str) -> Optional[str]:
    r"""Return the content of the last \boxed{...}, handling nested braces."""
    matches = list(re.finditer(r"\\boxed\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth, pos = 1, start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def extract_math_answer(text: str) -> Optional[str]:
    r"""Extract a MATH/NuminaMath answer: last \boxed{...}, then '####', then last line."""
    text = _clean_special_tokens(text)
    boxed = _extract_boxed(text)
    if boxed is not None:
        return boxed

    hash_matches = list(re.finditer(r"#{2,}[ \t]*([^\n]+)", text))
    if hash_matches:
        return hash_matches[-1].group(1).strip()

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else None


def normalize_math_answer(s: Optional[str]) -> Optional[str]:
    """Light normalization for MATH answers: strip $, collapse whitespace."""
    if s is None:
        return None
    s = re.sub(r"^\$+|\$+$", "", s.strip()).strip()
    return re.sub(r"\s+", " ", s)


def select_extractor(style: str, dataset_name: Optional[str]):
    """Return (extract_fn, normalize_fn, resolved_style) for an eval style.

    style='auto' picks from dataset_name (case-insensitive): names containing
    'numina' or 'math' use \\boxed{} extraction; everything else uses GSM-8K
    '####'/'###' extraction. 'gsm8k' / 'boxed' force a specific style.
    """
    style = (style or "auto").lower()
    if style == "auto":
        ds_lower = (dataset_name or "").lower()
        style = "boxed" if ("numina" in ds_lower or "math" in ds_lower) else "gsm8k"
    if style == "boxed":
        return extract_math_answer, normalize_math_answer, style
    return extract_gsm8k_answer, normalize_number, style


# =============================================================================
# Generation-based evaluation callback
# =============================================================================

class GenerationEvalCallback(TrainerCallback):
    """Run greedy generation-based exact-match eval at each eval step.

    Encodes each example with the task's prompt (same prefix used at training
    time), generates a completion, extracts the predicted answer via the task,
    and compares it to the task's gold answer.
    """

    def __init__(self, trainer, tokenizer, eval_dataset, *, task,
                 use_chat_template, max_new_tokens=256, gen_batch_size=8,
                 max_eval_samples=-1):
        self.trainer = trainer
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.task = task
        self.use_chat_template = use_chat_template
        self.max_new_tokens = max_new_tokens
        self.gen_batch_size = gen_batch_size
        self.max_eval_samples = max_eval_samples

    def _left_pad_batch(self, prompt_ids_list, pad_id, device):
        max_len = max(len(ids) for ids in prompt_ids_list)
        padded_input_ids, attention_masks = [], []
        for ids in prompt_ids_list:
            pad_len = max_len - len(ids)
            padded_input_ids.append([pad_id] * pad_len + ids)
            attention_masks.append([0] * pad_len + [1] * len(ids))
        return (
            torch.tensor(padded_input_ids, dtype=torch.long, device=device),
            torch.tensor(attention_masks, dtype=torch.long, device=device),
        )

    def on_evaluate(self, args, state, control, **kwargs):
        if self.eval_dataset is None:
            return

        model = self.trainer.model
        model.eval()
        device = next(model.parameters()).device

        dataset = self.eval_dataset
        if 0 < self.max_eval_samples < len(dataset):
            dataset = dataset.select(range(self.max_eval_samples))

        # Use a safe pad token id: if pad == eos (common in LLaMA-family),
        # generation can terminate prematurely or produce warnings.
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None or pad_id == self.tokenizer.eos_token_id:
            pad_id = self.tokenizer.unk_token_id if self.tokenizer.unk_token_id is not None else 0
        eos_id = self.tokenizer.eos_token_id

        all_prompt_ids, all_gold = [], []
        for ex in dataset:
            all_gold.append(self.task.gold_answer(ex))
            all_prompt_ids.append(encode_prompt(
                self.tokenizer, self.task.build_prompt(ex),
                self.use_chat_template, self.task.render_prompt))

        all_pred = []
        for start in range(0, len(all_prompt_ids), self.gen_batch_size):
            batch_ids = all_prompt_ids[start : start + self.gen_batch_size]
            input_ids, attention_mask = self._left_pad_batch(batch_ids, pad_id, device)
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            prompt_len = input_ids.shape[1]
            for i in range(len(batch_ids)):
                gen_tokens = output_ids[i][prompt_len:].tolist()
                if eos_id is not None and eos_id in gen_tokens:
                    gen_tokens = gen_tokens[: gen_tokens.index(eos_id)]
                gen_tokens = [t for t in gen_tokens if t != pad_id and t != 0]
                generated = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
                all_pred.append(self.task.extract_answer(generated))

        correct, total, examples = 0, 0, []
        for i in range(len(all_gold)):
            gold, pred = all_gold[i], all_pred[i]
            is_correct = self.task.is_correct(pred, gold)
            correct += int(is_correct)
            total += 1
            if len(examples) < 3:
                examples.append({"gold": gold, "pred": pred, "correct": is_correct})

        accuracy = correct / total if total > 0 else 0.0
        logger.info(
            "[Generation Eval] Step %s: accuracy=%.4f (%d/%d)",
            state.global_step, accuracy, correct, total,
        )
        for i, ex in enumerate(examples):
            logger.info("  Example %d: gold=%s pred=%s correct=%s",
                        i, ex["gold"], ex["pred"], ex["correct"])

        if hasattr(self.trainer, "log"):
            self.trainer.log({
                "eval/generation_accuracy": accuracy,
                "eval/generation_correct": correct,
                "eval/generation_total": total,
            })


# =============================================================================
# Standalone checkpoint evaluation (greedy accuracy + pass@k)
# =============================================================================

def load_checkpoint(checkpoint_path, device="cuda", dtype=None,
                    attn_implementation="flash_attention_2"):
    """Load (model, tokenizer) from a checkpoint dir for generation.

    Handles properly-scaled checkpoints (ScaledLlamaForCausalLM, detected via
    config.architectures / config.proper_scaling) as well as vanilla HF models.
    Heavy imports are local so the extraction helpers in this module stay
    importable without torch/modeling deps.
    """
    import torch as _torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if dtype is None:
        dtype = _torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(checkpoint_path)
    config._attn_implementation = attn_implementation

    archs = getattr(config, "architectures", None) or []
    is_scaled = any("ScaledLlamaForCausalLM" in a for a in archs) or bool(
        getattr(config, "proper_scaling", False))

    if is_scaled:
        logger.info("Detected ScaledLlamaForCausalLM checkpoint — loading with custom class.")
        from modeling_llama_nov20 import ScaledLlamaForCausalLM
        model = ScaledLlamaForCausalLM.from_pretrained(
            checkpoint_path, config=config, torch_dtype=dtype,
            attn_implementation=attn_implementation)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path, torch_dtype=dtype, attn_implementation=attn_implementation)

    model.config._attn_implementation = attn_implementation
    model.to(device)
    model.eval()
    return model, tokenizer


def _estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021): 1 - C(n-c,k)/C(n,k)."""
    import math
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def _left_pad_ids(token_ids_list, pad_id, device):
    """Left-pad a list of token-id lists into (input_ids, attention_mask) tensors."""
    import torch as _torch
    max_len = max(len(ids) for ids in token_ids_list)
    padded, masks = [], []
    for ids in token_ids_list:
        pad_len = max_len - len(ids)
        padded.append([pad_id] * pad_len + ids)
        masks.append([0] * pad_len + [1] * len(ids))
    return (
        _torch.tensor(padded, dtype=_torch.long, device=device),
        _torch.tensor(masks, dtype=_torch.long, device=device),
    )


def _decode_generated(output_ids, prompt_len, eos_id, pad_id):
    """Slice the generated tail of one sequence, truncating at the first EOS."""
    tokens = output_ids[prompt_len:].tolist()
    if eos_id is not None and eos_id in tokens:
        tokens = tokens[: tokens.index(eos_id)]
    return [t for t in tokens if t != pad_id and t != 0]


def evaluate_task(
    checkpoint_path: str,
    *,
    task: str = "auto",
    dataset_name: str = "openai/gsm8k",
    dataset_config: Optional[str] = "main",
    dataset_path: Optional[str] = None,
    eval_split: str = "test",
    prompt_column: str = "question",
    answer_column: str = "answer",
    eval_answer_style: str = "auto",
    use_chat_template: bool = False,
    greedy: bool = True,
    k_values=(1,),
    n_samples: int = 1,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_new_tokens: int = 512,
    batch_size: int = 8,
    max_eval_samples: int = -1,
    eval_holdout_size: int = 0,
    split_seed: int = 42,
    eval_seed: Optional[int] = None,
    device: str = "cuda",
    attn_implementation: str = "flash_attention_2",
):
    """Evaluate a checkpoint on a registered SFT task (math or WikiSQL data).

    Two modes:
      - greedy=True (default): single greedy completion per problem, reports
        exact-match accuracy (== pass@1 greedy).
      - greedy=False: sample ``n_samples`` completions at ``temperature`` and
        report pass@k for each k in ``k_values``.

    ``task`` selects prompt building and answer scoring (see components/tasks);
    'auto' derives it from ``dataset_name`` (wikisql vs. math). For math tasks,
    answer extraction is further chosen by ``eval_answer_style`` (auto picks
    '\\boxed{}' for NuminaMath/MATH, '####' otherwise). The prompt prefix
    matches the SFT / training format. ``dataset_path`` (a save_to_disk dir or
    a JSONL file, e.g. data/wikisql/test) takes precedence over
    ``dataset_name`` — required for WikiSQL, whose hub repo is script-based
    (see scripts/prepare_wikisql.py).
    """
    import os as _os

    import torch as _torch
    from datasets import load_dataset, load_from_disk
    from transformers import set_seed

    from components.tasks import get_task

    task_obj = get_task(
        task, dataset_name=dataset_name, question_column=prompt_column,
        answer_column=answer_column, eval_answer_style=eval_answer_style)
    style = getattr(task_obj, "answer_style", task_obj.name)
    logger.info("[eval] task=%s dataset=%s style=%s greedy=%s",
                task_obj.name, dataset_path or dataset_name, style, greedy)

    model, tokenizer = load_checkpoint(
        checkpoint_path, device=device, attn_implementation=attn_implementation)

    if eval_seed is not None:
        set_seed(eval_seed)
        logger.info("[eval] Seeded generation RNG with eval_seed=%d", eval_seed)

    if dataset_path:
        dataset = load_from_disk(dataset_path) if _os.path.isdir(
            dataset_path) else load_dataset("json", data_files=dataset_path, split="train")
    else:
        load_kwargs = {}
        if dataset_config:
            load_kwargs["name"] = dataset_config
        dataset = load_dataset(dataset_name, split=eval_split, **load_kwargs)
    # Same row filter (e.g. KodCode easy-only) and ordering as finetune.py,
    # applied BEFORE the holdout split so both carve out identical rows.
    if getattr(task_obj, "filter_fn", None) is not None:
        before = len(dataset)
        dataset = dataset.filter(task_obj.filter_fn)
        logger.info("[eval] Task filter (%s) kept %d/%d examples",
                    task_obj.name, len(dataset), before)
    if eval_holdout_size and eval_holdout_size > 0:
        dataset = dataset.train_test_split(test_size=eval_holdout_size, seed=split_seed)["test"]
        logger.info("[eval] Held out %d examples (seed=%d) from %s",
                    eval_holdout_size, split_seed, eval_split)
    if max_eval_samples > 0 and len(dataset) > max_eval_samples:
        dataset = dataset.select(range(max_eval_samples))

    pad_id = tokenizer.pad_token_id
    if pad_id is None or pad_id == tokenizer.eos_token_id:
        pad_id = tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0
    eos_id = tokenizer.eos_token_id

    all_prompt_ids, all_gold = [], []
    for ex in dataset:
        all_gold.append(task_obj.gold_answer(ex))
        all_prompt_ids.append(encode_prompt(
            tokenizer, task_obj.build_prompt(ex), use_chat_template,
            task_obj.render_prompt))

    # ---- Greedy single-shot accuracy ----
    if greedy:
        correct, total, examples = 0, 0, []
        for start in range(0, len(all_prompt_ids), batch_size):
            batch_ids = all_prompt_ids[start : start + batch_size]
            input_ids, attention_mask = _left_pad_ids(batch_ids, pad_id, device)
            with _torch.no_grad():
                output_ids = model.generate(
                    input_ids, attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id)
            prompt_len = input_ids.shape[1]
            for i in range(len(batch_ids)):
                gen = _decode_generated(output_ids[i], prompt_len, eos_id, pad_id)
                pred = task_obj.extract_answer(tokenizer.decode(gen, skip_special_tokens=True))
                gold = all_gold[start + i]
                ok = task_obj.is_correct(pred, gold)
                correct += int(ok)
                total += 1
                if len(examples) < 5:
                    examples.append({"gold": gold, "pred": pred, "correct": ok})
        accuracy = correct / total if total else 0.0
        logger.info("[eval] accuracy=%.4f (%d/%d)", accuracy, correct, total)
        for i, ex in enumerate(examples):
            logger.info("  ex %d: gold=%s pred=%s correct=%s", i, ex["gold"], ex["pred"], ex["correct"])
        return {
            "accuracy": accuracy, "correct": correct, "num_problems": total,
            "task": task_obj.name, "dataset_name": dataset_path or dataset_name,
            "eval_split": eval_split, "answer_style": style, "greedy": True,
        }

    # ---- Sampled pass@k ----
    per_problem_correct = []
    for prob_idx, prompt_ids in enumerate(all_prompt_ids):
        gold = all_gold[prob_idx]
        n_correct, remaining = 0, n_samples
        while remaining > 0:
            cur = min(batch_size, remaining)
            input_ids, attention_mask = _left_pad_ids([prompt_ids] * cur, pad_id, device)
            with _torch.no_grad():
                output_ids = model.generate(
                    input_ids, attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens, do_sample=True,
                    temperature=temperature, top_p=top_p, pad_token_id=pad_id)
            prompt_len = input_ids.shape[1]
            for i in range(cur):
                gen = _decode_generated(output_ids[i], prompt_len, eos_id, pad_id)
                pred = task_obj.extract_answer(tokenizer.decode(gen, skip_special_tokens=True))
                if task_obj.is_correct(pred, gold):
                    n_correct += 1
            remaining -= cur
        per_problem_correct.append(n_correct)
        if prob_idx < 3 or (prob_idx + 1) % 100 == 0:
            logger.info("  problem %d/%d: %d/%d correct",
                        prob_idx + 1, len(all_prompt_ids), n_correct, n_samples)

    results = {"n_samples": n_samples, "temperature": temperature, "eval_seed": eval_seed,
               "num_problems": len(per_problem_correct), "task": task_obj.name,
               "dataset_name": dataset_path or dataset_name,
               "eval_split": eval_split, "answer_style": style, "greedy": False}
    import numpy as _np
    for k in k_values:
        if k > n_samples:
            logger.warning("k=%d > n_samples=%d, skipping", k, n_samples)
            continue
        results[f"pass@{k}"] = float(_np.mean(
            [_estimate_pass_at_k(n_samples, c, k) for c in per_problem_correct]))
        logger.info("  pass@%d = %.4f", k, results[f"pass@{k}"])
    return results


def main():
    import argparse
    import json
    import os

    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(
        description="Checkpoint evaluation (math: GSM-8K / NuminaMath; text-to-SQL: WikiSQL)")
    p.add_argument("--checkpoint_path", required=True)
    p.add_argument("--task", default="auto",
                   help="Task name: 'auto' (derive from dataset_name), "
                        "'gsm8k'/'math'/'numina', or 'wikisql'.")
    p.add_argument("--dataset_name", default="openai/gsm8k")
    p.add_argument("--dataset_config", default="main",
                   help="Use 'default' for NuminaMath; 'main' for openai/gsm8k.")
    p.add_argument("--dataset_path", default=None,
                   help="Local save_to_disk dir or JSONL file; overrides dataset_name "
                        "(e.g. data/wikisql/test from scripts/prepare_wikisql.py).")
    p.add_argument("--eval_split", default="test")
    p.add_argument("--prompt_column", default="question")
    p.add_argument("--answer_column", default="answer")
    p.add_argument("--eval_answer_style", default="auto", choices=["auto", "gsm8k", "boxed"])
    p.add_argument("--use_chat_template", action="store_true")
    p.add_argument("--greedy", action="store_true",
                   help="Greedy single-shot exact-match accuracy (default if --n_samples<=1).")
    p.add_argument("--k", type=int, nargs="+", default=[1])
    p.add_argument("--n_samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_eval_samples", type=int, default=-1)
    p.add_argument("--eval_holdout_size", type=int, default=0)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--eval_seed", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--attn_implementation", default="flash_attention_2")
    args = p.parse_args()

    # Greedy when explicitly requested or when only a single sample is asked for.
    greedy = args.greedy or args.n_samples <= 1

    results = evaluate_task(
        checkpoint_path=args.checkpoint_path,
        task=args.task,
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config or None,
        dataset_path=args.dataset_path,
        eval_split=args.eval_split,
        prompt_column=args.prompt_column,
        answer_column=args.answer_column,
        eval_answer_style=args.eval_answer_style,
        use_chat_template=args.use_chat_template,
        greedy=greedy,
        k_values=tuple(args.k),
        n_samples=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        max_eval_samples=args.max_eval_samples,
        eval_holdout_size=args.eval_holdout_size,
        split_seed=args.split_seed,
        eval_seed=args.eval_seed,
        device=args.device,
        attn_implementation=args.attn_implementation,
    )

    results["checkpoint_path"] = args.checkpoint_path
    print(json.dumps(results, indent=2))
    if os.path.isdir(args.checkpoint_path):
        ds_ref = args.dataset_path or args.dataset_name
        ds_slug = ds_ref.rstrip("/").replace("/", "_")
        tag = "greedy" if greedy else f"n{args.n_samples}_t{args.temperature}"
        out_file = os.path.join(args.checkpoint_path, f"eval_{results['task']}_{ds_slug}_{tag}.json")
        try:
            with open(out_file, "w") as f:
                json.dump(results, f, indent=2)
            logger.info("[eval] Wrote summary to %s", out_file)
        except OSError as e:
            logger.warning("[eval] Could not write summary file: %s", e)


if __name__ == "__main__":
    main()
