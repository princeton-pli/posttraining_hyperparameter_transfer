"""
Math finetuning evaluation utilities: answer extraction and a generation-based
exact-match eval callback.

Consolidates the GSM-8K ('####'/'###' numerical markers) and MATH/NuminaMath
('\\boxed{...}') answer-extraction styles used by finetune.py. The extraction
style is selected per dataset (see ``select_extractor``) so the same finetuning
script can train and evaluate on GSM-8K or NuminaMath-style data.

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


def encode_prompt(tokenizer, question: str, use_chat_template: bool) -> list:
    """Encode a single question into prompt token ids for generation.

    Mirrors the prefix used during training tokenization (see
    ``finetune.format_example``) so the model sees a consistent prompt.
    """
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": question}]
        return tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
        )
    return tokenizer.encode(format_prompt_text(question), add_special_tokens=False)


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

    Encodes each question with the same prompt prefix used at training time,
    generates a completion, extracts the predicted answer, and compares it to
    the gold answer extracted from ``answer_column``.
    """

    def __init__(self, trainer, tokenizer, eval_dataset, *, question_column,
                 answer_column, use_chat_template, extract_fn, normalize_fn,
                 max_new_tokens=256, gen_batch_size=8, max_eval_samples=-1):
        self.trainer = trainer
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.question_column = question_column
        self.answer_column = answer_column
        self.use_chat_template = use_chat_template
        self.extract_fn = extract_fn
        self.normalize_fn = normalize_fn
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

        all_prompt_ids, all_gold, all_questions = [], [], []
        for ex in dataset:
            question = ex[self.question_column]
            all_questions.append(question)
            all_gold.append(self.extract_fn(ex[self.answer_column]))
            all_prompt_ids.append(encode_prompt(self.tokenizer, question, self.use_chat_template))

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
                all_pred.append(self.extract_fn(generated))

        correct, total, examples = 0, 0, []
        for i in range(len(all_gold)):
            gold, pred = all_gold[i], all_pred[i]
            is_correct = (
                gold is not None and pred is not None
                and self.normalize_fn(pred) == self.normalize_fn(gold)
            )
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
