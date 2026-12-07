import json
import logging
import os
import re
import shutil
import torch
from datasets import load_dataset, load_from_disk
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    set_seed,
)
from trl import GRPOTrainer, GRPOConfig

# from modeling_llama import ScaledLlamaForCausalLM
from modeling_llama_nov20 import ScaledLlamaForCausalLM
from components.arguments import TrainingArguments, GRPOArguments
from components.graph_reward import make_graph_path_reward
from components.if_reward import make_if_reward
from components.tasks import get_task, resolve_task_name
from components.tasks.kodcode_task import make_kodcode_reward
from pretrain import build_completep_adamw_param_groups

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Optional robust math equivalence (handles 1/2==0.5, 1,000==1000, $5==5,
# LaTeX forms, etc.). Falls back to normalized string comparison when absent.
try:
    from math_verify import parse as _mv_parse, verify as _mv_verify
except Exception as _mv_exc:  # pragma: no cover - import-time best effort
    _mv_parse = _mv_verify = None
    logger.info("math_verify unavailable (%s); using string-equality reward matching.", _mv_exc)

# Default prompt template: matches the qwen_math_prompt used in SFT preprocessing.
# QWEN_MATH_PROMPT = "{problem}\nPlease reason step by step, and put your final answer within \\boxed{}."
DEFAULT_PROMPT = ""

# Fixed seed for the eval-holdout train_test_split, matching finetune.py's
# _SPLIT_SEED. Decoupled from the training seed so the SFT and GRPO stages
# hold out the SAME rows (no train/eval cross-contamination between stages)
# even when the training seed is swept. Identical splits additionally require
# the split input to have identical rows/order in both stages — for kodcode
# that means filter_prompt_length=False, since finetune.py applies no
# prompt-length filter before its split.
_SPLIT_SEED = 42


def _is_scaled_llama_checkpoint(config) -> bool:
    """Return True if `config` describes a checkpoint saved by ScaledLlamaForCausalLM.

    Detection is based on either of two signals written by our custom model at
    save time:
      1. `config.architectures` contains "ScaledLlamaForCausalLM".
      2. `config.proper_scaling` is truthy (only set by configure_custom_llama_config).
    """
    archs = getattr(config, "architectures", None) or []
    if any("ScaledLlamaForCausalLM" in a for a in archs):
        return True
    return bool(getattr(config, "proper_scaling", False))


def _maybe_register_scaled_llama_for_vllm(model_config, use_vllm: bool) -> None:
    """Register the vLLM-compatible ScaledLlamaForCausalLM with vLLM's ModelRegistry.

    Only fires when (a) GRPO is configured to use vLLM for rollouts and (b) the
    checkpoint advertises the ScaledLlamaForCausalLM architecture. The HF model
    in `modeling_llama_nov20.ScaledLlamaForCausalLM` continues to power the
    trainable policy; vLLM only sees the inference-only mirror declared in
    `modeling_llama_nov20_vllm`.
    """
    if not use_vllm:
        return
    if not _is_scaled_llama_checkpoint(model_config):
        return
    try:
        from modeling_llama_nov20_vllm import register as _register_vllm_scaled_llama
    except ImportError as exc:
        logger.warning(
            "use_vllm=True with a ScaledLlamaForCausalLM checkpoint, but the "
            "vLLM-compatible mirror (modeling_llama_nov20_vllm) is unavailable: "
            "%s. vLLM rollouts will fail to resolve the architecture.",
            exc,
        )
        return
    try:
        _register_vllm_scaled_llama()
    except Exception as exc:
        logger.warning("Failed to register ScaledLlamaForCausalLM with vLLM: %s", exc)
        return
    logger.info(
        "Registered modeling_llama_nov20_vllm.ScaledLlamaForCausalLM with "
        "vLLM's ModelRegistry for inference rollouts."
    )


class _SampleLogger:
    """Wraps a reward function and periodically logs (solution, completion, reward) to stdout."""

    def __init__(self, reward_fn, log_every: int, num_samples: int):
        self.reward_fn = reward_fn
        self.log_every = log_every
        self.num_samples = num_samples
        self._call_count = 0
        self.__name__ = getattr(reward_fn, "__name__", type(reward_fn).__name__)

    def __call__(self, completions, solution, **kwargs):
        rewards = self.reward_fn(completions=completions, solution=solution, **kwargs)
        self._call_count += 1

        if self.log_every > 0 and self._call_count % self.log_every == 0:
            if int(os.environ.get("RANK", 0)) == 0:
                n = min(self.num_samples, len(completions))
                logger.info("=" * 70)
                logger.info("Sample completions — reward-fn call %d", self._call_count)
                for i in range(n):
                    comp = completions[i]
                    if isinstance(comp, list):
                        text = comp[-1].get("content", "") if comp else ""
                    else:
                        text = str(comp)
                    sol = solution[i] if i < len(solution) else ""
                    r = rewards[i] if rewards and i < len(rewards) else None
                    logger.info(
                        "[%d/%d] reward=%s\n--- solution ---\n%s\n--- completion ---\n%s",
                        i + 1, n, r,
                        sol[:400],
                        text[:1000],
                    )
                logger.info("=" * 70)

        return rewards


class CompletePGRPOTrainer(GRPOTrainer):
    """GRPOTrainer that keeps the CompleteP optimizer parameterization.

    Pretraining uses width/depth-aware AdamW groups for scaled Llama checkpoints.
    RL fine-tuning should preserve that optimizer geometry instead of falling
    back to a single global learning rate for every parameter.
    """

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        if not bool(getattr(self.model.config, "proper_scaling", False)):
            return super().create_optimizer()

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)

        lr_base = float(self.args.learning_rate)
        wd_base = float(self.args.weight_decay)
        eps_base = float(getattr(self.args, "adam_epsilon", 1e-8))

        param_groups = build_completep_adamw_param_groups(
            self.model,
            lr_base=lr_base,
            wd_base=wd_base,
            eps_base=eps_base,
        )

        # Optional: alignment-exponent learning rates (src/practical/alignment_lr.py). Set by main() from
        # --alignment_spec; without it the groups are plain CompleteP.
        alignment_spec = getattr(self, "alignment_spec", None)
        if alignment_spec is not None:
            from practical.alignment_lr import apply_alignment_rule, log_param_groups

            apply_alignment_rule(param_groups, alignment_spec, max_steps=int(self.args.max_steps))
            if self.is_world_process_zero():
                log_param_groups(param_groups, alignment_spec,
                                 out_path=os.path.join(self.args.output_dir, "alignment_lr_groups.json"))

        optimizer_kwargs.pop("lr", None)
        optimizer_kwargs.pop("weight_decay", None)
        self.optimizer = optimizer_cls(param_groups, **optimizer_kwargs)
        return self.optimizer


def _extract_after_marker(text: str, marker: str) -> str:
    """Return text after the last occurrence of `marker`, trimmed.

    If `marker` is absent, returns the trimmed input unchanged so that
    solutions/completions without the marker still compare against the
    full string.
    """
    if not isinstance(text, str):
        return ""
    if marker not in text:
        return text.strip()
    return text.rsplit(marker, 1)[1].strip()


def _split_marker_parts(text: str, marker: str) -> list[str]:
    if not isinstance(text, str):
        return []
    if marker not in text:
        stripped = text.strip()
        return [stripped] if stripped else []
    return [part.strip() for part in text.split(marker) if part.strip()]


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def _make_accuracy_reward_after_marker(marker: str, step_reward_weight: float = 0.0):
    step_reward_weight = max(0.0, min(float(step_reward_weight), 1.0))

    def _accuracy_reward_after_marker(completions, solution, **kwargs):
        if not completions:
            return []

        first = completions[0]
        if isinstance(first, str):
            texts = [c if isinstance(c, str) else "" for c in completions]
        else:
            # chat format: list[list[dict]] — take the last assistant message
            texts = []
            for c in completions:
                if isinstance(c, list) and c:
                    last = c[-1]
                    texts.append(last.get("content", "") if isinstance(last, dict) else "")
                else:
                    texts.append("")

        rewards = []
        for gold, pred in zip(solution, texts):
            gold_parts = _split_marker_parts(gold, marker)
            gold_ans = gold_parts[-1] if gold_parts else ""
            pred_ans = _extract_after_marker(pred, marker)
            if not gold_ans or not pred_ans:
                rewards.append(0.0)
                continue
            gold_norm = _normalize_text(gold_ans)
            pred_ans_norm = _normalize_text(pred_ans)
            final_reward = 1.0 if gold_norm in pred_ans_norm else 0.0

            step_reward = 0.0
            gold_steps = gold_parts[:-1]
            if step_reward_weight > 0.0 and gold_steps:
                pred_norm = _normalize_text(pred)
                step_hits = [
                    1.0
                    for step in gold_steps
                    if _normalize_text(step) and _normalize_text(step) in pred_norm
                ]
                step_reward = sum(step_hits) / len(gold_steps)

            rewards.append((1.0 - step_reward_weight) * final_reward + step_reward_weight * step_reward)
        return rewards

    _accuracy_reward_after_marker.__name__ = "accuracy_reward_after_marker"
    return _accuracy_reward_after_marker


# ---------------------------------------------------------------------------
# Dataset-specific answer extractors
# ---------------------------------------------------------------------------
# `boxed` mode: extract the content of the last \boxed{...} in the text,
# handling nested braces. Used for NuminaMath-CoT and MATH-style datasets
# whose gold solutions end with \boxed{answer}.
#
# `gsm8k` mode: extract the predicted answer as the text after the last
# `####` (or `###`) marker and compare numerically. The gold answer is taken
# after the marker when present (openai/gsm8k, whose answers end with
# `#### <number>`) or, when no marker is present, from the bare answer string
# (zen-E/GSM8k-Aug, whose answer column holds just the final number).

_BOXED_OPEN = re.compile(r"\\boxed\{")


def _completion_to_text(c) -> str:
    """Coerce a GRPO completion (str or chat list) to plain text."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c:
        last = c[-1]
        if isinstance(last, dict):
            return last.get("content", "") or ""
    return ""


def _extract_boxed(text: str) -> str | None:
    """Return the content of the last `\\boxed{...}` in `text` (nested-brace aware)."""
    if not isinstance(text, str):
        return None
    matches = list(_BOXED_OPEN.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def _normalize_math(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _extract_gsm8k(text: str) -> str | None:
    """Return the text after the last `####`/`###` marker, comma-stripped."""
    if not isinstance(text, str):
        return None
    for marker in ("####", "###"):
        if marker in text:
            candidate = text.rsplit(marker, 1)[-1].strip()
            if candidate:
                return candidate.replace(",", "").rstrip(".")
    return None


def _extract_gsm8k_gold(text: str) -> str | None:
    """Gold answer for GSM8k-style data.

    openai/gsm8k gold solutions end with `#### <number>`, but datasets like
    zen-E/GSM8k-Aug store the bare answer (e.g. "750") in the answer column with
    no marker. Prefer the after-marker value when a marker is present; otherwise
    treat the whole (comma/period-stripped) string as the answer to match.
    """
    if not isinstance(text, str):
        return None
    marked = _extract_gsm8k(text)
    if marked is not None:
        return marked
    candidate = text.strip()
    if not candidate:
        return None
    return candidate.replace(",", "").rstrip(".")


def _normalize_number(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.strip()
    try:
        return str(float(s))
    except (ValueError, TypeError):
        return s


def _math_verify_equal(gold_ans: str, pred_ans: str) -> bool:
    """Robust math equivalence via math_verify (e.g. 1/2==0.5, $5==5, LaTeX).

    Returns False (never raises) when math_verify is unavailable, can't parse a
    side, or times out — callers gate this behind a normalized string-equality
    fast path so a False here only means "no extra math match", not a regression.
    """
    if _mv_parse is None or _mv_verify is None:
        return False
    try:
        gold_parsed = _mv_parse(gold_ans)
        pred_parsed = _mv_parse(pred_ans)
        if not gold_parsed or not pred_parsed:
            return False
        return bool(_mv_verify(gold_parsed, pred_parsed))
    except Exception:
        return False


def _answers_match(gold_ans: str | None, pred_ans: str | None, normalize) -> bool:
    """True iff the extracted gold/pred answers match.

    Fast path: normalized string equality (the legacy behavior — no regression).
    Slow path: math_verify equivalence for forms strings miss (fractions vs
    decimals, comma grouping, units, LaTeX). `normalize` is the per-mode
    normalizer (`_normalize_number` for gsm8k, `_normalize_math` for boxed).
    """
    if not gold_ans or not pred_ans:
        return False
    if normalize(gold_ans) == normalize(pred_ans):
        return True
    return _math_verify_equal(gold_ans, pred_ans)


def _make_boxed_reward():
    def _boxed_reward(completions, solution, **kwargs):
        rewards = []
        for gold, comp in zip(solution, completions):
            pred_text = _completion_to_text(comp)
            gold_ans = _extract_boxed(gold)
            pred_ans = _extract_boxed(pred_text)
            rewards.append(1.0 if _answers_match(gold_ans, pred_ans, _normalize_math) else 0.0)
        return rewards

    _boxed_reward.__name__ = "boxed_accuracy_reward"
    return _boxed_reward


def _make_gsm8k_reward():
    def _gsm8k_reward(completions, solution, **kwargs):
        rewards = []
        for gold, comp in zip(solution, completions):
            pred_text = _completion_to_text(comp)
            gold_ans = _extract_gsm8k_gold(gold)
            pred_ans = _extract_gsm8k(pred_text)
            rewards.append(1.0 if _answers_match(gold_ans, pred_ans, _normalize_number) else 0.0)
        return rewards

    _gsm8k_reward.__name__ = "gsm8k_accuracy_reward"
    return _gsm8k_reward


def _make_task_reward(task):
    """Reward 1.0 iff the completion's answer matches the gold solution,
    scored by a components.tasks Task (the same extraction/normalization the
    SFT generation eval and eval_math.py use). The gold `solution` column is
    the task's raw target (e.g. WikiSQL's human-readable SQL); the predicted
    answer is extracted from the completion via task.extract_answer.
    """

    def _task_reward(completions, solution, **kwargs):
        rewards = []
        for gold, comp in zip(solution, completions):
            pred = task.extract_answer(_completion_to_text(comp))
            rewards.append(1.0 if task.is_correct(pred, gold) else 0.0)
        return rewards

    _task_reward.__name__ = f"{task.name}_task_reward"
    return _task_reward


# ProsQA-style gold answers look like "Noah is a nofotupus." — subject phrase,
# then "is a" / "is an", then a single made-up word.
_GRAPH_GOLD_RE = re.compile(
    r"^(.+?)\s+is\s+an?\s+([A-Za-z][A-Za-z0-9_-]*)\s*\.?\s*$",
    re.IGNORECASE,
)


def _parse_graph_subject_type(answer: str) -> tuple[str, str] | None:
    """Parse 'Noah is a ho.' → ('Noah', 'ho'); return None on no match."""
    if not isinstance(answer, str):
        return None
    m = _GRAPH_GOLD_RE.match(answer.strip())
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()


def _prompt_to_text(p) -> str:
    """Coerce a GRPO prompt (str or chat list) to plain text — concatenates
    user-message contents for chat prompts so the question is always visible."""
    if isinstance(p, str):
        return p
    if isinstance(p, list):
        parts = []
        for msg in p:
            if isinstance(msg, dict):
                parts.append(msg.get("content", "") or "")
        return "\n".join(parts)
    return ""


def _make_graph_reward(marker: str):
    """Reward 1.0 iff the completion contains '<subject> is a/an <gold_type>'
    AND does NOT contain '<subject> is a/an <wrong_option>', where wrong_option
    is the other choice in the question's 'Is X a A or B' pattern. Falls back
    to just requiring the gold phrase if the question can't be parsed."""

    def _graph_reward(completions, solution, prompts=None, **kwargs):
        rewards = []
        for i, (gold, comp) in enumerate(zip(solution, completions)):
            pred_text = _completion_to_text(comp)
            gold_parts = _split_marker_parts(gold, marker)
            gold_final = gold_parts[-1] if gold_parts else gold
            parsed = _parse_graph_subject_type(gold_final)
            if not parsed:
                rewards.append(0.0)
                continue
            subject, gold_type = parsed

            correct_pat = re.compile(
                rf"\b{re.escape(subject)}\s+is\s+an?\s+{re.escape(gold_type)}\b",
                re.IGNORECASE,
            )
            if not correct_pat.search(pred_text):
                rewards.append(0.0)
                continue

            wrong_type = None
            if prompts is not None and i < len(prompts):
                prompt_text = _prompt_to_text(prompts[i])
                qm = re.search(
                    rf"Is\s+{re.escape(subject)}\s+an?\s+([A-Za-z][A-Za-z0-9_-]*)\s+or\s+(?:an?\s+)?([A-Za-z][A-Za-z0-9_-]*)",
                    prompt_text,
                    re.IGNORECASE,
                )
                if qm:
                    opt1, opt2 = qm.group(1), qm.group(2)
                    if opt1.lower() == gold_type.lower():
                        wrong_type = opt2
                    elif opt2.lower() == gold_type.lower():
                        wrong_type = opt1

            if wrong_type:
                wrong_pat = re.compile(
                    rf"\b{re.escape(subject)}\s+is\s+an?\s+{re.escape(wrong_type)}\b",
                    re.IGNORECASE,
                )
                if wrong_pat.search(pred_text):
                    rewards.append(0.0)
                    continue

            rewards.append(1.0)
        return rewards

    _graph_reward.__name__ = "graph_exclusive_answer_reward"
    return _graph_reward


def _resolve_reward_mode(reward_mode: str, dataset_id: str | None,
                         task_name: str | None = None) -> str:
    """Resolve 'auto' to a concrete reward mode based on the task / dataset."""
    if reward_mode != "auto":
        return reward_mode
    if task_name == "wikisql":
        return "wikisql"
    if task_name == "kodcode":
        return "kodcode"
    name = (dataset_id or "").lower()
    if "if_multi_constraints" in name or "ifeval" in name:
        return "if"
    if "gsm8k" in name:
        return "gsm8k"
    if "numina" in name or "math" in name:
        return "boxed"
    if "graph" in name or "prosqa" in name:
        # Default to the hack-resistant proof-verifying reward. The legacy
        # substring 'graph' reward is still selectable explicitly.
        return "graph_path"
    return "marker"


def _prepare_split(raw, prompt_col, solution_col, steps_col, sep, prompt_template,
                   is_chat, tokenizer, filter_missing, filter_length,
                   max_prompt_length, num_proc, task=None, label="train"):
    """Format and filter one dataset split (train or eval).

    When ``task`` (a components.tasks Task, e.g. WikiSQL or KodCode) is given,
    the prompt and solution come from the task's builders — the rollout prompt
    is the same prefix the task's SFT stage trains on
    (task.render_prompt(build_prompt)), and the solution is whatever the task
    reward scores against (task.grpo_solution: the raw target for WikiSQL, the
    executable test suite for KodCode). The task's row filter (e.g. KodCode
    easy-only) is applied first. The column / sep / template arguments are
    ignored in that mode. Without a task, the legacy math/graph formatting
    below is used unchanged.
    """
    if task is not None and getattr(task, "filter_fn", None) is not None:
        before = len(raw)
        raw = raw.filter(task.filter_fn, num_proc=num_proc)
        logger.info("[%s] Task filter (%s): %d → %d", label, task.name, before, len(raw))

    def _format_for_grpo(example):
        if task is not None:
            content = task.build_prompt(example)
            if is_chat:
                prompt = [{"role": "user", "content": content}]
            else:
                prompt = task.render_prompt(content)
            return {"prompt": prompt, "solution": task.grpo_solution(example)}
        problem = example[prompt_col]
        if isinstance(problem, list):
            # Chat-format prompt column (e.g. IF datasets' `messages`):
            # concatenate the user-message contents into a plain problem text.
            problem = "\n\n".join(
                m.get("content", "") or ""
                for m in problem
                if isinstance(m, dict) and m.get("role", "user") == "user"
            ).strip()
        if prompt_template:
            formatted_prompt = prompt_template.replace("{problem}", problem)
            if is_chat:
                prompt = [{"role": "user", "content": formatted_prompt}]
            else:
                if not formatted_prompt.endswith("\n\n"):
                    formatted_prompt += "\n\n"
                prompt = formatted_prompt
        else:
            # No template → mirror pretrain.py's prefix `f"{question}{sep}"`.
            # Force plain-string mode even if the tokenizer carries a chat
            # template, since the SFT model never saw chat-role tokens.
            prompt = f"{problem}{sep}"

        answer = example[solution_col]
        if steps_col is not None:
            steps = example.get(steps_col) or []
            if isinstance(steps, str):
                # Support both list[str] and a single pre-joined string.
                step_list = [steps.strip()] if steps.strip() else []
            else:
                step_list = [s for s in steps if s]
            if step_list:
                solution = sep.join(step_list + [answer])
            else:
                solution = f"{sep}{answer}"
        else:
            solution = answer
        return {"prompt": prompt, "solution": solution}

    ds = raw.map(_format_for_grpo, remove_columns=raw.column_names, num_proc=num_proc)

    if filter_missing:
        before = len(ds)
        ds = ds.filter(lambda x: bool(x["solution"]), num_proc=num_proc)
        logger.info("[%s] Filtered missing solutions: %d → %d", label, before, len(ds))

    if filter_length:
        before = len(ds)

        def _prompt_within_limit(example):
            prompt = example["prompt"]
            if isinstance(prompt, list):
                text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
            else:
                text = prompt
            return len(tokenizer.encode(text)) <= max_prompt_length

        ds = ds.filter(_prompt_within_limit, num_proc=num_proc)
        logger.info("[%s] Filtered long prompts: %d → %d", label, before, len(ds))

    return ds


def _load_raw_for_grpo(
    path_or_name: str | None,
    *,
    dataset_config: str | None = None,
    dataset_split: str = "train",
):
    """Load a raw (untokenised, unformatted) dataset.

    Resolution order, mirroring pretrain.py's `_load_raw`:
      1. If the argument is a directory, try `load_from_disk` (Arrow).
      2. If it is an existing file, load as JSONL.
      3. Otherwise treat it as a HuggingFace Hub identifier.
    Returns None if `path_or_name` is falsy.
    """
    if not path_or_name:
        return None
    if os.path.isdir(path_or_name):
        try:
            ds = load_from_disk(path_or_name)
            logger.info("Loaded Arrow dataset from %s: %d examples", path_or_name, len(ds))
            return ds
        except Exception:
            pass
    if os.path.exists(path_or_name):
        ds = load_dataset("json", data_files=path_or_name, split="train")
        logger.info("Loaded JSONL dataset from %s: %d examples", path_or_name, len(ds))
        return ds
    kwargs = {}
    if dataset_config:
        kwargs["name"] = dataset_config
    ds = load_dataset(path_or_name, split=dataset_split, **kwargs)
    logger.info("Loaded HF dataset '%s': %d examples", path_or_name, len(ds))
    return ds


def _prepared_cache_metadata_path(cache_path: str) -> str:
    return os.path.join(cache_path, "grpo_prepare_config.json")


def _prepared_cache_matches(cache_path: str, expected: dict, label: str) -> bool:
    metadata_path = _prepared_cache_metadata_path(cache_path)
    if not os.path.exists(metadata_path):
        if expected.get("steps_col") is None and not expected.get("prompt_template"):
            logger.warning(
                "[%s] Loading legacy prepared cache without metadata: %s",
                label,
                cache_path,
            )
            return True
        logger.warning(
            "[%s] Ignoring legacy prepared cache without metadata because the "
            "current formatting uses steps or a prompt template: %s",
            label,
            cache_path,
        )
        return False

    try:
        with open(metadata_path) as f:
            found = json.load(f)
    except Exception as exc:
        logger.warning("[%s] Ignoring unreadable prepared cache metadata %s: %s", label, metadata_path, exc)
        return False

    if found != expected:
        logger.warning(
            "[%s] Ignoring prepared cache with stale formatting metadata: %s",
            label,
            cache_path,
        )
        logger.warning("[%s] Expected cache metadata: %s", label, expected)
        logger.warning("[%s] Found cache metadata: %s", label, found)
        return False
    return True


def _save_prepared_cache(dataset, cache_path: str, metadata: dict, label: str) -> None:
    if os.path.exists(cache_path):
        logger.warning(
            "[%s] Prepared cache path already exists but was not used; skipping save: %s",
            label,
            cache_path,
        )
        return
    logger.info("Saving prepared %s cache: %s", label, cache_path)
    dataset.save_to_disk(cache_path)
    with open(_prepared_cache_metadata_path(cache_path), "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)


def prepare_grpo_datasets(training_args, grpo_args, prompt_template, is_chat,
                          tokenizer, task=None):
    num_proc = training_args.num_proc or None
    sep = training_args.question_answer_sep
    steps_col = training_args.steps_column
    cache_metadata = {
        "prompt_col": grpo_args.prompt_column,
        "solution_col": grpo_args.solution_column,
        "steps_col": steps_col,
        "sep": sep,
        "prompt_template": prompt_template,
        "is_chat": is_chat,
        "filter_missing": grpo_args.filter_missing_solution,
        "filter_length": grpo_args.filter_prompt_length,
        "max_prompt_length": grpo_args.max_prompt_length,
    }
    # Only stamp the task into the metadata when one is active, so existing
    # (task-less) prepared caches for math/graph runs stay valid.
    if task is not None:
        cache_metadata["task"] = task.name

    shared_kwargs = dict(
        prompt_col=grpo_args.prompt_column,
        solution_col=grpo_args.solution_column,
        steps_col=steps_col,
        sep=sep,
        prompt_template=prompt_template,
        is_chat=is_chat,
        tokenizer=tokenizer,
        filter_missing=grpo_args.filter_missing_solution,
        filter_length=grpo_args.filter_prompt_length,
        max_prompt_length=grpo_args.max_prompt_length,
        num_proc=num_proc,
        task=task,
    )

    # ---- Train ----
    if (
        training_args.train_tokenized_cache
        and os.path.exists(training_args.train_tokenized_cache)
        and _prepared_cache_matches(training_args.train_tokenized_cache, cache_metadata, "train")
    ):
        logger.info(
            "Loading prepared train cache: %s",
            training_args.train_tokenized_cache,
        )
        dataset = load_from_disk(training_args.train_tokenized_cache)
    else:
        raw = _load_raw_for_grpo(
            training_args.dataset_path or training_args.dataset_name,
            dataset_config=training_args.dataset_config,
            dataset_split=training_args.dataset_split,
        )
        if raw is None:
            raise ValueError("Must specify either --dataset_path or --dataset_name.")
        dataset = _prepare_split(raw, **shared_kwargs, label="train")
        if training_args.train_tokenized_cache:
            _save_prepared_cache(dataset, training_args.train_tokenized_cache, cache_metadata, "train")

    # ---- Eval ----
    eval_dataset = None

    if (
        training_args.eval_tokenized_cache
        and os.path.exists(training_args.eval_tokenized_cache)
        and _prepared_cache_matches(training_args.eval_tokenized_cache, cache_metadata, "eval")
    ):
        logger.info(
            "Loading prepared eval cache: %s",
            training_args.eval_tokenized_cache,
        )
        eval_dataset = load_from_disk(training_args.eval_tokenized_cache)
        if training_args.eval_dataset_path:
            logger.warning(
                "Ignoring --eval_dataset_path=%s because --eval_tokenized_cache is present.",
                training_args.eval_dataset_path,
            )
        if training_args.eval_holdout_size > 0:
            logger.warning(
                "Ignoring --eval_holdout_size=%d because --eval_tokenized_cache is present.",
                training_args.eval_holdout_size,
            )

    elif training_args.eval_dataset_path:
        raw_eval = _load_raw_for_grpo(training_args.eval_dataset_path)
        eval_dataset = _prepare_split(raw_eval, **shared_kwargs, label="eval")
        if training_args.eval_tokenized_cache:
            _save_prepared_cache(eval_dataset, training_args.eval_tokenized_cache, cache_metadata, "eval")
        if training_args.eval_holdout_size > 0:
            logger.warning(
                "Ignoring --eval_holdout_size=%d because --eval_dataset_path is set.",
                training_args.eval_holdout_size,
            )

    elif training_args.eval_holdout_size > 0:
        split = dataset.train_test_split(
            test_size=training_args.eval_holdout_size,
            seed=_SPLIT_SEED,
        )
        dataset, eval_dataset = split["train"], split["test"]
        logger.info(
            "Carved eval holdout from prepared train (split seed=%d, fixed to "
            "match finetune.py): train=%d  eval=%d",
            _SPLIT_SEED,
            len(dataset),
            len(eval_dataset),
        )

    logger.info(
        "Final dataset: train=%d%s  columns=%s  is_chat=%s",
        len(dataset),
        f"  eval={len(eval_dataset)}" if eval_dataset is not None else "",
        dataset.column_names,
        is_chat,
    )
    return dataset, eval_dataset


def main():
    parser = HfArgumentParser((TrainingArguments, GRPOArguments))
    training_args, grpo_args = parser.parse_args_into_dataclasses()

    os.makedirs(training_args.output_dir, exist_ok=True)

    # W&B setup: prefer explicit project_name, but don't override a pre-set WANDB_PROJECT.
    project = getattr(training_args, "project_name", None)
    if project and project != "posttraining":
        os.environ["WANDB_PROJECT"] = project
    elif "WANDB_PROJECT" not in os.environ:
        os.environ["WANDB_PROJECT"] = project or "posttraining"
    os.environ["WANDB_DIR"] = training_args.output_dir
    if getattr(training_args, "run_name", None):
        os.environ["WANDB_NAME"] = training_args.run_name

    set_seed(training_args.seed)

    # -------------------------------------------------------------------------
    # Tokenizer
    # -------------------------------------------------------------------------
    tokenizer_path = training_args.tokenizer_name_or_path or training_args.model_name_or_path
    logger.info("Loading tokenizer from: %s", tokenizer_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    is_chat = hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None
    logger.info("Chat template detected: %s", is_chat)

    # Tokenizer vs. model-checkpoint vocab sanity check — fail fast before
    # we hit a CUDA `indexSelectLargeIndex` assert in `embed_tokens` because
    # the tokenizer differs from the one the checkpoint was pretrained with.
    ckpt_vocab = int(getattr(AutoConfig.from_pretrained(training_args.model_name_or_path),
                             "vocab_size", -1))
    tok_vocab = len(tokenizer)
    logger.info("Vocab sizes — tokenizer: %d, checkpoint: %d", tok_vocab, ckpt_vocab)
    if ckpt_vocab > 0 and tok_vocab > ckpt_vocab:
        raise ValueError(
            f"Tokenizer vocab ({tok_vocab}) is larger than model checkpoint vocab "
            f"({ckpt_vocab}). The checkpoint at '{training_args.model_name_or_path}' "
            f"was pretrained with a different tokenizer than '{tokenizer_path}'. "
            "Either point --tokenizer_name_or_path at the checkpoint directory (it "
            "contains the tokenizer files saved by pretrain.py), or explicitly call "
            "model.resize_token_embeddings(len(tokenizer)) if you really mean to "
            "grow the embedding table with random rows."
        )

    # -------------------------------------------------------------------------
    # Prompt template
    # -------------------------------------------------------------------------
    if grpo_args.prompt_template_path and grpo_args.prompt_template_key:
        with open(grpo_args.prompt_template_path) as f:
            prompt_template = json.load(f)[grpo_args.prompt_template_key]
        logger.info(
            "Loaded prompt template '%s' from %s",
            grpo_args.prompt_template_key,
            grpo_args.prompt_template_path,
        )
    else:
        prompt_template = DEFAULT_PROMPT
        logger.info(f"Using default template: {DEFAULT_PROMPT}")

    # -------------------------------------------------------------------------
    # Task (see components/tasks). Math/graph GRPO keeps the legacy column/sep
    # formatting and rewards below; non-math tasks (wikisql, kodcode) route
    # prompt building and reward scoring through the shared Task, so GRPO
    # rollouts see the same prompt prefix as SFT and are scored identically to
    # the eval scripts. --task 'auto' derives the task from the dataset id.
    # -------------------------------------------------------------------------
    dataset_id = training_args.dataset_path or training_args.dataset_name
    task_name = resolve_task_name(getattr(training_args, "task", "auto"), dataset_id)
    grpo_task = get_task(task_name) if task_name in ("wikisql", "kodcode") else None
    if grpo_task is not None:
        logger.info("Task-based GRPO formatting/reward: %s", grpo_task.name)

    # -------------------------------------------------------------------------
    # Datasets (load + format + filter, with optional Arrow caching)
    # -------------------------------------------------------------------------
    sep = training_args.question_answer_sep
    dataset, eval_dataset = prepare_grpo_datasets(
        training_args=training_args,
        grpo_args=grpo_args,
        prompt_template=prompt_template,
        is_chat=is_chat,
        tokenizer=tokenizer,
        task=grpo_task,
    )

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    model_path = training_args.model_name_or_path
    logger.info("Loading model from: %s", model_path)

    attn_impl = "flash_attention_2"
    bf16 = bool(getattr(training_args, "bf16", False))
    torch_dtype = torch.bfloat16 if bf16 else None

    model_config = AutoConfig.from_pretrained(model_path)
    model_config._attn_implementation = attn_impl

    # An explicit --proper_scaling flag must agree with the checkpoint: a
    # parameterization flip breaks weight loading (plain vs .linear.-nested
    # keys leave every projection randomly initialized) and reinterprets the
    # weights under different attention/residual/lm_head scaling.
    if grpo_args.proper_scaling is not None:
        ckpt_value = getattr(model_config, "proper_scaling", None)
        if ckpt_value is not None and bool(ckpt_value) != bool(grpo_args.proper_scaling):
            raise ValueError(
                f"--proper_scaling={bool(grpo_args.proper_scaling)} conflicts with the "
                f"checkpoint's proper_scaling={bool(ckpt_value)} ({model_path}). A checkpoint "
                "cannot be reinterpreted under a different parameterization; point "
                "model_name_or_path at a checkpoint trained with the matching setting."
            )
        model_config.proper_scaling = bool(grpo_args.proper_scaling)

    if _is_scaled_llama_checkpoint(model_config):
        logger.info(
            "Detected ScaledLlamaForCausalLM checkpoint (architectures=%s, "
            "proper_scaling=%s) — loading with custom class.",
            getattr(model_config, "architectures", None),
            getattr(model_config, "proper_scaling", False),
        )
        model = ScaledLlamaForCausalLM.from_pretrained(
            model_path,
            config=model_config,
            torch_dtype=torch_dtype,
            attn_implementation=attn_impl,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=model_config,
            torch_dtype=torch_dtype,
            attn_implementation=attn_impl,
        )
    model.config._attn_implementation = attn_impl

    if getattr(training_args, "bf16", False):
        model.to(torch.bfloat16)

    # FSDP doesn't support 0-D scalar parameters; unsqueeze them to 1-D.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() == 0:
                param.data = param.data.unsqueeze(0)
                logger.info("Unsqueezed scalar param for FSDP: %s", name)

    # -------------------------------------------------------------------------
    # GRPOConfig
    # -------------------------------------------------------------------------
    # Derive eval_strategy: honour whatever training_args says, but if eval_dataset
    # is present and the user left the default "no", promote to "steps".
    if eval_dataset is not None:
        eval_strategy = training_args.eval_strategy
        if str(eval_strategy) == "no":
            eval_strategy = "steps"
            logger.info("eval_holdout_size > 0 but eval_strategy='no'; overriding to 'steps'")
    else:
        eval_strategy = "no"

    grpo_config_kwargs = dict(
        output_dir=training_args.output_dir,
        run_name=getattr(training_args, "run_name", None),
        report_to=training_args.report_to,
        max_steps=training_args.max_steps,
        per_device_train_batch_size=training_args.per_device_train_batch_size,
        # NOTE: --per_device_eval_batch_size is parsed but deliberately NOT forwarded: every GRPO eval runs with the HF
        # default of 8 completions per device (one prompt x 8 generations). TRL also uses that value as the chunk
        # size of the eval log-prob forward, and with 32 the 3B numina eval reserved 85-88 GB per GPU (local probe,
        # 2026-11-12), more than an 80 GB H100 has. Forward it only together with a per-task memory check.
        gradient_accumulation_steps=training_args.gradient_accumulation_steps,
        learning_rate=training_args.learning_rate,
        warmup_steps=training_args.warmup_steps,
        weight_decay=training_args.weight_decay,
        lr_scheduler_type=training_args.lr_scheduler_type,
        lr_scheduler_kwargs=training_args.lr_scheduler_kwargs,
        logging_steps=training_args.logging_steps,
        # max_prompt_length=grpo_args.max_prompt_length,
        max_completion_length=grpo_args.max_completion_length,
        num_generations=grpo_args.num_generations,
        temperature=grpo_args.temperature,
        top_p=grpo_args.top_p,
        top_k=grpo_args.top_k,
        min_p=grpo_args.min_p,
        seed=training_args.seed,
        bf16=getattr(training_args, "bf16", False),
        gradient_checkpointing=getattr(training_args, "gradient_checkpointing", False),
        gradient_checkpointing_kwargs=getattr(training_args, "gradient_checkpointing_kwargs", None),
        fsdp=training_args.fsdp,
        fsdp_config=training_args.fsdp_config,
        save_steps=getattr(training_args, "save_steps", 500),
        save_total_limit=getattr(training_args, "save_total_limit", 3),
        save_only_model=getattr(training_args, "save_only_model", False),   # checkpoints without optimizer/scheduler/rng state
        eval_strategy=eval_strategy,
        eval_steps=training_args.eval_steps if eval_dataset is not None else None,
        use_vllm=grpo_args.use_vllm,
        beta=grpo_args.beta,
        epsilon=grpo_args.epsilon,
        epsilon_high=grpo_args.epsilon_high,
        num_iterations=grpo_args.num_iterations,
        scale_rewards=grpo_args.scale_rewards,
        loss_type=grpo_args.loss_type,
        importance_sampling_level=grpo_args.importance_sampling_level,
        mask_truncated_completions=grpo_args.mask_truncated_completions,
    )

    # A run keeps only its final model (see the end of main()). save_steps beyond the last step means no checkpoint
    # is wanted at all, but with a save strategy set this transformers version still writes one at the end of
    # training (at 3B: 21 GB, the weights a second time plus the optimizer state), so checkpointing is switched off.
    if training_args.max_steps > 0 and grpo_config_kwargs["save_steps"] > training_args.max_steps:
        logger.info("save_steps %s > max_steps %s: checkpointing off, final model + trainer_state.json only",
                    grpo_config_kwargs["save_steps"], training_args.max_steps)
        grpo_config_kwargs["save_strategy"] = "no"

    if grpo_args.generation_batch_size is not None:
        grpo_config_kwargs["generation_batch_size"] = grpo_args.generation_batch_size

    if grpo_args.use_vllm:
        grpo_config_kwargs.update(
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=grpo_args.vllm_gpu_memory_utilization,
            vllm_tensor_parallel_size=grpo_args.vllm_tensor_parallel_size,
        )

    grpo_config = GRPOConfig(**grpo_config_kwargs)

    # -------------------------------------------------------------------------
    # vLLM model registration (rollout side only)
    # -------------------------------------------------------------------------
    # Must happen before GRPOTrainer is instantiated, because GRPO's vllm
    # colocate path constructs the underlying vllm.LLM in the trainer's
    # __init__, and ModelRegistry must already know about
    # ScaledLlamaForCausalLM by then for vLLM to resolve the architecture
    # advertised in the checkpoint's config.json.
    _maybe_register_scaled_llama_for_vllm(model.config, grpo_args.use_vllm)

    # -------------------------------------------------------------------------
    # Trainer
    # -------------------------------------------------------------------------
    # Reward mode is task/dataset-specific:
    #   - 'boxed'  : extract \boxed{...} from completion + gold (NuminaMath/MATH)
    #   - 'gsm8k'  : numerical answer match — pred extracted after ####/###,
    #                gold after the marker or, if absent, the bare answer column
    #                (openai/gsm8k and zen-E/GSM8k-Aug)
    #   - 'wikisql': exact match on normalized SQL, scored by the shared
    #                WikiSQLTask (same scoring as the SFT / eval pipeline)
    #   - 'if'     : instruction-following — the gold `solution` holds the raw
    #                ground_truth constraint list (allenai/IF_multi_constraints
    #                style); reward = fraction of constraints satisfied, scored
    #                by the open-instruct IFEval checkers (components/if_eval)
    #   - 'kodcode': coding — the gold `solution` holds the row's pytest test
    #                suite (KodCode); reward 1.0 iff the completion's code
    #                passes every unit test, executed in a subprocess
    #   - 'marker' : extract text after the last `sep` from both, then compare
    #                (case-insensitive, whitespace-normalized). Works for both
    #                with-steps and answer-only SFT-prepared data, and for
    #                plain-string or chat completions alike.
    reward_mode = _resolve_reward_mode(grpo_args.reward_mode, dataset_id, task_name)
    logger.info("Reward mode: %s (requested=%s, task=%s, dataset=%s)",
                reward_mode, grpo_args.reward_mode, task_name, dataset_id)
    if reward_mode == "boxed":
        reward_func = _make_boxed_reward()
    elif reward_mode == "gsm8k":
        reward_func = _make_gsm8k_reward()
    elif reward_mode == "wikisql":
        reward_func = _make_task_reward(grpo_task or get_task("wikisql"))
    elif reward_mode == "if":
        reward_func = make_if_reward()
    elif reward_mode == "kodcode":
        reward_func = make_kodcode_reward()
    elif reward_mode == "graph":
        reward_func = _make_graph_reward(sep)
    elif reward_mode == "graph_path":
        reward_func = make_graph_path_reward(sep)
    elif reward_mode == "marker":
        reward_func = _make_accuracy_reward_after_marker(
            sep,
            step_reward_weight=grpo_args.step_reward_weight,
        )
    else:
        raise ValueError(
            f"Unknown reward_mode={grpo_args.reward_mode!r}. Expected one of: "
            "'auto', 'marker', 'boxed', 'gsm8k', 'wikisql', 'if', 'kodcode', "
            "'graph', 'graph_path'."
        )

    if grpo_args.log_samples_every > 0:
        reward_func = _SampleLogger(
            reward_func,
            log_every=grpo_args.log_samples_every,
            num_samples=grpo_args.log_samples_n,
        )
        logger.info(
            "Sample logging enabled: every %d reward-fn calls, %d samples",
            grpo_args.log_samples_every,
            grpo_args.log_samples_n,
        )

    trainer_cls = (
        CompletePGRPOTrainer
        if bool(getattr(model.config, "proper_scaling", False))
        else GRPOTrainer
    )
    if trainer_cls is CompletePGRPOTrainer:
        logger.info("Using CompleteP-aware GRPO optimizer parameter groups.")

    trainer = trainer_cls(
        model=model,
        reward_funcs=reward_func,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        args=grpo_config,
        processing_class=tokenizer,
    )

    # A checkpoint trained under a standalone alignment spec is marked in its config: resolve_spec refuses
    # to train it without a spec (that would silently switch the optimizer back to CompleteP).
    if grpo_args.alignment_spec or bool(getattr(model.config, "alignment_standalone", False)):
        if trainer_cls is not CompletePGRPOTrainer:
            raise ValueError("--alignment_spec rescales the CompleteP parameter groups; it needs a "
                             "proper_scaling checkpoint.")
        from practical.alignment_lr import mark_config, resolve_spec

        alignment_spec = resolve_spec(grpo_args.alignment_spec, model.config)
        if alignment_spec is not None:
            trainer.alignment_spec = alignment_spec
            if alignment_spec.standalone:
                mark_config(model.config, alignment_spec)
            logger.info("Alignment-based learning rates: spec %r (standalone=%s) from %s", alignment_spec.name,
                        alignment_spec.standalone, grpo_args.alignment_spec)

    # -------------------------------------------------------------------------
    # Train
    # -------------------------------------------------------------------------
    train_result = trainer.train()
    metrics = train_result.metrics

    # GRPOTrainer logs reward metrics step-by-step but does not include them in
    # train_result.metrics. Pull the most recent train reward values from the
    # log history so they are captured in the saved train_results.json.
    reward_keys = {"reward", "reward_std"} | {
        k
        for entry in trainer.state.log_history
        for k in entry
        if k.startswith("rewards/")
    }
    for entry in reversed(trainer.state.log_history):
        if "reward" in entry and "eval_reward" not in entry:
            for k in reward_keys:
                if k in entry and k not in metrics:
                    metrics[k] = entry[k]
            break

    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_model()

    # trainer_state.json (the eval history) goes to the top level of the run dir, where the analysis scripts look
    # first, so that a finished run needs no checkpoint directory. Written before the final evaluation: it holds
    # what a checkpoint at the last step holds (plus the train summary entry).
    try:
        trainer.save_state()
    except Exception as e:  # never fail a finished run over the state file
        logger.warning("Could not write trainer_state.json: %s", e)

    # -------------------------------------------------------------------------
    # Final evaluation
    # -------------------------------------------------------------------------
    if eval_dataset is not None:
        logger.info("Running final evaluation...")
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)

    # Keep only the final model: the checkpoint of the last step duplicates it (and, unless save_only_model, adds the
    # optimizer state). Remove that checkpoint once the final model and trainer_state.json are on disk. Checkpoints
    # of earlier steps (save_total_limit > 1) are intermediate states and stay; KEEP_END_CHECKPOINT=1 opts out.
    if trainer.is_world_process_zero() and os.environ.get("KEEP_END_CHECKPOINT", "0") != "1":
        out_dir = training_args.output_dir
        end_checkpoint = os.path.join(out_dir, f"checkpoint-{trainer.state.global_step}")
        final_saved = os.path.isfile(os.path.join(out_dir, "trainer_state.json")) and any(
            name.endswith((".safetensors", ".bin")) and name.startswith(("model", "pytorch_model"))
            for name in os.listdir(out_dir))
        if os.path.isdir(end_checkpoint) and final_saved:
            try:
                shutil.rmtree(end_checkpoint)
                logger.info("Removed the end-of-training checkpoint %s (the final model is in %s)", end_checkpoint, out_dir)
            except Exception as e:  # never fail a finished run over the cleanup
                logger.warning("Could not remove %s: %s", end_checkpoint, e)

    try:
        import wandb  # type: ignore
    except Exception as e:
        logger.warning("W&B not available; skipping wandb.finish(). (%s)", e)
    else:
        if wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
