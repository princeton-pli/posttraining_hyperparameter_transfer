import json
import logging
import os
import torch
from datasets import load_dataset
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default prompt template: matches the qwen_math_prompt used in SFT preprocessing.
# QWEN_MATH_PROMPT = "{problem}\nPlease reason step by step, and put your final answer within \\boxed{}."
DEFAULT_PROMPT = ""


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


def _make_accuracy_reward_after_marker(marker: str):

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
            gold_ans = _extract_after_marker(gold, marker)
            if not gold_ans or not pred:
                rewards.append(0.0)
                continue
            gold_norm = " ".join(gold_ans.lower().split())
            pred_norm = " ".join(pred.lower().split())
            rewards.append(1.0 if gold_norm in pred_norm else 0.0)
        return rewards

    _accuracy_reward_after_marker.__name__ = "accuracy_reward_after_marker"
    return _accuracy_reward_after_marker


def _prepare_split(raw, prompt_col, solution_col, steps_col, sep, prompt_template,
                   is_chat, tokenizer, filter_missing, filter_length,
                   max_prompt_length, num_proc, label="train"):
    """Format and filter one dataset split (train or eval)."""

    def _format_for_grpo(example):
        if prompt_template:
            formatted_prompt = prompt_template.replace("{problem}", example[prompt_col])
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
            prompt = f"{example[prompt_col]}{sep}"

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
    # Dataset
    # -------------------------------------------------------------------------
    if training_args.dataset_path:
        raw_dataset = load_dataset(
            "json",
            data_files=training_args.dataset_path,
            split="train",  # load_dataset always wraps local files under "train"
        )
        logger.info(
            "Loaded local dataset from '%s': %d examples",
            training_args.dataset_path,
            len(raw_dataset),
        )
    else:
        ds_kwargs = {}
        if training_args.dataset_config:
            ds_kwargs["name"] = training_args.dataset_config
        raw_dataset = load_dataset(
            training_args.dataset_name,
            split=training_args.dataset_split,
            **ds_kwargs,
        )
        logger.info("Loaded dataset: %d examples", len(raw_dataset))

    # -------------------------------------------------------------------------
    # Eval dataset — either loaded from --eval_dataset_path or carved out of
    # the training data via --eval_holdout_size. The path-based source wins if
    # both are provided.
    # -------------------------------------------------------------------------
    raw_eval = None
    if training_args.eval_dataset_path:
        raw_eval = load_dataset(
            "json",
            data_files=training_args.eval_dataset_path,
            split="train",
        )
        logger.info(
            "Loaded eval dataset from '%s': %d examples",
            training_args.eval_dataset_path,
            len(raw_eval),
        )
        if training_args.eval_holdout_size > 0:
            logger.warning(
                "Ignoring --eval_holdout_size=%d because --eval_dataset_path is set.",
                training_args.eval_holdout_size,
            )
    elif training_args.eval_holdout_size > 0:
        split = raw_dataset.train_test_split(
            test_size=training_args.eval_holdout_size,
            seed=training_args.seed,
        )
        raw_dataset, raw_eval = split["train"], split["test"]
        logger.info(
            "Eval holdout split (raw): train=%d  eval=%d",
            len(raw_dataset),
            len(raw_eval),
        )

    # -------------------------------------------------------------------------
    # Prompt template
    # -------------------------------------------------------------------------
    prompt_col = grpo_args.prompt_column
    solution_col = grpo_args.solution_column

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
    # Format + filter both splits through the same pipeline
    # -------------------------------------------------------------------------
    num_proc = training_args.num_proc or None
    # steps_col = grpo_args.steps_column or None
    steps_col = None # Don't use reasoning 
    sep = training_args.question_answer_sep
    if steps_col:
        logger.info(
            "Reasoning steps column: '%s' — using '%s'-marker accuracy reward",
            steps_col,
            sep,
        )
    shared_kwargs = dict(
        prompt_col=prompt_col,
        solution_col=solution_col,
        steps_col=steps_col,
        sep=sep,
        prompt_template=prompt_template,
        is_chat=is_chat,
        tokenizer=tokenizer,
        filter_missing=grpo_args.filter_missing_solution,
        filter_length=grpo_args.filter_prompt_length,
        max_prompt_length=grpo_args.max_prompt_length,
        num_proc=num_proc,
    )
    dataset = _prepare_split(raw_dataset, **shared_kwargs, label="train")
    eval_dataset = _prepare_split(raw_eval, **shared_kwargs, label="eval") if raw_eval is not None else None

    logger.info(
        "Final dataset: train=%d%s  columns=%s  is_chat=%s",
        len(dataset),
        f"  eval={len(eval_dataset)}" if eval_dataset is not None else "",
        dataset.column_names,
        is_chat,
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
        gradient_accumulation_steps=training_args.gradient_accumulation_steps,
        learning_rate=training_args.learning_rate,
        logging_steps=training_args.logging_steps,
        # max_prompt_length=grpo_args.max_prompt_length,
        max_completion_length=grpo_args.max_completion_length,
        num_generations=grpo_args.num_generations,
        seed=training_args.seed,
        bf16=getattr(training_args, "bf16", False),
        gradient_checkpointing=getattr(training_args, "gradient_checkpointing", False),
        gradient_checkpointing_kwargs=getattr(training_args, "gradient_checkpointing_kwargs", None),
        fsdp=training_args.fsdp,
        fsdp_config=training_args.fsdp_config,
        save_steps=getattr(training_args, "save_steps", 500),
        save_total_limit=getattr(training_args, "save_total_limit", 3),
        eval_strategy=eval_strategy,
        eval_steps=training_args.eval_steps if eval_dataset is not None else None,
        use_vllm=grpo_args.use_vllm,
        beta=grpo_args.beta,
        epsilon=grpo_args.epsilon,
    )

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
    # Marker-aware string-match reward: extracts the text after the last `sep`
    # from both gold and completion, then compares (case-insensitive, whitespace-
    # normalized). When `steps_col` is None the gold solution has no marker,
    # in which case _extract_after_marker returns the trimmed full string —
    # so this reward works for both with-steps and answer-only regimes, and
    # for plain-string or chat completions alike.
    reward_func = _make_accuracy_reward_after_marker(sep)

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

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_func,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        args=grpo_config,
        processing_class=tokenizer,
    )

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

    # -------------------------------------------------------------------------
    # Final evaluation
    # -------------------------------------------------------------------------
    if eval_dataset is not None:
        logger.info("Running final evaluation...")
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)

    try:
        import wandb  # type: ignore
    except Exception as e:
        logger.warning("W&B not available; skipping wandb.finish(). (%s)", e)
    else:
        if wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
