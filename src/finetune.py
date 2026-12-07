"""
Supervised finetuning (SFT) with proper (CompleteP) scaling.

Adapts the GSM-8K finetuning pipeline to the posttraining repo's properly-scaled
Llama (see src/pretrain.py): the model is built / loaded with the same CompleteP
machinery and trained with the CompleteP AdamW parameter grouping, so width- and
depth-scaling stay consistent with pretraining. Finetune either:

  - a properly-scaled checkpoint produced by pretrain.py (from_pretrained=True,
    detected by config.architectures / config.proper_scaling), or
  - a standard HF checkpoint (from_pretrained=True, vanilla Trainer), or
  - from scratch with model_name_or_path="llama" (from_pretrained=False).

The ``--task`` flag selects dataset-specific prompt building and eval scoring
(see src/components/tasks; 'auto' derives the task from dataset_name):
  - gsm8k / math / numina : math reasoning SFT
      - GSM-8K  (openai/gsm8k):          question / answer, '####' extraction
      - NuminaMath (AI-MO/NuminaMath-*): problem / solution, '\\boxed{}' extraction
  - wikisql               : text-to-SQL on WikiSQL (Salesforce/wikisql;
      materialize splits first with scripts/prepare_wikisql.py and point
      dataset_path / eval_dataset_path at them)
  - if                    : instruction following with verifiable constraints
      (materialize with scripts/prepare_if_sft.py; prompts use the same
      "{prompt}\\nResponse:" template as the GRPO IF rollouts)
  - kodcode               : Python coding on KodCode/KodCode-Light-RL-10K
      (question / r1_solution, easy-difficulty rows only; generation eval
      executes each row's unit tests against the generated code)

The prompt is masked from the loss (loss only on the target completion), and a
generation-based exact-match accuracy is reported at each eval step.
"""

import os
import logging

import torch
from datasets import load_dataset, load_from_disk
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    set_seed,
)

from components.arguments import ModelArguments, TrainingArguments
from components.tasks import get_task
from modeling_llama_nov20 import CompletePLMHead, ScaledLlamaForCausalLM
from pretrain import (
    CompletePTrainer,
    configure_custom_llama_config,
    convert_lm_head_to_completep,
)
from eval_math import GenerationEvalCallback

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_SPLIT_SEED = 42


# =============================================================================
# Data collator (padded, prompt masked — mirrors the GSM-8K finetuning collator)
# =============================================================================

class SFTCollator:
    """Pad input_ids/labels to the longest sequence in the batch.

    Labels are already prompt-masked (-100 on the prompt) at tokenization time;
    here we only pad. Padding positions get label -100 and attention 0.
    """

    def __init__(self, tokenizer, max_seq_len: int):
        self.max_seq_len = max_seq_len
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def __call__(self, examples: list) -> dict:
        input_ids = [ex["input_ids"][: self.max_seq_len] for ex in examples]
        labels = [ex["labels"][: self.max_seq_len] for ex in examples]
        max_len = max(len(ids) for ids in input_ids)

        padded_ids, padded_labels, attn = [], [], []
        for ids, lab in zip(input_ids, labels):
            pad_len = max_len - len(ids)
            padded_ids.append(ids + [self.pad_token_id] * pad_len)
            padded_labels.append(lab + [-100] * pad_len)
            attn.append([1] * len(ids) + [0] * pad_len)

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }


# =============================================================================
# Dataset preparation
# =============================================================================

def _format_example(prompt, target, tokenizer, use_chat_template, render_fn):
    """Tokenize one example into (input_ids, labels) with the prompt masked.

    ``prompt`` / ``target`` come from the task (task.build_prompt /
    task.build_target); ``render_fn`` (task.render_prompt) produces the exact
    plain-text prefix also used by eval_math.encode_prompt, so train- and
    eval-time prompts are identical.
    """
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        full_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt},
             {"role": "assistant", "content": target}],
            tokenize=True,
        )
        prefix_len = len(tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True,
        ))
    else:
        prompt_text = render_fn(prompt)
        full_text = f"{prompt_text} {target}{tokenizer.eos_token}"
        prefix_len = len(tokenizer.encode(prompt_text, add_special_tokens=False))
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    labels = [-100] * prefix_len + full_ids[prefix_len:]
    return full_ids, labels


def _load_hub_split(data_args, split):
    kwargs = {}
    if data_args.dataset_config:
        kwargs["name"] = data_args.dataset_config
    return load_dataset(data_args.dataset_name, split=split, **kwargs)


def _apply_task_filter(raw, task, num_proc):
    """Apply the task's row filter (e.g. KodCode easy-only) to a raw dataset.

    Runs on every raw load — before tokenization and before the eval-holdout
    split — so the tokenized cache and the raw reload used for the holdout
    stay row-aligned.
    """
    if getattr(task, "filter_fn", None) is None:
        return raw
    before = len(raw)
    raw = raw.filter(task.filter_fn, num_proc=num_proc or None,
                     desc=f"Filtering ({task.name})")
    logger.info("Task filter (%s) kept %d/%d examples", task.name, len(raw), before)
    return raw


def prepare_datasets(data_args, tokenizer, task):
    """Load + tokenize SFT data for ``task``, returning (train_tok, eval_tok, raw_eval).

    raw_eval (untokenized) is fed to the generation-eval callback. The train
    cache holds the full tokenized train split; any eval holdout is carved
    AFTER loading so toggling/resizing the holdout never invalidates the cache.
    """
    num_proc = data_args.num_proc or min(os.cpu_count() or 1, 8)
    use_chat = data_args.use_chat_template

    def tokenize_fn(examples):
        ids_out, labels_out = [], []
        columns = list(examples.keys())
        for i in range(len(examples[columns[0]])):
            ex = {col: examples[col][i] for col in columns}
            ids, labels = _format_example(
                task.build_prompt(ex), task.build_target(ex),
                tokenizer, use_chat, task.render_prompt)
            ids_out.append(ids)
            labels_out.append(labels)
        return {"input_ids": ids_out, "labels": labels_out}

    def tokenize(raw):
        return raw.map(
            tokenize_fn, batched=True, remove_columns=raw.column_names,
            desc="Tokenizing (sft)", num_proc=num_proc or None,
        )

    # ---- Train (full split, cached) ----
    if data_args.train_tokenized_cache and os.path.exists(data_args.train_tokenized_cache):
        logger.info("Loading tokenized train cache: %s", data_args.train_tokenized_cache)
        train_full = load_from_disk(data_args.train_tokenized_cache)
    else:
        if data_args.dataset_path:
            raw_train_full = load_from_disk(data_args.dataset_path) if os.path.isdir(
                data_args.dataset_path) else load_dataset(
                "json", data_files=data_args.dataset_path, split="train")
        else:
            raw_train_full = _load_hub_split(data_args, data_args.dataset_split)
        raw_train_full = _apply_task_filter(raw_train_full, task, num_proc)
        train_full = tokenize(raw_train_full)
        if data_args.train_tokenized_cache:
            logger.info("Saving tokenized train cache: %s", data_args.train_tokenized_cache)
            train_full.save_to_disk(data_args.train_tokenized_cache)

    # ---- Eval ----
    use_holdout = data_args.eval_holdout_size and data_args.eval_holdout_size > 0
    if use_holdout:
        tok_split = train_full.train_test_split(
            test_size=data_args.eval_holdout_size, seed=_SPLIT_SEED)
        train_tok, eval_tok = tok_split["train"], tok_split["test"]

        # Reload + split the raw train identically (fixed seed + length => same
        # row indices) so raw_eval aligns 1:1 with eval_tok for generation eval.
        if data_args.dataset_path:
            raw_train = load_from_disk(data_args.dataset_path) if os.path.isdir(
                data_args.dataset_path) else load_dataset(
                "json", data_files=data_args.dataset_path, split="train")
        else:
            raw_train = _load_hub_split(data_args, data_args.dataset_split)
        raw_train = _apply_task_filter(raw_train, task, num_proc)
        raw_eval = raw_train.train_test_split(
            test_size=data_args.eval_holdout_size, seed=_SPLIT_SEED)["test"]
        logger.info("Held out %d examples from train for eval", data_args.eval_holdout_size)
    else:
        train_tok = train_full
        if data_args.eval_dataset_path:
            raw_eval = load_from_disk(data_args.eval_dataset_path) if os.path.isdir(
                data_args.eval_dataset_path) else load_dataset(
                "json", data_files=data_args.eval_dataset_path, split="train")
        else:
            raw_eval = _load_hub_split(data_args, data_args.eval_split)
        raw_eval = _apply_task_filter(raw_eval, task, num_proc)
        if data_args.eval_tokenized_cache and os.path.exists(data_args.eval_tokenized_cache):
            eval_tok = load_from_disk(data_args.eval_tokenized_cache)
        else:
            eval_tok = tokenize(raw_eval)
            if data_args.eval_tokenized_cache:
                eval_tok.save_to_disk(data_args.eval_tokenized_cache)

    logger.info("Datasets ready — train: %d  eval: %d", len(train_tok), len(eval_tok))
    return train_tok, eval_tok, raw_eval


# =============================================================================
# Model loading (CompleteP scaling)
# =============================================================================

def _is_scaled_llama_checkpoint(config) -> bool:
    """True if config describes a ScaledLlamaForCausalLM checkpoint (pretrain.py)."""
    archs = getattr(config, "architectures", None) or []
    if any("ScaledLlamaForCausalLM" in a for a in archs):
        return True
    return bool(getattr(config, "proper_scaling", True))


def load_model(model_args, training_args, tokenizer):
    """Build / load the model, mirroring pretrain.py's scaling logic."""
    name = training_args.model_name_or_path
    use_custom_scaling = (name.lower() == "llama")
    attn_impl = "flash_attention_2"

    if training_args.from_pretrained:
        config = AutoConfig.from_pretrained(name)
        config._attn_implementation = attn_impl
        if model_args.proper_scaling is not None:
            ckpt_value = getattr(config, "proper_scaling", None)
            if ckpt_value is not None and bool(ckpt_value) != bool(model_args.proper_scaling):
                raise ValueError(
                    f"--proper_scaling={bool(model_args.proper_scaling)} conflicts with the "
                    f"checkpoint's proper_scaling={bool(ckpt_value)} ({name}). A checkpoint "
                    "cannot be reinterpreted under a different parameterization; point "
                    "model_name_or_path at a checkpoint pretrained with the matching setting."
                )
            config.proper_scaling = bool(model_args.proper_scaling)
        if _is_scaled_llama_checkpoint(config):
            logger.info("Detected ScaledLlamaForCausalLM checkpoint — loading with custom class.")
            model = ScaledLlamaForCausalLM.from_pretrained(
                name, config=config, torch_dtype=torch.bfloat16, attn_implementation=attn_impl)
            if bool(getattr(model.config, "proper_scaling", True)):
                convert_lm_head_to_completep(model)
            use_custom_scaling = True
        else:
            model = AutoModelForCausalLM.from_pretrained(
                name, torch_dtype=torch.bfloat16, attn_implementation=attn_impl)
            use_custom_scaling = False
        model.config._attn_implementation = attn_impl
    else:
        config_name = model_args.template_config if use_custom_scaling else name
        config = AutoConfig.from_pretrained(config_name)
        if training_args.num_hidden_layers > 0:
            config.num_hidden_layers = training_args.num_hidden_layers
        config._attn_implementation = attn_impl
        if use_custom_scaling:
            configure_custom_llama_config(config, model_args)
            model = ScaledLlamaForCausalLM(config)
        else:
            model = AutoModelForCausalLM.from_config(config)

    proper_scaling = use_custom_scaling and bool(getattr(model.config, "proper_scaling", True))
    if proper_scaling:
        model.config.tie_word_embeddings = False

    model.resize_token_embeddings(len(tokenizer))

    if proper_scaling:
        assert model.config.tie_word_embeddings is False
        assert isinstance(model.lm_head, CompletePLMHead)
        assert model.lm_head.weight is not model.model.embed_tokens.weight
        assert model.lm_head.out_features == len(tokenizer)

    # FSDP doesn't support 0-D scalar parameters; unsqueeze them.
    with torch.no_grad():
        for n, param in model.named_parameters():
            if param.dim() == 0:
                param.data = param.data.unsqueeze(0)

    return model, use_custom_scaling, proper_scaling


# =============================================================================
# Main
# =============================================================================

def main():
    parser = HfArgumentParser((ModelArguments, TrainingArguments))
    model_args, training_args = parser.parse_args_into_dataclasses()

    os.makedirs(training_args.output_dir, exist_ok=True)
    set_seed(training_args.seed)

    # ---- W&B ----
    project = getattr(training_args, "project_name", None) or "posttraining"
    os.environ.setdefault("WANDB_PROJECT", project)
    os.environ["WANDB_DIR"] = training_args.output_dir
    if getattr(training_args, "run_name", None):
        os.environ["WANDB_NAME"] = training_args.run_name

    # ---- Tokenizer ----
    tok_path = training_args.tokenizer_name_or_path or training_args.model_name_or_path
    logger.info("Loading tokenizer from: %s", tok_path)
    tokenizer = AutoTokenizer.from_pretrained(tok_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Task + Data ----
    task = get_task(
        training_args.task,
        dataset_name=training_args.dataset_name,
        question_column=training_args.question_column,
        answer_column=training_args.answer_column,
        steps_column=training_args.steps_column,
        eval_answer_style=training_args.eval_answer_style,
    )
    logger.info("Task: %s (answer_style=%s)", task.name,
                getattr(task, "answer_style", "-"))
    train_dataset, eval_dataset, raw_eval = prepare_datasets(training_args, tokenizer, task)
    collator = SFTCollator(tokenizer, max_seq_len=training_args.max_seq_length)
    training_args.remove_unused_columns = False

    # ---- Model ----
    logger.info("Loading model: %s (from_pretrained=%s)",
                training_args.model_name_or_path, training_args.from_pretrained)
    model, use_custom_scaling, proper_scaling = load_model(model_args, training_args, tokenizer)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model params: %.1fM  (proper_scaling=%s)", n_params / 1e6, proper_scaling)

    # ---- Eval strategy ----
    if eval_dataset is not None and str(training_args.eval_strategy) == "no":
        training_args.eval_strategy = "steps"
        logger.info("eval present but eval_strategy='no'; overriding to 'steps'")

    # ---- Trainer (CompleteP when proper scaling, else vanilla) ----
    trainer_cls = CompletePTrainer if proper_scaling else Trainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )

    # ---- Optional alignment-exponent parametrization (src/practical/alignment_lr.py) ----
    if model_args.alignment_spec or bool(getattr(model.config, "alignment_standalone", False)):
        if not proper_scaling:
            raise ValueError("--alignment_spec needs a proper_scaling checkpoint.")
        from practical.alignment_lr import mark_config, resolve_spec

        alignment_spec = resolve_spec(model_args.alignment_spec, model.config)
        if alignment_spec is not None:
            trainer.alignment_spec = alignment_spec
            mark_config(model.config, alignment_spec)
            logger.info("Alignment parametrization: spec %r (standalone=%s) from %s", alignment_spec.name,
                        alignment_spec.standalone, model_args.alignment_spec)

    # ---- Generation eval callback (prompting + scoring provided by the task) ----
    logger.info("[Generation Eval] task=%s answer_style=%s (dataset=%s)",
                task.name, getattr(task, "answer_style", "-"),
                training_args.dataset_name or training_args.dataset_path)
    trainer.add_callback(GenerationEvalCallback(
        trainer=trainer,
        tokenizer=tokenizer,
        eval_dataset=raw_eval,
        task=task,
        use_chat_template=training_args.use_chat_template,
        max_new_tokens=training_args.max_new_tokens,
        gen_batch_size=training_args.per_device_eval_batch_size,
        max_eval_samples=training_args.max_eval_samples,
    ))

    # ---- Train ----
    if training_args.do_train:
        resume_ckpt = training_args.resume_from_checkpoint
        logger.info("Starting finetuning%s",
                    f" (resuming from {resume_ckpt})" if resume_ckpt else "...")
        train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_model()

    # ---- Evaluate ----
    if training_args.do_eval and eval_dataset is not None:
        logger.info("Running evaluation...")
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # ---- Summary ----
    if trainer.is_world_process_zero():
        cfg = model.config
        logger.info("\n".join([
            "========================= Run summary =========================",
            f"  run_name      : {training_args.run_name}",
            f"  output_dir    : {training_args.output_dir}",
            f"  model         : {training_args.model_name_or_path} "
            f"(from_pretrained={training_args.from_pretrained}, scaling={use_custom_scaling})",
            f"  architecture  : hidden={cfg.hidden_size} layers={cfg.num_hidden_layers} "
            f"heads={cfg.num_attention_heads} intermediate={cfg.intermediate_size} "
            f"vocab={cfg.vocab_size}  params={n_params/1e6:.1f}M",
            (f"  completep     : proper_scaling={getattr(cfg, 'proper_scaling', True)} "
             f"base_hidden={getattr(cfg, 'base_hidden_size', '-')} "
             f"base_layers={getattr(cfg, 'base_num_hidden_layers', '-')} "
             f"base_intermediate={getattr(cfg, 'base_intermediate_size', '-')} "
             f"depth_alpha={getattr(cfg, 'depth_alpha', '-')} "
             f"output_mult={getattr(cfg, 'output_mult', '-')}") if use_custom_scaling else "",
            f"  task          : {task.name} "
            f"(answer_style={getattr(task, 'answer_style', '-')})",
            f"  dataset       : {training_args.dataset_name or training_args.dataset_path} "
            f"(config={training_args.dataset_config}) q={training_args.question_column} "
            f"a={training_args.answer_column} chat_template={training_args.use_chat_template}",
            f"  sizes         : train={len(train_dataset)} eval={len(eval_dataset)}",
            f"  optim         : lr={training_args.learning_rate} wd={training_args.weight_decay} "
            f"warmup={training_args.warmup_steps} max_steps={training_args.max_steps} "
            f"epochs={training_args.num_train_epochs}",
            "===============================================================",
        ]))

    try:
        import wandb  # type: ignore
    except Exception:
        pass
    else:
        if wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
