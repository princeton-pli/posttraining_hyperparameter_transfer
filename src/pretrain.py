"""
Causal LM pretraining script.

Supports:
- Local JSONL datasets (graph data, plain text, etc.) with configurable columns
- HuggingFace hub datasets
- Packed sequence collation (padding-free, FlashAttention varlen compatible)
- From-scratch or from-pretrained model initialization
- W&B logging
"""

import os
import logging
from dataclasses import dataclass, field
from typing import Optional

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

from components.arguments import TrainingArguments

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# Arguments
# =============================================================================

@dataclass
class PretrainArguments:
    """Arguments for the pretraining script."""

    model_name_or_path: str = field(
        metadata={"help": "Path or HF hub name of the model config / checkpoint."},
    )

    tokenizer_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Tokenizer path. Defaults to model_name_or_path."},
    )

    from_pretrained: bool = field(
        default=False,
        metadata={"help": "Load pretrained weights. If False, train from scratch with model config."},
    )

    num_hidden_layers: int = field(
        default=-1,
        metadata={"help": "Override num_hidden_layers in config (only used when from_pretrained=False)."},
    )

    # -- Dataset --
    dataset_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to a local JSONL file (or directory saved with save_to_disk). "
                "When set, dataset_name is ignored."
            )
        },
    )

    dataset_name: Optional[str] = field(
        default=None,
        metadata={"help": "HuggingFace dataset identifier."},
    )

    dataset_config: Optional[str] = field(
        default=None,
        metadata={"help": "Dataset configuration name (e.g. 'default')."},
    )

    dataset_split: str = field(
        default="train",
        metadata={"help": "Dataset split to use for training."},
    )

    # -- Column config --
    text_column: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Column containing plain text to train on. "
                "Mutually exclusive with question_column / answer_column."
            )
        },
    )

    question_column: Optional[str] = field(
        default="question",
        metadata={"help": "Column for the question / prompt (used when text_column is None)."},
    )

    answer_column: Optional[str] = field(
        default="answer",
        metadata={"help": "Column for the answer / completion (used when text_column is None)."},
    )

    question_answer_sep: str = field(
        default="\n",
        metadata={"help": "Separator inserted between question and answer when concatenating."},
    )

    # -- Tokenization / sequence length --
    max_seq_length: int = field(
        default=2048,
        metadata={"help": "Maximum packed sequence length fed to the model."},
    )

    train_tokenized_cache: Optional[str] = field(
        default=None,
        metadata={"help": "Directory to cache tokenized training dataset (Arrow format)."},
    )

    eval_tokenized_cache: Optional[str] = field(
        default=None,
        metadata={"help": "Directory to cache tokenized eval dataset (Arrow format)."},
    )

    # -- Eval --
    eval_holdout_size: int = field(
        default=0,
        metadata={"help": "Number of examples held out for evaluation (0 = no eval)."},
    )

    eval_dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a separate JSONL / Arrow eval dataset."},
    )

    num_proc: int = field(
        default=0,
        metadata={"help": "Number of processes for dataset map operations (0 = use cpu_count up to 8)."},
    )


# =============================================================================
# Packed collator (padding-free, FlashAttention varlen compatible)
# =============================================================================

class GroupingCollator:
    """Padding-free packed collator for causal LM training.

    Packs multiple examples into a single flat sequence of length <= max_seq_len,
    emitting cu_seq_lens and position_ids for flash_attn_varlen_func.
    Examples that would exceed max_seq_len are skipped; leftover tokens are
    handled by shuffling across batches.
    """

    def __init__(self, max_seq_len: int):
        self.max_seq_len = max_seq_len

    def __call__(self, examples: list) -> dict:
        flat_input_ids: list = []
        flat_labels: list = []
        flat_pos: list = []
        cu_seq_lens = [0]
        max_len = 0

        for ex in examples:
            ids = ex["input_ids"] if isinstance(ex["input_ids"], list) else ex["input_ids"].tolist()
            if not ids:
                continue
            if len(flat_input_ids) + len(ids) > self.max_seq_len:
                continue

            # Mask question tokens; only compute loss on answer tokens.
            # prefix_len == 0 means no masking (plain text mode).
            prefix_len = int(ex.get("prefix_len", 0))

            flat_input_ids.extend(ids)
            for i, tok_id in enumerate(ids):
                flat_labels.append(-100 if i < prefix_len else tok_id)
            flat_pos.extend(range(len(ids)))

            cu_seq_lens.append(cu_seq_lens[-1] + len(ids))
            max_len = max(max_len, len(ids))

        if not flat_input_ids:
            return {
                "input_ids": torch.zeros(1, 1, dtype=torch.long),
                "labels": torch.full((1, 1), -100, dtype=torch.long),
            }

        return {
            "input_ids": torch.tensor([flat_input_ids], dtype=torch.long),
            "labels": torch.tensor([flat_labels], dtype=torch.long),
            "position_ids": torch.tensor([flat_pos], dtype=torch.long),
            "cu_seq_lens_q": torch.tensor(cu_seq_lens, dtype=torch.int32),
            "cu_seq_lens_k": torch.tensor(cu_seq_lens, dtype=torch.int32),
            "max_length_q": max_len,
            "max_length_k": max_len,
        }


# =============================================================================
# Dataset preparation
# =============================================================================

def _tokenize_raw(raw_dataset, tokenizer, data_args: PretrainArguments, num_proc: int):
    """Tokenize raw examples into per-document token IDs with EOS appended.

    When using question+answer columns, also stores prefix_len (number of
    question+separator tokens) so the collator can mask them from the loss.
    """

    if data_args.text_column:
        # Plain text mode: no question masking.
        def tokenize_fn(examples):
            tokenized = tokenizer(
                examples[data_args.text_column],
                add_special_tokens=False,
                truncation=False,
            )
            return {
                "input_ids": [ids + [tokenizer.eos_token_id] for ids in tokenized["input_ids"]],
                "prefix_len": [0] * len(tokenized["input_ids"]),
            }
    else:
        # Question + answer mode: mask question tokens from the loss.
        sep = data_args.question_answer_sep

        def tokenize_fn(examples):
            questions = examples[data_args.question_column]
            answers = examples[data_args.answer_column]
            prefixes = [f"{q}{sep}" for q in questions]
            fulls = [f"{q}{sep}{a}" for q, a in zip(questions, answers)]

            prefix_tok = tokenizer(prefixes, add_special_tokens=False, truncation=False)
            full_tok = tokenizer(fulls, add_special_tokens=False, truncation=False)

            input_ids = [ids + [tokenizer.eos_token_id] for ids in full_tok["input_ids"]]
            prefix_lens = [len(p) for p in prefix_tok["input_ids"]]
            return {"input_ids": input_ids, "prefix_len": prefix_lens}

    return raw_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=raw_dataset.column_names,
        desc="Tokenizing",
        num_proc=num_proc or None,
    )


def _load_raw(data_args: PretrainArguments):
    """Load the raw (untokenized) dataset."""
    if data_args.dataset_path:
        # Try load_from_disk first (Arrow format), fall back to JSONL
        if os.path.isdir(data_args.dataset_path):
            try:
                ds = load_from_disk(data_args.dataset_path)
                logger.info("Loaded Arrow dataset from %s: %d examples", data_args.dataset_path, len(ds))
                return ds
            except Exception:
                pass
        ds = load_dataset("json", data_files=data_args.dataset_path, split="train")
        logger.info("Loaded JSONL dataset from %s: %d examples", data_args.dataset_path, len(ds))
        return ds

    if data_args.dataset_name:
        kwargs = {}
        if data_args.dataset_config:
            kwargs["name"] = data_args.dataset_config
        ds = load_dataset(data_args.dataset_name, split=data_args.dataset_split, **kwargs)
        logger.info("Loaded HF dataset '%s': %d examples", data_args.dataset_name, len(ds))
        return ds

    raise ValueError("Must specify either --dataset_path or --dataset_name.")


def prepare_datasets(data_args: PretrainArguments, tokenizer):
    """Load, (optionally cache-)tokenize, and split into train / eval."""
    num_proc = data_args.num_proc or min(os.cpu_count() or 1, 8)

    # ---- Training set ----
    if data_args.train_tokenized_cache and os.path.exists(data_args.train_tokenized_cache):
        logger.info("Loading tokenized train cache: %s", data_args.train_tokenized_cache)
        train_tok = load_from_disk(data_args.train_tokenized_cache)
        raw = None
    else:
        raw = _load_raw(data_args)
        train_tok = _tokenize_raw(raw, tokenizer, data_args, num_proc)
        if data_args.train_tokenized_cache:
            logger.info("Saving tokenized train cache: %s", data_args.train_tokenized_cache)
            train_tok.save_to_disk(data_args.train_tokenized_cache)

    # ---- Eval set ----
    eval_tok = None

    if data_args.eval_tokenized_cache and os.path.exists(data_args.eval_tokenized_cache):
        logger.info("Loading tokenized eval cache: %s", data_args.eval_tokenized_cache)
        eval_tok = load_from_disk(data_args.eval_tokenized_cache)

    elif data_args.eval_dataset_path:
        # Explicit eval file
        eval_data_args = PretrainArguments.__new__(PretrainArguments)
        eval_data_args.__dict__.update(data_args.__dict__)
        eval_data_args.dataset_path = data_args.eval_dataset_path
        eval_data_args.dataset_name = None
        raw_eval = _load_raw(eval_data_args)
        eval_tok = _tokenize_raw(raw_eval, tokenizer, data_args, num_proc)
        if data_args.eval_tokenized_cache:
            eval_tok.save_to_disk(data_args.eval_tokenized_cache)

    elif data_args.eval_holdout_size > 0:
        split = train_tok.train_test_split(test_size=data_args.eval_holdout_size, seed=42)
        train_tok, eval_tok = split["train"], split["test"]
        logger.info(
            "Carved eval holdout: train=%d  eval=%d", len(train_tok), len(eval_tok)
        )

    logger.info(
        "Datasets ready — train: %d documents  eval: %s",
        len(train_tok),
        str(len(eval_tok)) if eval_tok is not None else "none",
    )
    return train_tok, eval_tok


# =============================================================================
# Main
# =============================================================================

def main():
    parser = HfArgumentParser((PretrainArguments, TrainingArguments))
    pretrain_args, training_args = parser.parse_args_into_dataclasses()

    os.makedirs(training_args.output_dir, exist_ok=True)
    set_seed(training_args.seed)

    # -------------------------------------------------------------------------
    # W&B
    # -------------------------------------------------------------------------
    project = getattr(training_args, "project_name", None) or "posttraining"
    if "WANDB_PROJECT" not in os.environ:
        os.environ["WANDB_PROJECT"] = project
    os.environ["WANDB_DIR"] = training_args.output_dir
    if getattr(training_args, "run_name", None):
        os.environ["WANDB_NAME"] = training_args.run_name

    # -------------------------------------------------------------------------
    # Tokenizer
    # -------------------------------------------------------------------------
    tok_path = pretrain_args.tokenizer_name_or_path or pretrain_args.model_name_or_path
    logger.info("Loading tokenizer from: %s", tok_path)
    tokenizer = AutoTokenizer.from_pretrained(tok_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # -------------------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------------------
    train_dataset, eval_dataset = prepare_datasets(pretrain_args, tokenizer)

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    logger.info("Loading model: %s (from_pretrained=%s)", pretrain_args.model_name_or_path, pretrain_args.from_pretrained)

    attn_impl = "flash_attention_2"
    if pretrain_args.from_pretrained:
        model = AutoModelForCausalLM.from_pretrained(
            pretrain_args.model_name_or_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
        )
    else:
        config = AutoConfig.from_pretrained(pretrain_args.model_name_or_path)
        if pretrain_args.num_hidden_layers > 0:
            config.num_hidden_layers = pretrain_args.num_hidden_layers
        config._attn_implementation = attn_impl
        model = AutoModelForCausalLM.from_config(config)

    model.resize_token_embeddings(len(tokenizer))

    # FSDP doesn't support 0-D scalar parameters; unsqueeze them.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() == 0:
                param.data = param.data.unsqueeze(0)
                logger.info("Unsqueezed scalar param for FSDP: %s", name)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model params: %.1fM", n_params / 1e6)

    # -------------------------------------------------------------------------
    # Collator
    # -------------------------------------------------------------------------
    collator = GroupingCollator(max_seq_len=pretrain_args.max_seq_length)

    # -------------------------------------------------------------------------
    # Eval strategy
    # -------------------------------------------------------------------------
    if eval_dataset is not None and str(training_args.eval_strategy) == "no":
        training_args.eval_strategy = "steps"
        logger.info("eval_dataset present but eval_strategy='no'; overriding to 'steps'")

    # -------------------------------------------------------------------------
    # Trainer
    # -------------------------------------------------------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )

    # -------------------------------------------------------------------------
    # Train
    # -------------------------------------------------------------------------
    if training_args.do_train:
        resume_ckpt = training_args.resume_from_checkpoint
        logger.info(
            "Starting training%s",
            f" (resuming from {resume_ckpt})" if resume_ckpt else "...",
        )
        train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_model()

    # -------------------------------------------------------------------------
    # Evaluate
    # -------------------------------------------------------------------------
    if training_args.do_eval and eval_dataset is not None:
        logger.info("Running evaluation...")
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)

    # -------------------------------------------------------------------------
    # Log all config values for reproducibility
    # -------------------------------------------------------------------------
    from dataclasses import fields as dc_fields
    for label, args_obj in [("Pretrain", pretrain_args)]:
        vals = " | ".join(f"{f.name}={getattr(args_obj, f.name)}" for f in dc_fields(args_obj))
        logger.info("[%s] %s", label, vals)
    logger.info(
        "[Training] lr=%s bs=%d grad_acc=%d epochs=%s warmup=%s wd=%s seed=%d max_steps=%d",
        training_args.learning_rate,
        training_args.per_device_train_batch_size,
        training_args.gradient_accumulation_steps,
        training_args.num_train_epochs,
        training_args.warmup_steps,
        training_args.weight_decay,
        training_args.seed,
        training_args.max_steps,
    )

    try:
        import wandb  # type: ignore
    except Exception as e:
        logger.warning("W&B not available; skipping wandb.finish(). (%s)", e)
    else:
        if wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
