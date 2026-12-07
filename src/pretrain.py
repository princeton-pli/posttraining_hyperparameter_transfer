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
from modeling_llama_nov20 import CompletePLMHead, ScaledLlamaForCausalLM, ScaledLinear

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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


class TextPackingCollator:
    """Varlen-packed collator for plain-text causal-LM pretraining.

    Packs documents into a single flat sequence and emits cu_seq_lens /
    position_ids / max_length so FlashAttention's varlen kernel treats each
    document as an independent segment: no attention across document
    boundaries, and position_ids reset to 0 at each document. Mirrors
    GroupingCollator's output, but with text-appropriate packing instead of
    question masking.

    - Documents longer than ``max_seq_len`` are split into ``max_seq_len``
      segments (the model's attention window), so no single segment exceeds
      ``max_seq_len`` — this keeps the per-segment O(L^2) attention bounded and,
      unlike GroupingCollator's whole-document skip, never drops a long document
      outright.
    - ``max_blocks`` caps the total tokens per micro-batch at
      ``max_blocks * max_seq_len``, bounding the LM-head / cross-entropy memory
      (FineWeb doc lengths are heavy-tailed). Overflow is dropped and reappears
      via shuffling across batches.
    - The first token of every segment is labelled -100: combined with the
      model's global next-token shift, this drops the cross-segment prediction
      (last token of one doc predicting the first of the next). Loss is computed
      on every other token.
    """

    def __init__(self, max_seq_len: int, max_blocks: int | None = None):
        self.max_seq_len = max_seq_len
        self.max_blocks = max_blocks if (max_blocks is None or max_blocks > 0) else None

    def __call__(self, examples: list) -> dict:
        msl = self.max_seq_len
        max_total = self.max_blocks * msl if self.max_blocks is not None else None

        flat_input_ids: list = []
        flat_labels: list = []
        flat_pos: list = []
        cu_seq_lens = [0]
        max_len = 0

        full = False
        for ex in examples:
            if full:
                break
            ids = ex["input_ids"] if isinstance(ex["input_ids"], list) else ex["input_ids"].tolist()
            if not ids:
                continue
            # Split long docs into <= max_seq_len varlen segments.
            for start in range(0, len(ids), msl):
                seg = ids[start : start + msl]
                if not seg:
                    continue
                if max_total is not None and len(flat_input_ids) + len(seg) > max_total:
                    full = True
                    break

                flat_input_ids.extend(seg)
                # No prediction across the segment boundary: mask the first token.
                flat_labels.append(-100)
                flat_labels.extend(seg[1:])
                flat_pos.extend(range(len(seg)))
                cu_seq_lens.append(len(flat_input_ids))
                max_len = max(max_len, len(seg))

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


def is_text_mode(data_args) -> bool:
    """Plain-text (FineWeb-style) pretraining vs. graph question/answer."""
    return str(getattr(data_args, "data_mode", "graph")) == "text" or bool(data_args.text_column)


# =============================================================================
# CompleteP optimizer grouping
# =============================================================================

def build_completep_adamw_param_groups(
    model,
    lr_base: float,
    wd_base: float,
    eps_base: float,
    unembedding_weight_decay: float | None = None,
):
    cfg = model.config

    d = float(cfg.hidden_size)
    d0 = float(getattr(cfg, "base_hidden_size", cfg.hidden_size))
    L = float(cfg.num_hidden_layers)
    alpha = float(getattr(cfg, "depth_alpha", 1.0))

    residual_depth_lr = L ** (alpha - 1.0)
    residual_depth_eps = L ** (-alpha)
    residual_eps = eps_base * (d0 / d) * residual_depth_eps
    firstlast_eps = eps_base * (d0 / d)
    if unembedding_weight_decay is None:
        unembedding_weight_decay = wd_base

    groups = []
    seen = set()

    def add_group(param, *, lr, wd, eps, group_name):
        if param is None or not param.requires_grad:
            return
        pid = id(param)
        if pid in seen:
            return
        seen.add(pid)
        groups.append(
            {
                "params": [param],
                "lr": float(lr),
                "weight_decay": float(wd),
                "eps": float(eps),
                "group_name": str(group_name),
            }
        )

    for module_name, module in model.named_modules():
        if isinstance(module, ScaledLinear):
            if module.role == "hidden_matrix":
                fan_in = float(module.fan_in)
                base_fan_in = float(module.base_fan_in)
                width_multiplier = fan_in / base_fan_in

                add_group(
                    module.linear.weight,
                    lr=lr_base * (width_multiplier ** -1.0) * residual_depth_lr,
                    wd=wd_base * width_multiplier,
                    eps=eps_base * (width_multiplier ** -1.0) * residual_depth_eps,
                    group_name=f"hidden_matrix:{module_name}.linear.weight",
                )
                add_group(
                    getattr(module, "bias", None),
                    lr=lr_base * residual_depth_lr,
                    wd=0.0,
                    eps=residual_eps,
                    group_name=f"hidden_bias:{module_name}.bias",
                )
            else:
                raise RuntimeError(
                    f"Unhandled ScaledLinear role {module.role!r} at {module_name}. "
                    "Assign it an explicit CompleteP optimizer role."
                )
        elif isinstance(module, CompletePLMHead):
            add_group(
                module.weight,
                lr=lr_base,
                wd=unembedding_weight_decay,
                eps=firstlast_eps,
                group_name=f"unembedding:{module_name}.weight",
            )
            add_group(
                module.bias,
                lr=lr_base,
                wd=0.0,
                eps=firstlast_eps,
                group_name=f"unembedding_bias:{module_name}.bias",
            )

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue

        is_block_norm = ".layers." in name and name.endswith("layernorm.weight")
        is_final_norm = name == "model.norm.weight" or name.endswith(".model.norm.weight")
        is_embedding = name == "model.embed_tokens.weight" or name.endswith(".embed_tokens.weight")
        is_bias_or_vector = param.ndim <= 1 or name.endswith(".bias")

        if is_block_norm:
            add_group(
                param,
                lr=lr_base * residual_depth_lr,
                wd=0.0,
                eps=residual_eps,
                group_name=f"block_rmsnorm:{name}",
            )
        elif is_final_norm:
            add_group(
                param,
                lr=lr_base,
                wd=0.0,
                eps=firstlast_eps,
                group_name=f"final_rmsnorm:{name}",
            )
        elif is_embedding:
            add_group(
                param,
                lr=lr_base,
                wd=0.0,
                eps=firstlast_eps,
                group_name=f"embedding:{name}",
            )
        elif is_bias_or_vector:
            add_group(
                param,
                lr=lr_base * residual_depth_lr,
                wd=0.0,
                eps=residual_eps,
                group_name=f"vector_or_bias:{name}",
            )
        else:
            raise RuntimeError(
                f"Unhandled trainable matrix parameter in CompleteP mode: {name}. "
                "Assign it an explicit role instead of using a silent fallback."
            )

    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert seen == trainable_ids, (
        f"Parameter grouping mismatch: grouped={len(seen)} trainable={len(trainable_ids)} "
        f"missing={len(trainable_ids - seen)} extra={len(seen - trainable_ids)}"
    )

    return groups


class CompletePTrainer(Trainer):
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

        # Optional: alignment-exponent parametrization (src/practical/alignment_lr.py). Set by main() of
        # pretrain.py / finetune.py from --alignment_spec; without it the groups are plain CompleteP.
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


def configure_custom_llama_config(config, model_args: ModelArguments):
    # proper_scaling=None means "not explicitly set"; default to False from scratch.
    config.proper_scaling = (
        False if model_args.proper_scaling is None else bool(model_args.proper_scaling)
    )
    config.depth_alpha = float(model_args.depth_alpha)
    config.base_num_hidden_layers = int(model_args.base_num_hidden_layers)
    config.base_hidden_size = int(model_args.base_hidden_size)

    if int(model_args.set_num_hidden_layers) > 0:
        config.num_hidden_layers = int(model_args.set_num_hidden_layers)
    if int(model_args.set_num_attention_heads) > 0:
        config.num_attention_heads = int(model_args.set_num_attention_heads)
    if int(model_args.set_hidden_size) > 0:
        config.hidden_size = int(model_args.set_hidden_size)

    # The template config (Llama-3.2-1B) hard-codes intermediate_size=8192. Derive the
    # MLP width from the *actual* hidden size so it scales with width; otherwise every
    # width gets the same 8192-wide MLP and width-transfer experiments are not what
    # they claim to be.
    mlp_ratio = float(getattr(model_args, "mlp_ratio", 4.0))
    if int(getattr(model_args, "set_intermediate_size", -1)) > 0:
        config.intermediate_size = int(model_args.set_intermediate_size)
    else:
        config.intermediate_size = int(round(mlp_ratio * config.hidden_size))

    if config.proper_scaling:
        config.beta0 = 1.0
        config.tie_word_embeddings = False
        config.attention_scale_exp = 1.0
        # Base MLP width for down_proj fan-in scaling: same ratio applied to the base
        # hidden size, unless given explicitly.
        config.base_intermediate_size = int(
            getattr(model_args, "base_intermediate_size", None)
            or round(mlp_ratio * config.base_hidden_size)
        )
        config.output_mult = float(getattr(model_args, "output_mult", 1.0))
    return config


def get_lm_head_weight_and_bias(lm_head):
    weight = lm_head.weight if hasattr(lm_head, "weight") else lm_head.linear.weight
    bias = getattr(lm_head, "bias", None)
    if bias is None and hasattr(lm_head, "linear"):
        bias = lm_head.linear.bias
    return weight, bias


def convert_lm_head_to_completep(model):
    if isinstance(model.lm_head, CompletePLMHead):
        return

    old_lm_head = model.lm_head
    old_weight, old_bias = get_lm_head_weight_and_bias(old_lm_head)
    new_lm_head = CompletePLMHead(
        model.config.hidden_size,
        model.config.vocab_size,
        bias=old_bias is not None,
        config=model.config,
    ).to(device=old_weight.device, dtype=old_weight.dtype)

    with torch.no_grad():
        rows_to_copy = min(old_weight.shape[0], new_lm_head.weight.shape[0])
        new_lm_head.weight[:rows_to_copy].copy_(old_weight[:rows_to_copy])
        if old_bias is not None and new_lm_head.bias is not None:
            bias_rows_to_copy = min(old_bias.shape[0], new_lm_head.bias.shape[0])
            new_lm_head.bias[:bias_rows_to_copy].copy_(old_bias[:bias_rows_to_copy])

    model.lm_head = new_lm_head


# =============================================================================
# Dataset preparation
# =============================================================================

def _tokenize_text(raw_dataset, tokenizer, data_args: TrainingArguments, num_proc: int):
    """Tokenize plain-text documents (text mode, e.g. FineWeb-Edu).

    One row per document, EOS appended. No prefix masking — TextPackingCollator
    concatenates rows and re-splits into fixed blocks, so chunking long docs here
    is unnecessary.
    """
    text_column = data_args.text_column or "text"
    eos_id = tokenizer.eos_token_id

    def tokenize_fn(examples):
        tokenized = tokenizer(
            examples[text_column],
            add_special_tokens=False,
            truncation=False,
        )
        return {"input_ids": [ids + [eos_id] for ids in tokenized["input_ids"]]}

    return raw_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=raw_dataset.column_names,
        desc="Tokenizing (text)",
        num_proc=num_proc or None,
    )


def _tokenize_qa(raw_dataset, tokenizer, data_args: TrainingArguments, num_proc: int):
    """Tokenize question + (optional steps) + answer examples (graph mode).

    Stores prefix_len (question+separator token count) so GroupingCollator masks
    the question from the loss. When steps_column is set, the completion is
    `<step1><sep>...<sep><answer>`, so NTP loss covers both steps and the answer.
    """
    sep = data_args.question_answer_sep
    steps_col = data_args.steps_column

    def tokenize_fn(examples):
        questions = examples[data_args.question_column]
        answers = examples[data_args.answer_column]
        if steps_col:
            steps_list = examples[steps_col]
            completions = [
                sep.join(list(steps) + [a]) for steps, a in zip(steps_list, answers)
            ]
        else:
            completions = list(answers)

        prefixes = [f"{q}{sep}" for q in questions]
        fulls = [f"{p}{c}" for p, c in zip(prefixes, completions)]

        prefix_tok = tokenizer(prefixes, add_special_tokens=False, truncation=False)
        full_tok = tokenizer(fulls, add_special_tokens=False, truncation=False)

        input_ids = [ids + [tokenizer.eos_token_id] for ids in full_tok["input_ids"]]
        prefix_lens = [len(p) for p in prefix_tok["input_ids"]]
        return {"input_ids": input_ids, "prefix_len": prefix_lens}

    return raw_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=raw_dataset.column_names,
        desc="Tokenizing (qa)",
        num_proc=num_proc or None,
    )


def _tokenize_raw(raw_dataset, tokenizer, data_args: TrainingArguments, num_proc: int):
    """Dispatch tokenization to the text or question/answer code path."""
    if is_text_mode(data_args):
        return _tokenize_text(raw_dataset, tokenizer, data_args, num_proc)
    return _tokenize_qa(raw_dataset, tokenizer, data_args, num_proc)


def _load_raw(data_args: TrainingArguments):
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


def prepare_datasets(data_args: TrainingArguments, tokenizer):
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
        eval_data_args = TrainingArguments.__new__(TrainingArguments)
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
    parser = HfArgumentParser((ModelArguments, TrainingArguments))
    model_args, training_args = parser.parse_args_into_dataclasses()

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
    tok_path = training_args.tokenizer_name_or_path or training_args.model_name_or_path
    logger.info("Loading tokenizer from: %s", tok_path)
    tokenizer = AutoTokenizer.from_pretrained(tok_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # -------------------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------------------
    train_dataset, eval_dataset = prepare_datasets(training_args, tokenizer)

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    logger.info("Loading model: %s (from_pretrained=%s)", training_args.model_name_or_path, training_args.from_pretrained)

    use_custom_model = ("llama" == training_args.model_name_or_path.lower() or model_args.proper_scaling)
    attn_impl = "flash_attention_2"
    if use_custom_model:
        logger.info("Detected llama model — using custom LlamaForCausalLM from modeling_llama.py")

    if training_args.from_pretrained:
        model_cls = ScaledLlamaForCausalLM if use_custom_model else AutoModelForCausalLM
        if use_custom_model:
            config = AutoConfig.from_pretrained(training_args.model_name_or_path)
            config._attn_implementation = attn_impl
            # Don't use custom configs if from pretrained.
            # configure_custom_llama_config(config, model_args)
            model = model_cls.from_pretrained(
                training_args.model_name_or_path,
                config=config,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_impl,
            )
            if bool(getattr(model.config, "proper_scaling", False)):
                convert_lm_head_to_completep(model)
        else:
            model = model_cls.from_pretrained(
                training_args.model_name_or_path,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_impl,
            )
        model.config._attn_implementation = attn_impl
        config = model.config
    else:
        config_name = model_args.template_config if use_custom_model else training_args.model_name_or_path
        config = AutoConfig.from_pretrained(config_name)
        if training_args.num_hidden_layers > 0:
            config.num_hidden_layers = training_args.num_hidden_layers
        config._attn_implementation = attn_impl
        if use_custom_model:
            configure_custom_llama_config(config, model_args)
            model = ScaledLlamaForCausalLM(config)
        else:
            model = AutoModelForCausalLM.from_config(config)

    # if use_custom_model and bool(getattr(model.config, "proper_scaling", False)):
    if use_custom_model:
        model.config.tie_word_embeddings = False
    model.resize_token_embeddings(len(tokenizer))

    if use_custom_model and bool(getattr(model.config, "proper_scaling", False)):
        assert model.config.tie_word_embeddings is False
        assert isinstance(model.lm_head, CompletePLMHead)
        expected_scale = float(getattr(model.config, "output_mult", 1.0)) * (
            model.config.base_hidden_size / model.config.hidden_size
        )
        assert abs(model.lm_head.forward_scale - expected_scale) < 1e-12
        assert model.lm_head.weight is not model.model.embed_tokens.weight
        assert model.model.embed_tokens.num_embeddings == len(tokenizer)
        assert model.lm_head.out_features == len(tokenizer)

    # Optional alignment-exponent parametrization (src/practical/alignment_lr.py). A standalone spec also
    # sets the logit scale of a from-scratch model through the unembedding init; a loaded checkpoint keeps
    # its weights. The spec is recorded in the config so SFT / GRPO cannot drop it silently.
    alignment_spec = None
    if model_args.alignment_spec or bool(getattr(model.config, "alignment_standalone", False)):
        if not (use_custom_model and bool(getattr(model.config, "proper_scaling", False))):
            raise ValueError("--alignment_spec needs the scaled model class (proper_scaling True).")
        from practical.alignment_lr import init_unembedding, mark_config, resolve_spec

        alignment_spec = resolve_spec(model_args.alignment_spec, model.config)
        if alignment_spec is not None:
            if not training_args.from_pretrained:
                factor = init_unembedding(model, alignment_spec)
                logger.info("Alignment spec %r: unembedding init x %.4f", alignment_spec.name, factor)
            mark_config(model.config, alignment_spec)

    # FSDP doesn't support 0-D scalar parameters; unsqueeze them.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() == 0:
                param.data = param.data.unsqueeze(0)
                logger.info("Unsqueezed scalar param for FSDP: %s", name)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model params: %.1fM", n_params / 1e6)

    # -------------------------------------------------------------------------
    # Collator (text mode packs/blocks plain text; graph mode masks the question)
    # -------------------------------------------------------------------------
    if is_text_mode(training_args):
        logger.info(
            "Data mode: text — using TextPackingCollator (varlen, per-document "
            "segments, max_pack_blocks=%s)", training_args.max_pack_blocks,
        )
        collator = TextPackingCollator(
            max_seq_len=training_args.max_seq_length,
            max_blocks=training_args.max_pack_blocks,
        )
    else:
        logger.info("Data mode: graph — using GroupingCollator (question masked from loss)")
        collator = GroupingCollator(max_seq_len=training_args.max_seq_length)

    # -------------------------------------------------------------------------
    # Eval strategy
    # -------------------------------------------------------------------------
    if eval_dataset is not None and str(training_args.eval_strategy) == "no":
        training_args.eval_strategy = "steps"
        logger.info("eval_dataset present but eval_strategy='no'; overriding to 'steps'")

    # -------------------------------------------------------------------------
    # Trainer
    # -------------------------------------------------------------------------
    use_completep = use_custom_model and bool(getattr(model.config, "proper_scaling", False))
    trainer_cls = CompletePTrainer if use_completep else Trainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )
    if alignment_spec is not None:
        trainer.alignment_spec = alignment_spec
        logger.info("Alignment parametrization: spec %r (standalone=%s) from %s", alignment_spec.name,
                    alignment_spec.standalone, model_args.alignment_spec)
    if model_args.snapshot_steps:
        from practical.snapshots import SnapshotCallback

        trainer.add_callback(SnapshotCallback(model_args.snapshot_steps, training_args.output_dir))

    # FSDP (used for the 3B pli-c runs: the fp32 master weights + AdamW state of a 3.6B model, ~72 GB
    # with DDP's gradient buckets, do not fit one 80 GB H100). Accelerate's bf16 policy would also
    # reduce-scatter gradients and hold buffers in bf16; keep bf16 compute (param_dtype) but reduce
    # gradients and keep buffers in fp32, which matches the DDP runs (fp32 grads, fp32 all-reduce) up
    # to summation order. Gradients accumulate in fp32 under no_sync (keep_low_precision_grads=False).
    if getattr(trainer, "is_fsdp_enabled", False):
        fsdp_plugin = trainer.accelerator.state.fsdp_plugin
        if getattr(fsdp_plugin, "fsdp_version", 1) == 1 and training_args.bf16:
            from torch.distributed.fsdp import MixedPrecision

            fsdp_plugin.mixed_precision_policy = MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.float32,
                cast_forward_inputs=True,
            )
        logger.info(
            "FSDP enabled: sharding=%s state_dict_type=%s mixed_precision=%s",
            getattr(fsdp_plugin, "sharding_strategy", None),
            getattr(fsdp_plugin, "state_dict_type", None),
            fsdp_plugin.mixed_precision_policy,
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
        if torch.cuda.is_available():
            logger.info("Peak GPU memory on this rank: allocated %.1f GiB, reserved %.1f GiB",
                        torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30)
        if getattr(trainer, "is_fsdp_enabled", False):
            logger.info("FSDP root module mixed_precision after training: %s",
                        getattr(trainer.model_wrapped, "mixed_precision", None))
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
    # End-of-run config summary (logged once, on the main process)
    # -------------------------------------------------------------------------
    if trainer.is_world_process_zero():
        cfg = model.config
        dataset_src = training_args.dataset_path or training_args.dataset_name or "(none)"
        eval_src = (
            training_args.eval_dataset_path
            or (f"holdout={training_args.eval_holdout_size}" if training_args.eval_holdout_size else "(none)")
        )

        summary_lines = [
            "========================= Run summary =========================",
            f"  run_name          : {training_args.run_name}",
            f"  output_dir        : {training_args.output_dir}",
            f"  model             : {training_args.model_name_or_path} "
            f"(from_pretrained={training_args.from_pretrained}, custom_scaling={use_custom_model})",
            f"  architecture      : hidden={cfg.hidden_size} layers={cfg.num_hidden_layers} "
            f"heads={cfg.num_attention_heads} kv_heads={getattr(cfg, 'num_key_value_heads', cfg.num_attention_heads)} "
            f"intermediate={cfg.intermediate_size} vocab={cfg.vocab_size}",
            f"  params            : {n_params/1e6:.1f}M",
        ]
        if use_custom_model:
            summary_lines.append(
                f"  completep         : proper_scaling={getattr(cfg, 'proper_scaling', False)} "
                f"base_hidden={getattr(cfg, 'base_hidden_size', '-')} "
                f"base_layers={getattr(cfg, 'base_num_hidden_layers', '-')} "
                f"base_intermediate={getattr(cfg, 'base_intermediate_size', '-')} "
                f"depth_alpha={getattr(cfg, 'depth_alpha', '-')} "
                f"output_mult={getattr(cfg, 'output_mult', '-')}"
            )
        summary_lines.extend([
            f"  dataset           : {dataset_src}  eval={eval_src}  "
            f"data_mode={'text' if is_text_mode(training_args) else 'graph'}",
            f"  train/eval sizes  : train={len(train_dataset)} "
            f"eval={len(eval_dataset) if eval_dataset is not None else 0}",
            f"  seq / batch       : max_seq_length={training_args.max_seq_length} "
            f"per_device_bs={training_args.per_device_train_batch_size} "
            f"grad_acc={training_args.gradient_accumulation_steps} "
            f"world_size={training_args.world_size}",
            f"  optim             : lr={training_args.learning_rate} wd={training_args.weight_decay} "
            f"warmup={training_args.warmup_steps} scheduler={training_args.lr_scheduler_type} "
            f"max_steps={training_args.max_steps} epochs={training_args.num_train_epochs}",
            f"  misc              : seed={training_args.seed} bf16={training_args.bf16} "
            f"grad_ckpt={training_args.gradient_checkpointing}",
            "===============================================================",
        ])
        logger.info("\n".join(summary_lines))

    try:
        import wandb  # type: ignore
    except Exception as e:
        logger.warning("W&B not available; skipping wandb.finish(). (%s)", e)
    else:
        if wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
