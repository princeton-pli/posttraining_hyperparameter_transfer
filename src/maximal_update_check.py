#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.masking_utils import create_causal_mask
from transformers.models.llama.configuration_llama import LlamaConfig

from components.arguments import TrainingArguments as PretrainTrainingArguments
from modeling_llama import LlamaForCausalLM
from pretrain import _load_raw, _tokenize_raw, build_completep_adamw_param_groups


THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "maximal_update_checks"
DEFAULT_CHECKPOINT_DIR = DEFAULT_OUTPUTS_DIR / "maximal_update_checks"
RUN_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S_%f"


BROAD_FAMILY_MAP = {
    "attn_q": "attention_qkv_o",
    "attn_k": "attention_qkv_o",
    "attn_v": "attention_qkv_o",
    "attn_o": "attention_qkv_o",
    "mlp_gate": "mlp_gate_up_down",
    "mlp_up": "mlp_gate_up_down",
    "mlp_down": "mlp_gate_up_down",
    "block_rmsnorm_attn": "block_rmsnorm",
    "block_rmsnorm_mlp": "block_rmsnorm",
    "attn_q_bias": "hidden_bias",
    "attn_k_bias": "hidden_bias",
    "attn_v_bias": "hidden_bias",
    "attn_o_bias": "hidden_bias",
    "mlp_gate_bias": "hidden_bias",
    "mlp_up_bias": "hidden_bias",
    "mlp_down_bias": "hidden_bias",
    "embedding": "embedding",
    "final_norm": "final_norm",
    "lm_head": "lm_head",
}

RESIDUAL_BROAD_FAMILIES = {
    "attention_qkv_o",
    "mlp_gate_up_down",
    "block_rmsnorm",
    "hidden_bias",
}
NONRESIDUAL_BROAD_FAMILIES = {"embedding", "final_norm", "lm_head"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Maximal-update coordinate checks driven by src/modeling_llama.py and src/pretrain.py."
    )
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=128)
    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--mlp-ratio", type=int, default=4)
    parser.add_argument("--width-heads", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--base-hidden-size", type=int, default=64)
    parser.add_argument("--base-num-hidden-layers", type=int, default=4)
    parser.add_argument("--fixed-depth", type=int, default=None)
    parser.add_argument("--fixed-num-attention-heads", type=int, default=None)
    parser.add_argument("--lr-base", type=float, default=1e-3)
    parser.add_argument("--wd-base", type=float, default=0.1)
    parser.add_argument(
        "--adam-eps-base",
        type=float,
        default=1e-12,
        help="Base AdamW epsilon used before CompleteP group scaling. Use 1e-12 or 1e-16 for coordinate checks.",
    )
    parser.add_argument(
        "--aggregate-step",
        type=int,
        default=0,
        help="If nonnegative, aggregate and fit slopes using only this step. Use 0 for initialization coordinate checks; use -1 to aggregate all steps.",
    )
    parser.add_argument("--depth-alpha", type=float, default=1.0)
    parser.add_argument("--proper-scaling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--attention-bias", action="store_true")
    parser.add_argument("--mlp-bias", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Base directory/name for coordinate-check CSV outputs and plots. A timestamp suffix is appended for each run.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory for downloaded datasets and dataset caches.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Base directory/name for downloaded model/tokenizer checkpoints and other checkpoint-like artifacts. A timestamp suffix is appended for each run.",
    )

    # Optional pretrain-style data path.
    parser.add_argument("--model-name-or-path", default="")
    parser.add_argument("--tokenizer-name-or-path", default=None)
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--text-column", default=None)
    parser.add_argument("--question-column", default="question")
    parser.add_argument("--answer-column", default="answer")
    parser.add_argument("--question-answer-sep", default="\n")
    parser.add_argument("--train-tokenized-cache", default=None)
    parser.add_argument("--eval-tokenized-cache", default=None)
    parser.add_argument("--eval-dataset-path", default=None)
    parser.add_argument("--eval-holdout-size", type=int, default=0)
    parser.add_argument("--num-proc", type=int, default=0)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")
    return torch.device(device_arg)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def has_pretrain_dataset(args) -> bool:
    return bool(args.dataset_path or args.dataset_name)


def build_pretrain_data_args(args, checkpoint_dir: Path) -> PretrainTrainingArguments:
    num_proc = args.num_proc if args.num_proc > 0 else 1
    return PretrainTrainingArguments(
        output_dir=str(checkpoint_dir / "_pretrain_data"),
        seed=args.seed,
        disable_tqdm=True,
        report_to=[],
        do_train=False,
        do_eval=False,
        save_strategy="no",
        eval_strategy="no",
        logging_strategy="no",
        remove_unused_columns=False,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr_base,
        weight_decay=args.wd_base,
        model_name_or_path=args.model_name_or_path,
        tokenizer_name_or_path=args.tokenizer_name_or_path,
        from_pretrained=False,
        dataset_path=args.dataset_path,
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        dataset_split=args.dataset_split,
        text_column=args.text_column,
        question_column=args.question_column,
        answer_column=args.answer_column,
        question_answer_sep=args.question_answer_sep,
        max_seq_length=args.seq_len,
        train_tokenized_cache=args.train_tokenized_cache,
        eval_tokenized_cache=args.eval_tokenized_cache,
        eval_holdout_size=args.eval_holdout_size,
        eval_dataset_path=args.eval_dataset_path,
        num_proc=num_proc,
    )


def ensure_local_hf_cache(data_dir: Path, checkpoint_dir: Path):
    datasets_cache = data_dir / "huggingface/datasets"
    checkpoint_cache = checkpoint_dir / "huggingface"
    hub_cache = checkpoint_cache / "hub"
    modules_cache = checkpoint_cache / "modules"
    datasets_cache.mkdir(parents=True, exist_ok=True)
    hub_cache.mkdir(parents=True, exist_ok=True)
    modules_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(checkpoint_cache)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["HF_MODULES_CACHE"] = str(modules_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(hub_cache)
    try:
        import datasets

        datasets.config.HF_HOME = str(checkpoint_cache)
        datasets.config.HF_DATASETS_CACHE = str(datasets_cache)
    except Exception:
        pass


def timestamped_run_dir(base_dir: Path, timestamp_suffix: str) -> Path:
    return base_dir.with_name(f"{base_dir.name}_{timestamp_suffix}")


def prepare_run_dirs(base_output_dir: Path, base_checkpoint_dir: Path) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime(RUN_TIMESTAMP_FORMAT)
    for counter in range(1000):
        suffix = timestamp if counter == 0 else f"{timestamp}_{counter:03d}"
        output_dir = timestamped_run_dir(base_output_dir, suffix)
        checkpoint_dir = timestamped_run_dir(base_checkpoint_dir, suffix)
        if output_dir.exists() or checkpoint_dir.exists():
            continue
        try:
            if output_dir == checkpoint_dir:
                output_dir.mkdir(parents=True, exist_ok=False)
            else:
                output_dir.mkdir(parents=True, exist_ok=False)
                checkpoint_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return output_dir, checkpoint_dir
    raise RuntimeError(
        f"Could not create unique timestamped directories for {base_output_dir} and {base_checkpoint_dir}"
    )


class SyntheticBatchSource:
    def __init__(self, *, batch_size: int, seq_len: int, vocab_size: int, seed: int):
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self.description = "synthetic_random_tokens"

    def sample(self, *, device: torch.device):
        input_ids = torch.randint(
            low=0,
            high=self.vocab_size,
            size=(self.batch_size, self.seq_len),
            generator=self.generator,
            dtype=torch.long,
        )
        attention_mask = torch.ones_like(input_ids)
        position_ids = torch.arange(self.seq_len, dtype=torch.long).unsqueeze(0).expand(self.batch_size, -1)
        labels = input_ids.clone()
        return {
            "input_ids": input_ids.to(device),
            "labels": labels.to(device),
            "attention_mask": attention_mask.to(device),
            "position_ids": position_ids.to(device),
        }

    def metadata(self) -> dict:
        return {
            "kind": self.description,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "vocab_size": self.vocab_size,
        }


class TokenizedDatasetBatchSource:
    def __init__(self, *, dataset, batch_size: int, seq_len: int, pad_token_id: int, seed: int):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.pad_token_id = int(pad_token_id)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self.valid_indices = [
            idx
            for idx, example in enumerate(dataset)
            if len(example.get("input_ids", [])) >= 2
        ]
        if not self.valid_indices:
            raise ValueError("Tokenized dataset does not contain any examples with at least 2 tokens.")
        self.description = "pretrain_tokenized_dataset"

    def _randint(self, low: int, high: int) -> int:
        return int(torch.randint(low, high, (1,), generator=self.generator).item())

    def _sample_window(self):
        best = None
        for _ in range(64):
            example = self.dataset[self.valid_indices[self._randint(0, len(self.valid_indices))]]
            input_ids = list(example["input_ids"])
            prefix_len = int(example.get("prefix_len", 0))
            if len(input_ids) < 2:
                continue
            max_start = max(0, len(input_ids) - self.seq_len)
            start = self._randint(0, max_start + 1) if max_start > 0 else 0
            window = input_ids[start : start + self.seq_len]
            effective_prefix_len = max(0, prefix_len - start)
            labels = list(window)
            for idx in range(min(effective_prefix_len, len(labels))):
                labels[idx] = -100
            if len(labels) >= 2 and any(label != -100 for label in labels[1:]):
                return window, labels
            best = (window, labels)
        if best is None:
            raise RuntimeError("Could not draw a usable token window from the tokenized dataset.")
        return best

    def sample(self, *, device: torch.device):
        input_ids = torch.full((self.batch_size, self.seq_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((self.batch_size, self.seq_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((self.batch_size, self.seq_len), dtype=torch.long)

        for batch_idx in range(self.batch_size):
            window, window_labels = self._sample_window()
            length = min(len(window), self.seq_len)
            input_ids[batch_idx, :length] = torch.tensor(window[:length], dtype=torch.long)
            labels[batch_idx, :length] = torch.tensor(window_labels[:length], dtype=torch.long)
            attention_mask[batch_idx, :length] = 1

        position_ids = attention_mask.cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        return {
            "input_ids": input_ids.to(device),
            "labels": labels.to(device),
            "attention_mask": attention_mask.to(device),
            "position_ids": position_ids.to(device),
        }

    def metadata(self) -> dict:
        return {
            "kind": self.description,
            "num_examples": len(self.dataset),
            "num_usable_examples": len(self.valid_indices),
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "pad_token_id": self.pad_token_id,
        }


def load_batch_source(args):
    if not has_pretrain_dataset(args):
        return None, SyntheticBatchSource(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
            seed=args.seed + 17,
        )

    tokenizer_path = args.tokenizer_name_or_path or args.model_name_or_path
    if not tokenizer_path:
        raise ValueError(
            "A tokenizer is required when using --dataset-path or --dataset-name. "
            "Pass --tokenizer-name-or-path or --model-name-or-path."
        )

    ensure_local_hf_cache(args.data_dir, args.checkpoint_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        use_fast=True,
        cache_dir=str(args.checkpoint_dir / "huggingface/hub"),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token is None:
        raise ValueError("Tokenizer must define pad_token, eos_token, or unk_token.")

    pretrain_args = build_pretrain_data_args(args, args.checkpoint_dir)
    raw_dataset = _load_raw(pretrain_args)
    train_dataset = _tokenize_raw(raw_dataset, tokenizer, pretrain_args, num_proc=0)
    batch_source = TokenizedDatasetBatchSource(
        dataset=train_dataset,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        pad_token_id=tokenizer.pad_token_id,
        seed=args.seed + 17,
    )
    return tokenizer, batch_source


def build_config(args, *, vocab_size: int, num_attention_heads: int, num_hidden_layers: int):
    hidden_size = args.head_dim * num_attention_heads
    intermediate_size = args.mlp_ratio * hidden_size

    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_attention_heads,
        max_position_embeddings=max(args.seq_len * 2, 64),
        pad_token_id=0,
    )
    config.head_dim = args.head_dim
    config.attention_dropout = 0.0
    config.attention_bias = bool(args.attention_bias)
    config.mlp_bias = bool(args.mlp_bias)
    config.tie_word_embeddings = False
    config.proper_scaling = bool(args.proper_scaling)
    config.attention_scale_exp = 1.0
    config.depth_alpha = float(args.depth_alpha)
    config.beta0 = 1.0
    config.raw_init_std = 1.0
    config.embedding_init_std = 1.0
    config.base_hidden_size = args.base_hidden_size
    config.base_intermediate_size = args.mlp_ratio * args.base_hidden_size
    config.base_num_hidden_layers = args.base_num_hidden_layers
    config._attn_implementation = "eager"
    return config


def forward_with_coordinate_cache(model, input_ids, labels=None, attention_mask=None, position_ids=None):
    """Run a deterministic dense forward pass and return loss, logits, and local caches."""
    llama = model.model
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    if position_ids is None:
        position_ids = attention_mask.cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)

    inputs_embeds = llama.embed_tokens(input_ids)
    causal_mask = create_causal_mask(
        config=llama.config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        past_key_values=None,
        position_ids=position_ids,
    )

    hidden_states = inputs_embeds
    position_embeddings = llama.rotary_emb(hidden_states, position_ids=position_ids)

    caches = {
        "input_ids": input_ids.detach().clone(),
        "labels": None if labels is None else labels.detach().clone(),
        "input_embeds": inputs_embeds.detach(),
        "attention_mask": attention_mask.detach(),
        "position_ids": position_ids.detach(),
        "causal_mask": None if causal_mask is None else causal_mask.detach(),
        "position_embeddings": tuple(x.detach() for x in position_embeddings),
        "layers": [],
    }

    for layer in llama.layers[: llama.config.num_hidden_layers]:
        layer_cache = {}

        attn_residual_input = hidden_states
        attn_normed = layer.input_layernorm(hidden_states)
        attn_out, _ = layer.self_attn(
            hidden_states=attn_normed,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
            position_embeddings=position_embeddings,
        )
        after_attn = attn_residual_input + layer.residual_scaling * attn_out

        mlp_residual_input = after_attn
        mlp_normed = layer.post_attention_layernorm(after_attn)
        mlp_out = layer.mlp(mlp_normed)
        after_mlp = mlp_residual_input + layer.residual_scaling * mlp_out

        layer_cache["attn_residual_input"] = attn_residual_input.detach()
        layer_cache["attn_normed"] = attn_normed.detach()
        layer_cache["attn_branch_old"] = attn_out.detach()
        layer_cache["mlp_residual_input"] = mlp_residual_input.detach()
        layer_cache["mlp_normed"] = mlp_normed.detach()
        layer_cache["mlp_branch_old"] = mlp_out.detach()
        caches["layers"].append(layer_cache)

        hidden_states = after_mlp

    pre_final_norm_hidden = hidden_states
    final_normed_hidden = llama.norm(hidden_states)
    logits = model.lm_head(final_normed_hidden)

    caches["pre_final_norm_hidden"] = pre_final_norm_hidden.detach()
    caches["final_normed_hidden"] = final_normed_hidden.detach()
    caches["logits"] = logits.detach()

    loss = None
    if labels is not None:
        loss = causal_lm_loss_from_logits(logits, labels)

    caches["old_lm_loss"] = None if loss is None else loss.detach()

    return loss, logits, caches


def make_coordinate_check_optimizer(model, *, lr_base: float, wd_base: float, eps_base: float, output_dir: Path):
    param_groups = build_completep_adamw_param_groups(
        model,
        lr_base=lr_base,
        wd_base=wd_base,
        eps_base=eps_base,
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    param_group_lookup = {}
    for group in optimizer.param_groups:
        group_name = str(group.get("group_name", ""))
        group_kind = group_name.split(":", 1)[0] if ":" in group_name else group_name
        for param in group["params"]:
            param_group_lookup[id(param)] = {
                "lr": float(group["lr"]),
                "weight_decay": float(group["weight_decay"]),
                "eps": float(group.get("eps", optimizer.defaults.get("eps", 1e-8))),
                "kind": group_kind,
                "group_name": group_name,
            }

    name_to_hparams = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        hparams = param_group_lookup[id(param)]
        name_to_hparams[name] = {
            **hparams,
        }
    return optimizer, name_to_hparams


def clone_state_dict(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def get_parent_module_and_attr(root, parameter_name):
    tokens = parameter_name.split(".")
    module = root
    for token in tokens[:-1]:
        if token.isdigit():
            module = module[int(token)]
        else:
            module = getattr(module, token)
    return module, tokens[-1]


@contextmanager
def temporarily_replace_parameter(model, parameter_name, new_tensor):
    module, attr = get_parent_module_and_attr(model, parameter_name)
    param = getattr(module, attr)
    old_data = param.data.detach().clone()
    param.data.copy_(new_tensor.to(device=param.device, dtype=param.dtype))
    try:
        yield
    finally:
        param.data.copy_(old_data)


def classify_coordinate_effect(name):
    if name == "model.embed_tokens.weight":
        return {"family": "embedding", "branch": "embedding", "layer": None}
    if name == "model.norm.weight":
        return {"family": "final_norm", "branch": "final_norm", "layer": None}
    if name.startswith("lm_head"):
        return {"family": "lm_head", "branch": "lm_head", "layer": None}

    if not name.startswith("model.layers."):
        return {"family": "other", "branch": "skip", "layer": None}

    parts = name.split(".")
    layer_idx = int(parts[2])

    if ".input_layernorm.weight" in name:
        return {"family": "block_rmsnorm_attn", "branch": "attention", "layer": layer_idx}
    if ".post_attention_layernorm.weight" in name:
        return {"family": "block_rmsnorm_mlp", "branch": "mlp", "layer": layer_idx}

    if ".self_attn." in name:
        if ".q_proj." in name:
            family = "attn_q"
        elif ".k_proj." in name:
            family = "attn_k"
        elif ".v_proj." in name:
            family = "attn_v"
        elif ".o_proj." in name:
            family = "attn_o"
        else:
            family = "attn_other"
        if name.endswith(".bias"):
            family += "_bias"
        return {"family": family, "branch": "attention", "layer": layer_idx}

    if ".mlp." in name:
        if ".gate_proj." in name:
            family = "mlp_gate"
        elif ".up_proj." in name:
            family = "mlp_up"
        elif ".down_proj." in name:
            family = "mlp_down"
        else:
            family = "mlp_other"
        if name.endswith(".bias"):
            family += "_bias"
        return {"family": family, "branch": "mlp", "layer": layer_idx}

    return {"family": "other", "branch": "skip", "layer": layer_idx}


@torch.no_grad()
def recompute_attention_branch(layer, layer_cache, global_cache):
    out, _ = layer.self_attn(
        hidden_states=layer_cache["attn_normed"],
        attention_mask=global_cache["causal_mask"],
        position_ids=global_cache["position_ids"],
        past_key_values=None,
        use_cache=False,
        position_embeddings=global_cache["position_embeddings"],
    )
    return out


@torch.no_grad()
def recompute_attention_branch_from_norm(layer, layer_cache, global_cache):
    normed = layer.input_layernorm(layer_cache["attn_residual_input"])
    out, _ = layer.self_attn(
        hidden_states=normed,
        attention_mask=global_cache["causal_mask"],
        position_ids=global_cache["position_ids"],
        past_key_values=None,
        use_cache=False,
        position_embeddings=global_cache["position_embeddings"],
    )
    return out


@torch.no_grad()
def recompute_mlp_branch(layer, layer_cache):
    return layer.mlp(layer_cache["mlp_normed"])


@torch.no_grad()
def recompute_mlp_branch_from_norm(layer, layer_cache):
    normed = layer.post_attention_layernorm(layer_cache["mlp_residual_input"])
    return layer.mlp(normed)


def hidden_ms(delta):
    return delta.float().pow(2).mean().item()


def causal_lm_loss_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute shifted causal-LM cross entropy from already-computed logits."""
    if labels is None:
        raise ValueError("labels are required to compute the LM-head loss-change metric")

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    # Avoid a silent NaN if a pathological sampled batch has no supervised tokens.
    if not torch.any(shift_labels.ne(-100)):
        return torch.tensor(float("nan"), device=logits.device, dtype=logits.dtype)

    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


@torch.no_grad()
def measure_coordinate_effect(model, name, target_tensor, caches):
    info = classify_coordinate_effect(name)

    if info["branch"] == "attention":
        layer = model.model.layers[info["layer"]]
        layer_cache = caches["layers"][info["layer"]]
        old_branch = layer_cache["attn_branch_old"]
        with temporarily_replace_parameter(model, name, target_tensor):
            if info["family"] == "block_rmsnorm_attn":
                new_branch = recompute_attention_branch_from_norm(layer, layer_cache, caches)
            else:
                new_branch = recompute_attention_branch(layer, layer_cache, caches)
        delta = layer.residual_scaling * (new_branch - old_branch)
        return hidden_ms(delta), "hidden", {}

    if info["branch"] == "mlp":
        layer = model.model.layers[info["layer"]]
        layer_cache = caches["layers"][info["layer"]]
        old_branch = layer_cache["mlp_branch_old"]
        with temporarily_replace_parameter(model, name, target_tensor):
            if info["family"] == "block_rmsnorm_mlp":
                new_branch = recompute_mlp_branch_from_norm(layer, layer_cache)
            else:
                new_branch = recompute_mlp_branch(layer, layer_cache)
        delta = layer.residual_scaling * (new_branch - old_branch)
        return hidden_ms(delta), "hidden", {}

    if info["branch"] == "embedding":
        with temporarily_replace_parameter(model, name, target_tensor):
            new_embeds = model.model.embed_tokens(caches["input_ids"])
        delta = new_embeds - caches["input_embeds"]
        return hidden_ms(delta), "hidden", {}

    if info["branch"] == "final_norm":
        old_normed = caches["final_normed_hidden"]
        with temporarily_replace_parameter(model, name, target_tensor):
            new_normed = model.model.norm(caches["pre_final_norm_hidden"])
        delta_hidden = new_normed - old_normed
        return hidden_ms(delta_hidden), "hidden_final_norm", {}

    if info["branch"] == "lm_head":
        labels = caches.get("labels", None)
        if labels is None:
            return None, "skip", {}

        old_loss = caches.get("old_lm_loss", None)
        if old_loss is None:
            old_loss = causal_lm_loss_from_logits(caches["logits"], labels).detach()

        with temporarily_replace_parameter(model, name, target_tensor):
            new_logits = model.lm_head(caches["final_normed_hidden"])
            new_loss = causal_lm_loss_from_logits(new_logits, labels).detach()

        if not torch.isfinite(old_loss) or not torch.isfinite(new_loss):
            return None, "skip", {}

        signed_loss_delta = float((new_loss - old_loss).item())
        loss_decrease = -signed_loss_delta
        abs_loss_delta = abs(signed_loss_delta)

        return abs_loss_delta, "loss_delta_abs", {
            "old_loss": float(old_loss.item()),
            "new_loss": float(new_loss.item()),
            "signed_loss_delta": signed_loss_delta,
            "loss_decrease": loss_decrease,
            "loss_delta_squared": signed_loss_delta * signed_loss_delta,
        }

    return None, "skip", {}


def has_nonzero_update(delta):
    return bool(delta.abs().max().item() > 0.0)


def decompose_update(old_tensor, new_tensor, *, lr: float, weight_decay: float):
    delta_total = new_tensor - old_tensor
    delta_adam_like = delta_total
    delta_decay = None

    if weight_decay != 0.0:
        delta_decay = -lr * weight_decay * old_tensor
        delta_adam_like = delta_total - delta_decay

    modes = {}
    if has_nonzero_update(delta_total):
        modes["total"] = delta_total
    if has_nonzero_update(delta_adam_like):
        modes["adam_like_only"] = delta_adam_like
    if delta_decay is not None and has_nonzero_update(delta_decay):
        modes["decay_only"] = delta_decay
    return modes


def cleanup_trial(model, optimizer):
    del optimizer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_single_configuration(
    *,
    args,
    batch_source,
    device,
    sweep: str,
    num_attention_heads: int,
    depth: int,
    sweep_index: int,
    vocab_size: int,
):
    set_seed(args.seed + sweep_index)

    config = build_config(
        args,
        vocab_size=vocab_size,
        num_attention_heads=num_attention_heads,
        num_hidden_layers=depth,
    )
    model = LlamaForCausalLM(config).to(device)
    model.train()

    optimizer, name_to_hparams = make_coordinate_check_optimizer(
        model,
        lr_base=args.lr_base,
        wd_base=args.wd_base,
        eps_base=args.adam_eps_base,
        output_dir=args.checkpoint_dir,
    )

    rows = []
    num_selected_layers = depth

    for step in range(args.num_steps):
        batch = batch_source.sample(device=device)
        optimizer.zero_grad(set_to_none=True)
        old_state = clone_state_dict(model)
        loss, _, caches = forward_with_coordinate_cache(
            model,
            batch["input_ids"],
            labels=batch["labels"],
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
        )
        loss.backward()
        optimizer.step()
        new_state = clone_state_dict(model)
        # Restore the pre-step model once, then probe one coordinate at a time.
        # Each temporary replacement context restores its own parameter back to
        # the old value, so reloading the full model for every probe is
        # unnecessary and extremely slow.
        model.load_state_dict(old_state, strict=True)

        for name, _ in model.named_parameters():
            info = classify_coordinate_effect(name)
            if info["branch"] == "skip":
                continue

            hparams = name_to_hparams[name]
            old_tensor = old_state[name]
            new_tensor = new_state[name]
            mode_to_delta = decompose_update(
                old_tensor,
                new_tensor,
                lr=float(hparams["lr"]),
                weight_decay=float(hparams["weight_decay"]),
            )

            for mode, delta in mode_to_delta.items():
                target_tensor = old_tensor + delta
                metric_value, metric_kind, metric_extras = measure_coordinate_effect(
                    model,
                    name,
                    target_tensor,
                    caches,
                )
                if metric_value is None:
                    continue

                row = {
                    "sweep": sweep,
                    "width": config.hidden_size,
                    "num_attention_heads": num_attention_heads,
                    "head_dim": args.head_dim,
                    "hidden_size": config.hidden_size,
                    "intermediate_size": config.intermediate_size,
                    "depth": depth,
                    "base_hidden_size": config.base_hidden_size,
                    "base_num_hidden_layers": config.base_num_hidden_layers,
                    "step": step,
                    "param_name": name,
                    "family": info["family"],
                    "optimizer_kind": hparams["kind"],
                    "optimizer_group_name": hparams["group_name"],
                    "optimizer_lr": float(hparams["lr"]),
                    "optimizer_weight_decay": float(hparams["weight_decay"]),
                    "optimizer_eps": float(hparams["eps"]),
                    "optimizer_lr_times_wd": float(hparams["lr"]) * float(hparams["weight_decay"]),
                    "mode": mode,
                    "layer_idx": info["layer"],
                    "metric_kind": metric_kind,
                    "mean_square_update": metric_value,
                    "metric_value": metric_value,
                    "num_selected_layers": num_selected_layers,
                    "batch_source_kind": batch_source.metadata()["kind"],
                }
                row.update(metric_extras)
                rows.append(row)

        model.load_state_dict(new_state, strict=True)

    cleanup_trial(model, optimizer)
    return rows


def aggregate_metrics(raw_df: pd.DataFrame):
    df = raw_df.copy()
    df["broad_family"] = df["family"].map(BROAD_FAMILY_MAP).fillna(df["family"])
    value_col = "metric_value" if "metric_value" in df.columns else "mean_square_update"

    group_cols = [
        "sweep",
        "mode",
        "metric_kind",
        "broad_family",
        "width",
        "num_attention_heads",
        "head_dim",
        "hidden_size",
        "intermediate_size",
        "depth",
        "base_hidden_size",
        "base_num_hidden_layers",
        "num_selected_layers",
        "batch_source_kind",
    ]

    per_block = (
        df.groupby(group_cols, as_index=False)[value_col]
        .median()
        .rename(columns={value_col: "aggregated_ms"})
    )
    per_block["statistic"] = "per_block_ms"

    residual_df = df[df["broad_family"].isin(RESIDUAL_BROAD_FAMILIES)].copy()
    step_group_cols = group_cols + ["step"]
    step_sums = (
        residual_df.groupby(step_group_cols, as_index=False)[value_col]
        .sum()
        .rename(columns={value_col: "observed_selected_layer_sum"})
    )
    step_sums["aggregated_ms"] = (
        step_sums["observed_selected_layer_sum"] * step_sums["depth"] / step_sums["num_selected_layers"]
    )
    layer_sum = step_sums.groupby(group_cols, as_index=False)["aggregated_ms"].median()
    layer_sum["statistic"] = "layer_sum_ms"

    aggregated = pd.concat([per_block, layer_sum], ignore_index=True)
    aggregated["x_value"] = np.where(aggregated["sweep"] == "width", aggregated["hidden_size"], aggregated["depth"])
    aggregated["expected_exponent"] = aggregated.apply(expected_exponent, axis=1)
    return aggregated


def expected_exponent(row):
    if row["sweep"] == "width":
        # Under the direct CompleteP readout logits = (d0 / d) * U h, the
        # decoupled-WD-only change of the LM head has mean-square logit slope
        # approximately -1 in width. The loss-delta metric does not use this.
        if (
            row.get("broad_family") == "lm_head"
            and row.get("mode") == "decay_only"
            and row.get("metric_kind") == "logits"
        ):
            return -1.0
        return 0.0
    if row["broad_family"] in NONRESIDUAL_BROAD_FAMILIES:
        return 0.0
    if row["statistic"] == "per_block_ms":
        return -2.0
    if row["statistic"] == "layer_sum_ms":
        return -1.0
    return 0.0


def make_reference_line(x_values, y_anchor, exponent):
    x = np.asarray(sorted(x_values), dtype=float)
    if x.size == 0:
        return x, x
    x0 = float(x[0])
    y0 = float(max(y_anchor, 1e-30))
    return x, y0 * (x / x0) ** exponent


def plot_family_lines(ax, df, *, x_col: str, title: str, ylabel: str, reference_exponent: float):
    plotted = 0
    for family in sorted(df["broad_family"].unique()):
        family_df = df[df["broad_family"] == family].sort_values(x_col)
        x = family_df[x_col].to_numpy(dtype=float)
        y = family_df["aggregated_ms"].to_numpy(dtype=float)
        mask = (x > 0) & (y > 0)
        if mask.sum() == 0:
            continue
        plotted += 1
        ax.plot(x[mask], y[mask], marker="o", linewidth=1.5, label=family)

    if plotted:
        anchor = float(df[df["aggregated_ms"] > 0]["aggregated_ms"].iloc[0])
        ref_x, ref_y = make_reference_line(df[x_col].unique(), anchor, reference_exponent)
        ax.plot(ref_x, ref_y, "k--", linewidth=1.0, label=f"ref slope {reference_exponent:+.0f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)

    ax.set_title(title)
    ax.set_xlabel(x_col.replace("_", " "))
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.25)


def save_plot(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_outputs(aggregated_df: pd.DataFrame, output_dir: Path):
    plot_dir = output_dir / "Figure"
    plot_dir.mkdir(parents=True, exist_ok=True)

    width_total = aggregated_df[
        (aggregated_df["sweep"] == "width")
        & (aggregated_df["mode"] == "total")
        & (aggregated_df["statistic"] == "per_block_ms")
    ]
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_family_lines(
        ax,
        width_total,
        x_col="hidden_size",
        title="Width sweep: coordinate mean-square update",
        ylabel="per-block mean-square update",
        reference_exponent=0.0,
    )
    save_plot(fig, plot_dir / "width_sweep_total_per_block.png")

    width_decay = aggregated_df[
        (aggregated_df["sweep"] == "width")
        & (aggregated_df["mode"] == "decay_only")
        & (aggregated_df["statistic"] == "per_block_ms")
    ]
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_family_lines(
        ax,
        width_decay,
        x_col="hidden_size",
        title="Width sweep: decay-only coordinate mean-square update",
        ylabel="per-block mean-square update",
        reference_exponent=0.0,
    )
    save_plot(fig, plot_dir / "width_sweep_decay_only_per_block.png")

    depth_total_residual = aggregated_df[
        (aggregated_df["sweep"] == "depth")
        & (aggregated_df["mode"] == "total")
        & (aggregated_df["statistic"] == "per_block_ms")
        & (aggregated_df["broad_family"].isin(RESIDUAL_BROAD_FAMILIES))
    ]
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_family_lines(
        ax,
        depth_total_residual,
        x_col="depth",
        title="Depth sweep: residual per-block coordinate mean-square update",
        ylabel="per-block mean-square update",
        reference_exponent=-2.0,
    )
    save_plot(fig, plot_dir / "depth_sweep_total_per_block_Lminus2.png")

    depth_total_layer_sum = aggregated_df[
        (aggregated_df["sweep"] == "depth")
        & (aggregated_df["mode"] == "total")
        & (aggregated_df["statistic"] == "layer_sum_ms")
        & (aggregated_df["broad_family"].isin(RESIDUAL_BROAD_FAMILIES))
    ]
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_family_lines(
        ax,
        depth_total_layer_sum,
        x_col="depth",
        title="Depth sweep: estimated all-layer-summed coordinate mean-square update",
        ylabel="estimated all-layer-summed mean-square update",
        reference_exponent=-1.0,
    )
    save_plot(fig, plot_dir / "depth_sweep_total_layer_sum_Lminus1.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    nonresidual_width = aggregated_df[
        (aggregated_df["sweep"] == "width")
        & (aggregated_df["mode"] == "total")
        & (aggregated_df["statistic"] == "per_block_ms")
        & (aggregated_df["broad_family"].isin(NONRESIDUAL_BROAD_FAMILIES))
    ]
    plot_family_lines(
        axes[0],
        nonresidual_width,
        x_col="hidden_size",
        title="Width sweep: nonresidual families",
        ylabel="mean-square update",
        reference_exponent=0.0,
    )

    nonresidual_depth = aggregated_df[
        (aggregated_df["sweep"] == "depth")
        & (aggregated_df["mode"] == "total")
        & (aggregated_df["statistic"] == "per_block_ms")
        & (aggregated_df["broad_family"].isin(NONRESIDUAL_BROAD_FAMILIES))
    ]
    plot_family_lines(
        axes[1],
        nonresidual_depth,
        x_col="depth",
        title="Depth sweep: nonresidual families",
        ylabel="mean-square update",
        reference_exponent=0.0,
    )
    save_plot(fig, plot_dir / "nonresidual_width_depth.png")


def fit_slope_table(aggregated_df: pd.DataFrame):
    rows = []
    for (sweep, mode, statistic, broad_family, metric_kind), group in aggregated_df.groupby(
        ["sweep", "mode", "statistic", "broad_family", "metric_kind"]
    ):
        x = group["hidden_size"].to_numpy(dtype=float) if sweep == "width" else group["depth"].to_numpy(dtype=float)
        y = group["aggregated_ms"].to_numpy(dtype=float)
        mask = (x > 0) & (y > 0)
        if mask.sum() < 2:
            continue
        slope = np.polyfit(np.log(x[mask]), np.log(y[mask]), deg=1)[0]
        rows.append(
            {
                "sweep": sweep,
                "mode": mode,
                "statistic": statistic,
                "broad_family": broad_family,
                "metric_kind": metric_kind,
                "slope": slope,
                "expected_slope": expected_slope_for_summary(sweep, statistic, broad_family, metric_kind, mode),
            }
        )
    columns = ["sweep", "mode", "statistic", "broad_family", "metric_kind", "slope", "expected_slope"]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["sweep", "mode", "statistic", "broad_family", "metric_kind"]
    )


def expected_slope_for_summary(
    sweep: str,
    statistic: str,
    broad_family: str,
    metric_kind: str | None = None,
    mode: str | None = None,
):
    if sweep == "width":
        if broad_family == "lm_head" and mode == "decay_only" and metric_kind == "logits":
            return -1.0
        return 0.0
    if broad_family in NONRESIDUAL_BROAD_FAMILIES:
        return 0.0
    if statistic == "per_block_ms":
        return -2.0
    if statistic == "layer_sum_ms":
        return -1.0
    return 0.0


def save_run_metadata(args, output_dir: Path, *, batch_source, tokenizer, vocab_size: int):
    metadata = {
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "effective_vocab_size": int(vocab_size),
        "tokenizer_name_or_path": args.tokenizer_name_or_path or args.model_name_or_path or None,
        "tokenizer_vocab_size": int(len(tokenizer)) if tokenizer is not None else None,
        "batch_source": batch_source.metadata(),
        "optimizer_source": "pretrain.build_completep_adamw_param_groups",
        "model_source": "src/modeling_llama.py",
    }
    (output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2))


def main():
    args = parse_args()
    device = resolve_device(args.device)
    base_output_dir = args.output_dir.expanduser().resolve()
    args.data_dir = args.data_dir.expanduser().resolve()
    base_checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    args.output_dir, args.checkpoint_dir = prepare_run_dirs(base_output_dir, base_checkpoint_dir)

    output_dir = args.output_dir
    args.data_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, batch_source = load_batch_source(args)
    vocab_size = len(tokenizer) if tokenizer is not None else args.vocab_size
    save_run_metadata(args, output_dir, batch_source=batch_source, tokenizer=tokenizer, vocab_size=vocab_size)

    fixed_depth = args.fixed_depth if args.fixed_depth is not None else args.base_num_hidden_layers
    fixed_num_attention_heads = (
        args.fixed_num_attention_heads
        if args.fixed_num_attention_heads is not None
        else args.base_hidden_size // args.head_dim
    )

    all_rows = []

    for sweep_index, num_attention_heads in enumerate(args.width_heads):
        print(
            f"[width] heads={num_attention_heads} hidden_size={num_attention_heads * args.head_dim} "
            f"depth={fixed_depth}"
        )
        all_rows.extend(
            run_single_configuration(
                args=args,
                batch_source=batch_source,
                device=device,
                sweep="width",
                num_attention_heads=num_attention_heads,
                depth=fixed_depth,
                sweep_index=sweep_index,
                vocab_size=vocab_size,
            )
        )

    width_offset = len(args.width_heads)
    for depth_index, depth in enumerate(args.depths):
        print(
            f"[depth] heads={fixed_num_attention_heads} hidden_size={fixed_num_attention_heads * args.head_dim} "
            f"depth={depth}"
        )
        all_rows.extend(
            run_single_configuration(
                args=args,
                batch_source=batch_source,
                device=device,
                sweep="depth",
                num_attention_heads=fixed_num_attention_heads,
                depth=depth,
                sweep_index=width_offset + depth_index,
                vocab_size=vocab_size,
            )
        )

    raw_df = pd.DataFrame(all_rows)
    if raw_df.empty:
        raise RuntimeError("No coordinate-check rows were produced.")

    raw_path = output_dir / "raw_coordinate_metrics.csv"
    raw_df.to_csv(raw_path, index=False)

    aggregate_input_df = raw_df
    if args.aggregate_step is not None and args.aggregate_step >= 0:
        aggregate_input_df = raw_df[raw_df["step"] == args.aggregate_step].copy()
        if aggregate_input_df.empty:
            raise RuntimeError(f"No rows found for --aggregate-step {args.aggregate_step}.")

    aggregated_df = aggregate_metrics(aggregate_input_df)
    aggregated_path = output_dir / "aggregated_coordinate_metrics.csv"
    aggregated_df.to_csv(aggregated_path, index=False)

    plot_outputs(aggregated_df, output_dir)

    slope_df = fit_slope_table(aggregated_df)
    if slope_df.empty:
        print("No slope summary could be computed.")
    else:
        print("\nFitted log-log slopes")
        print(slope_df.to_string(index=False, float_format=lambda x: f"{x: .3f}"))

    print(f"\nSaved raw metrics to: {raw_path}")
    print(f"Saved aggregated metrics to: {aggregated_path}")
    print(f"Saved plots to: {output_dir / 'Figure'}")


if __name__ == "__main__":
    main()
