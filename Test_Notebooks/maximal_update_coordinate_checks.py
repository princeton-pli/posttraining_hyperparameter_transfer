#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers.masking_utils import create_causal_mask
from transformers.models.llama.configuration_llama import LlamaConfig


THIS_DIR = Path(__file__).resolve().parent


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
    parser = argparse.ArgumentParser(description="Maximal-update coordinate checks for Bordelon-scaled Llama.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=THIS_DIR / "modeling_llama.py",
        help="Path to the local modeling_llama.py implementation.",
    )
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=16)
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
    parser.add_argument("--output-dir", type=Path, default=THIS_DIR / "outputs/maximal_update_checks")
    parser.add_argument("--attention-bias", action="store_true")
    parser.add_argument("--mlp-bias", action="store_true")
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


def import_local_modeling_llama(model_path: Path):
    model_path = model_path.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Could not find model file at {model_path}")

    module_name = f"local_bordelon_llama_{abs(hash(str(model_path)))}"
    spec = importlib.util.spec_from_file_location(module_name, model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {model_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_config(args, *, num_attention_heads: int, num_hidden_layers: int):
    hidden_size = args.head_dim * num_attention_heads
    intermediate_size = args.mlp_ratio * hidden_size

    config = LlamaConfig(
        vocab_size=args.vocab_size,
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
    config.proper_scaling = True
    config.attention_scale_exp = 0.5
    config.depth_alpha = 1.0
    config.beta0 = 1.0
    config.raw_init_std = 1.0
    config.embedding_init_std = 1.0
    config.base_hidden_size = args.base_hidden_size
    config.base_intermediate_size = args.mlp_ratio * args.base_hidden_size
    config.base_num_hidden_layers = args.base_num_hidden_layers
    config._attn_implementation = "eager"
    return config


def forward_with_coordinate_cache(model, input_ids, labels=None):
    """Run a deterministic forward pass and return loss, logits, and local coordinate caches."""
    llama = model.model
    inputs_embeds = llama.embed_tokens(input_ids)

    position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

    causal_mask = create_causal_mask(
        config=llama.config,
        inputs_embeds=inputs_embeds,
        attention_mask=None,
        past_key_values=None,
        position_ids=position_ids,
    )

    hidden_states = inputs_embeds
    position_embeddings = llama.rotary_emb(hidden_states, position_ids=position_ids)

    caches = {
        "input_ids": input_ids.detach().clone(),
        "input_embeds": inputs_embeds.detach(),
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
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

    return loss, logits, caches


def classify_for_optimizer(name, param):
    if not param.requires_grad:
        return "frozen"

    if name == "model.embed_tokens.weight":
        return "embedding"
    if name == "model.norm.weight":
        return "final_norm"
    if name.startswith("lm_head"):
        return "lm_head"

    is_bias = name.endswith(".bias")
    is_norm = "layernorm.weight" in name.lower() or "norm.weight" in name.lower()
    is_hidden_matrix = name.startswith("model.layers.") and param.ndim == 2

    if is_bias:
        return "hidden_bias"
    if is_norm:
        return "block_norm"
    if is_hidden_matrix:
        return "hidden_matrix"
    return "other"


def make_coordinate_check_optimizer(model, lr_base=1e-3, wd_base=0.1):
    cfg = model.config
    m_width = cfg.hidden_size / getattr(cfg, "base_hidden_size", cfg.hidden_size)

    hparams = {
        "hidden_matrix": {"lr": lr_base * m_width ** -0.5, "weight_decay": wd_base * m_width ** 0.5},
        "block_norm": {"lr": lr_base, "weight_decay": 0.0},
        "hidden_bias": {"lr": lr_base, "weight_decay": 0.0},
        "embedding": {"lr": lr_base, "weight_decay": 0.0},
        "final_norm": {"lr": lr_base, "weight_decay": 0.0},
        "lm_head": {"lr": lr_base, "weight_decay": 0.0},
        "other": {"lr": lr_base, "weight_decay": 0.0},
    }

    groups_by_kind = {k: [] for k in hparams}
    name_to_hparams = {}

    for name, param in model.named_parameters():
        kind = classify_for_optimizer(name, param)
        if kind == "frozen":
            continue
        groups_by_kind[kind].append(param)
        name_to_hparams[name] = {**hparams[kind], "kind": kind}

    param_groups = []
    for kind, params in groups_by_kind.items():
        if not params:
            continue
        param_groups.append(
            {
                "params": params,
                "lr": hparams[kind]["lr"],
                "weight_decay": hparams[kind]["weight_decay"],
            }
        )

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    return optimizer, name_to_hparams


def clone_state_dict(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def get_parent_module_and_attr(root, parameter_name):
    tokens = parameter_name.split(".")
    module = root
    for tok in tokens[:-1]:
        if tok.isdigit():
            module = module[int(tok)]
        else:
            module = getattr(module, tok)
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


@torch.no_grad()
def measure_coordinate_effect(model, name, target_tensor, caches, old_state):
    info = classify_coordinate_effect(name)
    model.load_state_dict(old_state, strict=True)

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
        return hidden_ms(delta), "hidden"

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
        return hidden_ms(delta), "hidden"

    if info["branch"] == "embedding":
        with temporarily_replace_parameter(model, name, target_tensor):
            new_embeds = model.model.embed_tokens(caches["input_ids"])
        delta = new_embeds - caches["input_embeds"]
        return hidden_ms(delta), "hidden"

    if info["branch"] == "final_norm":
        old_normed = caches["final_normed_hidden"]
        with temporarily_replace_parameter(model, name, target_tensor):
            new_normed = model.model.norm(caches["pre_final_norm_hidden"])
        delta_hidden = new_normed - old_normed
        return hidden_ms(delta_hidden), "hidden_final_norm"

    if info["branch"] == "lm_head":
        old_logits = caches["logits"]
        with temporarily_replace_parameter(model, name, target_tensor):
            new_logits = model.lm_head(caches["final_normed_hidden"])
        delta_logits = new_logits - old_logits
        return hidden_ms(delta_logits), "logits"

    return None, "skip"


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


def run_single_configuration(
    *,
    args,
    modeling_module,
    device,
    sweep: str,
    num_attention_heads: int,
    depth: int,
    sweep_index: int,
):
    set_seed(args.seed + sweep_index)

    config = build_config(args, num_attention_heads=num_attention_heads, num_hidden_layers=depth)
    model = modeling_module.LlamaForCausalLM(config).to(device)
    model.train()

    optimizer, name_to_hparams = make_coordinate_check_optimizer(model, lr_base=args.lr_base, wd_base=args.wd_base)

    input_ids = torch.randint(
        low=0,
        high=args.vocab_size,
        size=(args.batch_size, args.seq_len),
        device=device,
    )
    labels = input_ids.clone()

    rows = []
    num_selected_layers = depth

    for step in range(args.num_steps):
        optimizer.zero_grad(set_to_none=True)
        old_state = clone_state_dict(model)
        loss, _, caches = forward_with_coordinate_cache(model, input_ids, labels=labels)
        loss.backward()
        optimizer.step()
        new_state = clone_state_dict(model)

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
                mean_square_update, metric_kind = measure_coordinate_effect(
                    model,
                    name,
                    target_tensor,
                    caches,
                    old_state,
                )
                if mean_square_update is None:
                    continue

                rows.append(
                    {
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
                        "mode": mode,
                        "layer_idx": info["layer"],
                        "metric_kind": metric_kind,
                        "mean_square_update": mean_square_update,
                        "num_selected_layers": num_selected_layers,
                    }
                )

        model.load_state_dict(new_state, strict=True)

    return rows


def aggregate_metrics(raw_df: pd.DataFrame):
    df = raw_df.copy()
    df["broad_family"] = df["family"].map(BROAD_FAMILY_MAP).fillna(df["family"])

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
    ]

    per_block = (
        df.groupby(group_cols, as_index=False)["mean_square_update"]
        .median()
        .rename(columns={"mean_square_update": "aggregated_ms"})
    )
    per_block["statistic"] = "per_block_ms"

    residual_df = df[df["broad_family"].isin(RESIDUAL_BROAD_FAMILIES)].copy()
    step_group_cols = group_cols + ["step"]
    step_sums = (
        residual_df.groupby(step_group_cols, as_index=False)["mean_square_update"]
        .sum()
        .rename(columns={"mean_square_update": "observed_selected_layer_sum"})
    )
    step_sums["aggregated_ms"] = (
        step_sums["observed_selected_layer_sum"] * step_sums["depth"] / step_sums["num_selected_layers"]
    )
    layer_sum = (
        step_sums.groupby(group_cols, as_index=False)["aggregated_ms"]
        .median()
    )
    layer_sum["statistic"] = "layer_sum_ms"

    aggregated = pd.concat([per_block, layer_sum], ignore_index=True)
    aggregated["x_value"] = np.where(aggregated["sweep"] == "width", aggregated["hidden_size"], aggregated["depth"])
    aggregated["expected_exponent"] = aggregated.apply(expected_exponent, axis=1)
    return aggregated


def expected_exponent(row):
    if row["sweep"] == "width":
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
        title="Width sweep: coordinate mean-square update, alpha_L=1, alpha_A=1/2",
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

    depth_decay_layer_sum = aggregated_df[
        (aggregated_df["sweep"] == "depth")
        & (aggregated_df["mode"] == "decay_only")
        & (aggregated_df["statistic"] == "layer_sum_ms")
        & (aggregated_df["broad_family"].isin(RESIDUAL_BROAD_FAMILIES))
    ]
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_family_lines(
        ax,
        depth_decay_layer_sum,
        x_col="depth",
        title="Depth sweep: decay-only estimated all-layer-summed update",
        ylabel="estimated all-layer-summed mean-square update",
        reference_exponent=-1.0,
    )
    save_plot(fig, plot_dir / "depth_sweep_decay_only_layer_sum_Lminus1.png")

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
                "expected_slope": expected_slope_for_summary(sweep, statistic, broad_family),
            }
        )
    columns = ["sweep", "mode", "statistic", "broad_family", "metric_kind", "slope", "expected_slope"]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["sweep", "mode", "statistic", "broad_family", "metric_kind"]
    )


def expected_slope_for_summary(sweep: str, statistic: str, broad_family: str):
    if sweep == "width":
        return 0.0
    if broad_family in NONRESIDUAL_BROAD_FAMILIES:
        return 0.0
    if statistic == "per_block_ms":
        return -2.0
    if statistic == "layer_sum_ms":
        return -1.0
    return 0.0


def main():
    args = parse_args()
    device = resolve_device(args.device)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    modeling_module = import_local_modeling_llama(args.model_path)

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
                modeling_module=modeling_module,
                device=device,
                sweep="width",
                num_attention_heads=num_attention_heads,
                depth=fixed_depth,
                sweep_index=sweep_index,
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
                modeling_module=modeling_module,
                device=device,
                sweep="depth",
                num_attention_heads=fixed_num_attention_heads,
                depth=depth,
                sweep_index=width_offset + depth_index,
            )
        )

    raw_df = pd.DataFrame(all_rows)
    if raw_df.empty:
        raise RuntimeError("No coordinate-check rows were produced.")

    raw_path = output_dir / "raw_coordinate_metrics.csv"
    raw_df.to_csv(raw_path, index=False)

    aggregated_df = aggregate_metrics(raw_df)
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
