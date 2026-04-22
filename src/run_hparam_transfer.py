#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import importlib
import json
import math
import os
import random
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers.models.llama.configuration_llama import LlamaConfig


THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_SRC_DIR = THIS_DIR
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "hparam_transfer_src"
RUN_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S_%f"
DEFAULT_DEVICE = "cuda"
DEFAULT_LR_GRID = "1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1"
QUICK_LR_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
THREE_HOUR_LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
TINY_SHAKESPEARE_DATASET_KIND = "tiny_shakespeare_bytes"
LOCAL_TEXT_DATASET_KIND = "local_src_text_bytes"
HARD_DATASET_KIND = "synthetic_reasoning_bytes"
DEFAULT_DATASET_KIND = TINY_SHAKESPEARE_DATASET_KIND
TINY_SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEFAULT_TINY_SHAKESPEARE_PATH = DEFAULT_DATA_DIR / "tinyshakespeare/input.txt"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from plot_hparam_transfer import plot_summary


DEFAULT_TEXT_GLOBS = [
    str(DEFAULT_SRC_DIR / "**/*.py"),
    str(DEFAULT_SRC_DIR / "**/*.md"),
]


@dataclass(frozen=True)
class TrialConfig:
    sweep: str
    hidden_size: int
    depth: int
    num_attention_heads: int


@dataclass(frozen=True)
class TextDataset:
    train_tokens: torch.Tensor
    val_tokens: torch.Tensor
    vocab_size: int
    source_files: tuple[str, ...]
    kind: str


def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter-transfer sweep using src/modeling_llama.py and src/pretrain.py.")
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=DEFAULT_SRC_DIR,
        help="Directory containing modeling_llama.py and pretrain.py.",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        choices=["cuda", "auto", "cpu"],
        help="Training device. Defaults to cuda; use auto to fall back to CPU when CUDA is unavailable.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--three-hour",
        action="store_true",
        help="Use the compact full-sweep preset for both width and depth transfer.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the generated timestamped output directory if it already exists.",
    )

    parser.add_argument("--sweep", default="both", choices=["width", "depth", "both", "grid"])
    parser.add_argument("--widths", default="128,256,512,1024")
    parser.add_argument("--depths", default="2,4,8")
    parser.add_argument("--fixed-depth", type=int, default=4)
    parser.add_argument("--fixed-hidden-size", type=int, default=None)

    parser.add_argument("--base-hidden-size", type=int, default=128)
    parser.add_argument("--base-num-hidden-layers", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--mlp-ratio", type=int, default=4)
    parser.add_argument("--proper-scaling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--depth-alpha", type=float, default=1.0)
    parser.add_argument("--output-mult", type=float, default=1.0)
    parser.add_argument("--initializer-range", type=float, default=0.02)

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=256,
        help="Retained for compatibility; real-text byte-level next-token training uses an effective vocab of 256.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--text-globs",
        nargs="+",
        default=DEFAULT_TEXT_GLOBS,
        help="Glob patterns for local plain-text files used for real next-token prediction.",
    )
    parser.add_argument(
        "--dataset-kind",
        choices=[TINY_SHAKESPEARE_DATASET_KIND, LOCAL_TEXT_DATASET_KIND, HARD_DATASET_KIND],
        default=None,
        help=(
            "Training corpus. Defaults to tiny_shakespeare_bytes. "
            "Use local_src_text_bytes or synthetic_reasoning_bytes for the older corpora."
        ),
    )
    parser.add_argument(
        "--tiny-shakespeare-path",
        type=Path,
        default=DEFAULT_TINY_SHAKESPEARE_PATH,
        help="Path to the Tiny Shakespeare text file, downloaded here if missing.",
    )
    parser.add_argument(
        "--download-tiny-shakespeare",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download Tiny Shakespeare to --tiny-shakespeare-path when the file is missing.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.05,
        help="Fraction of the text corpus reserved for validation windows.",
    )
    parser.add_argument(
        "--max-corpus-chars",
        type=int,
        default=2_000_000,
        help="Optional cap on loaded corpus characters to keep preprocessing small.",
    )

    parser.add_argument("--lr-grid", default=DEFAULT_LR_GRID)
    parser.add_argument(
        "--adam-eps-base",
        type=float,
        default=1e-8,
        help="Base AdamW epsilon passed to pretrain.build_completep_adamw_param_groups.",
    )
    parser.add_argument(
        "--lr-range",
        nargs=3,
        type=float,
        default=None,
        metavar=("LR_MIN", "LR_MAX", "NUM_POINTS"),
        help="Optional log-spaced eta0 range. Overrides --lr-grid.",
    )
    parser.add_argument("--wd0", type=float, default=0.1)
    parser.add_argument("--divergence-loss-threshold", type=float, default=50.0)
    parser.add_argument("--divergence-plot-multiplier", type=float, default=1.05)

    parser.add_argument("--attention-bias", action="store_true")
    parser.add_argument("--mlp-bias", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Base output directory/name. A timestamp suffix is appended for each run.",
    )
    return parser.parse_args()


def apply_quick_preset(args):
    if not args.quick:
        return args
    if args.three_hour:
        raise ValueError("--quick and --three-hour are mutually exclusive")

    args.sweep = "width"
    args.widths = "128,256,512"
    args.fixed_depth = 4
    args.fixed_hidden_size = args.base_hidden_size
    args.batch_size = 8
    args.seq_len = 64
    args.steps = 30
    args.eval_every = 10
    args.val_batches = 4
    args.vocab_size = 256
    if args.lr_range is None:
        args.lr_grid = ",".join(f"{value:g}" for value in QUICK_LR_GRID)
    return args


def apply_three_hour_preset(args):
    if not args.three_hour:
        return args

    args.sweep = "both"
    args.widths = "128,256,512"
    args.depths = "2,4,8"
    args.fixed_depth = 4
    args.fixed_hidden_size = args.base_hidden_size
    args.batch_size = 8
    args.seq_len = 256
    args.steps = 2500
    args.eval_every = 250
    args.val_batches = 4
    args.max_corpus_chars = max(int(args.max_corpus_chars), 1_000_000)
    if args.lr_range is None:
        args.lr_grid = ",".join(f"{value:g}" for value in THREE_HOUR_LR_GRID)
    return args


def parse_int_csv(text: str) -> list[int]:
    values = [int(token.strip()) for token in text.split(",") if token.strip()]
    if not values:
        raise ValueError("Expected at least one comma-separated integer.")
    return values


def parse_lr_grid(args):
    if args.lr_range is not None:
        lr_min, lr_max, num_points = args.lr_range
        num_points = int(num_points)
        if lr_min <= 0 or lr_max <= 0:
            raise ValueError("--lr-range endpoints must be positive")
        if lr_max <= lr_min:
            raise ValueError("--lr-range requires LR_MAX > LR_MIN")
        if num_points < 2:
            raise ValueError("--lr-range NUM_POINTS must be at least 2")
        return torch.logspace(
            math.log10(float(lr_min)),
            math.log10(float(lr_max)),
            steps=num_points,
        ).tolist()

    return [float(x) for x in args.lr_grid.split(",") if x.strip()]


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")
    return torch.device(device_arg)


def describe_device(device: torch.device):
    if device.type == "cuda":
        device_index = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_index)
        print(f"Using device: cuda ({device_name})")
    else:
        print("Using device: cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def timestamped_run_dir(base_dir: Path, timestamp_suffix: str) -> Path:
    return base_dir.with_name(f"{base_dir.name}_{timestamp_suffix}")


def prepare_output_dir(output_dir: Path, overwrite: bool) -> Path:
    timestamp = datetime.now().strftime(RUN_TIMESTAMP_FORMAT)
    for counter in range(1000):
        suffix = timestamp if counter == 0 else f"{timestamp}_{counter:03d}"
        candidate = timestamped_run_dir(output_dir, suffix)
        if candidate.exists():
            if overwrite:
                shutil.rmtree(candidate)
            else:
                continue
        try:
            candidate.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError(f"Could not create a unique timestamped output directory for {output_dir}")


def import_src_modules(src_dir: Path):
    src_dir = src_dir.resolve()
    model_path = src_dir / "modeling_llama.py"
    pretrain_path = src_dir / "pretrain.py"
    if not model_path.exists():
        raise FileNotFoundError(f"Could not find src model file at {model_path}")
    if not pretrain_path.exists():
        raise FileNotFoundError(f"Could not find src pretrain file at {pretrain_path}")

    src_dir_text = str(src_dir)
    if src_dir_text in sys.path:
        sys.path.remove(src_dir_text)
    sys.path.insert(0, src_dir_text)

    for module_name in ("modeling_llama", "pretrain"):
        existing = sys.modules.get(module_name)
        if existing is not None:
            existing_path = Path(getattr(existing, "__file__", "")).resolve()
            expected_path = model_path if module_name == "modeling_llama" else pretrain_path
            if existing_path != expected_path:
                raise ImportError(
                    f"{module_name} is already imported from {existing_path}, "
                    f"not {expected_path}. Start a fresh Python process or adjust --src-dir."
                )

    modeling_module = importlib.import_module("modeling_llama")
    pretrain_module = importlib.import_module("pretrain")
    return modeling_module, pretrain_module


def build_config(args, trial: TrialConfig):
    config = LlamaConfig(
        vocab_size=args.vocab_size,
        hidden_size=trial.hidden_size,
        intermediate_size=args.mlp_ratio * trial.hidden_size,
        num_hidden_layers=trial.depth,
        num_attention_heads=trial.num_attention_heads,
        num_key_value_heads=trial.num_attention_heads,
        max_position_embeddings=max(args.seq_len + 16, 128),
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    config.tie_word_embeddings = False
    config.head_dim = args.head_dim
    config.attention_dropout = 0.0
    config.attention_bias = bool(args.attention_bias)
    config.mlp_bias = bool(args.mlp_bias)
    config.proper_scaling = bool(args.proper_scaling)
    config.attention_scale_exp = 1.0
    config.depth_alpha = float(args.depth_alpha)
    config.beta0 = 1.0
    config.initializer_range = float(args.initializer_range)
    config.output_mult = float(args.output_mult)
    config.base_hidden_size = args.base_hidden_size
    config.base_intermediate_size = args.mlp_ratio * args.base_hidden_size
    config.base_num_hidden_layers = args.base_num_hidden_layers
    return config


def build_trial_configs(args) -> list[TrialConfig]:
    widths = parse_int_csv(args.widths)
    depths = parse_int_csv(args.depths)
    fixed_hidden_size = int(args.fixed_hidden_size or args.base_hidden_size)

    configs = []
    if args.sweep == "width":
        for hidden_size in widths:
            configs.append(
                make_trial_config(sweep="width", hidden_size=hidden_size, depth=args.fixed_depth, head_dim=args.head_dim)
            )
    elif args.sweep == "depth":
        for depth in depths:
            configs.append(
                make_trial_config(sweep="depth", hidden_size=fixed_hidden_size, depth=depth, head_dim=args.head_dim)
            )
    elif args.sweep == "both":
        for hidden_size in widths:
            configs.append(
                make_trial_config(sweep="width", hidden_size=hidden_size, depth=args.fixed_depth, head_dim=args.head_dim)
            )
        for depth in depths:
            configs.append(
                make_trial_config(sweep="depth", hidden_size=fixed_hidden_size, depth=depth, head_dim=args.head_dim)
            )
    else:
        for hidden_size in widths:
            for depth in depths:
                configs.append(make_trial_config(sweep="grid", hidden_size=hidden_size, depth=depth, head_dim=args.head_dim))
    return configs


def make_trial_config(*, sweep: str, hidden_size: int, depth: int, head_dim: int) -> TrialConfig:
    if hidden_size % head_dim != 0:
        raise ValueError(f"hidden_size={hidden_size} must be divisible by head_dim={head_dim}")
    if depth <= 0:
        raise ValueError("depth must be positive")
    return TrialConfig(sweep=sweep, hidden_size=hidden_size, depth=depth, num_attention_heads=hidden_size // head_dim)


def sample_batch(*, batch_size: int, seq_len: int, vocab_size: int, generator: torch.Generator, device: torch.device):
    usable_vocab = max(vocab_size - 2, 8)
    start = torch.randint(0, usable_vocab, (batch_size, 1), generator=generator, dtype=torch.long)
    max_step = min(usable_vocab, 8)
    step = torch.randint(1, max_step, (batch_size, 1), generator=generator, dtype=torch.long)
    positions = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    sequence = (start + step * positions) % usable_vocab
    sequence = sequence + 2
    return sequence.to(device)


def resolve_text_files(patterns: list[str]) -> list[Path]:
    files = []
    for pattern in patterns:
        matches = [Path(match).resolve() for match in glob.glob(pattern, recursive=True)]
        if matches:
            files.extend(matches)
            continue
        candidate = Path(pattern).expanduser().resolve()
        if candidate.is_file():
            files.append(candidate)
    deduped = []
    seen = set()
    for path in sorted(files):
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return deduped


def build_text_dataset_from_corpus(
    *,
    corpus_text: str,
    args,
    source_files: tuple[str, ...],
    kind: str,
    description: str,
) -> TextDataset:
    if args.max_corpus_chars > 0:
        corpus_text = corpus_text[: int(args.max_corpus_chars)]

    corpus_bytes = list(corpus_text.encode("utf-8"))
    min_required = max(4 * args.seq_len, args.seq_len + args.batch_size + 1)
    if len(corpus_bytes) < min_required:
        raise ValueError(
            f"Loaded corpus is too small ({len(corpus_bytes)} bytes). "
            f"Need at least {min_required} bytes for seq_len={args.seq_len}."
        )

    val_fraction = float(args.val_fraction)
    if not 0.0 < val_fraction < 0.5:
        raise ValueError("--val-fraction must be between 0 and 0.5")

    split_idx = int(len(corpus_bytes) * (1.0 - val_fraction))
    split_idx = max(split_idx, 2 * args.seq_len)
    split_idx = min(split_idx, len(corpus_bytes) - 2 * args.seq_len)
    if split_idx <= 0 or split_idx >= len(corpus_bytes):
        raise ValueError("Could not create a non-empty train/validation split from the loaded corpus.")

    train_tokens = torch.tensor(corpus_bytes[:split_idx], dtype=torch.long)
    val_tokens = torch.tensor(corpus_bytes[split_idx:], dtype=torch.long)
    if train_tokens.numel() <= args.seq_len or val_tokens.numel() <= args.seq_len:
        raise ValueError("Train or validation token stream is too short for the requested seq_len.")

    print(
        f"Loaded {description}: "
        f"{train_tokens.numel()} train bytes, {val_tokens.numel()} val bytes"
    )
    return TextDataset(
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        vocab_size=256,
        source_files=source_files,
        kind=kind,
    )


def load_tiny_shakespeare_dataset(args) -> TextDataset:
    data_path = args.tiny_shakespeare_path.expanduser().resolve()
    if data_path.is_file():
        corpus_text = data_path.read_text(encoding="utf-8", errors="ignore")
    else:
        if not args.download_tiny_shakespeare:
            raise FileNotFoundError(
                f"Could not find Tiny Shakespeare at {data_path}. "
                "Pass --download-tiny-shakespeare or provide --tiny-shakespeare-path."
            )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(TINY_SHAKESPEARE_URL, timeout=30) as response:
                corpus_bytes = response.read()
        except (OSError, TimeoutError, urllib.error.URLError) as error:
            raise RuntimeError(
                "Could not download Tiny Shakespeare. "
                f"Place the corpus at {data_path} or pass --tiny-shakespeare-path."
            ) from error
        data_path.write_bytes(corpus_bytes)
        corpus_text = corpus_bytes.decode("utf-8", errors="ignore")

    return build_text_dataset_from_corpus(
        corpus_text=corpus_text,
        args=args,
        source_files=(str(data_path),),
        kind=TINY_SHAKESPEARE_DATASET_KIND,
        description=f"Tiny Shakespeare byte corpus from {data_path}",
    )


def load_real_text_dataset(args) -> TextDataset:
    text_files = resolve_text_files(args.text_globs)
    if not text_files:
        raise FileNotFoundError(
            "Could not find any text files for --text-globs. "
            f"Patterns were: {args.text_globs}"
        )

    chunks = []
    char_budget = int(args.max_corpus_chars)
    for path in text_files:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        if char_budget > 0:
            remaining = char_budget - sum(len(chunk) for chunk in chunks)
            if remaining <= 0:
                break
            text = text[:remaining]
        chunks.append(text)
        if char_budget > 0 and sum(len(chunk) for chunk in chunks) >= char_budget:
            break

    corpus_text = "\n\n".join(chunks)
    return build_text_dataset_from_corpus(
        corpus_text=corpus_text,
        args=args,
        source_files=tuple(str(path) for path in text_files),
        kind=LOCAL_TEXT_DATASET_KIND,
        description=f"local next-token corpus from {len(text_files)} files",
    )


def format_hex_sequence(values: list[int]) -> str:
    return " ".join(f"{value:02x}" for value in values)


def rotate_left(values: list[int], amount: int) -> list[int]:
    amount = amount % len(values)
    return values[amount:] + values[:amount]


def pair_add_mod(values: list[int], modulus: int) -> list[int]:
    return [(left + right) % modulus for left, right in zip(values[:-1], values[1:])]


def weighted_checksum(values: list[int], modulus: int) -> int:
    return sum((index + 1) * value for index, value in enumerate(values)) % modulus


def make_synthetic_reasoning_record(record_index: int, rng: np.random.Generator) -> str:
    alphabet_size = 64
    seq_len = int(rng.integers(24, 41))
    values = rng.integers(0, alphabet_size, size=seq_len).tolist()
    shift = int(rng.integers(1, 8))
    rotate_by = int(rng.integers(3, min(12, seq_len)))
    mask = int(rng.integers(1, alphabet_size))

    mapped = [(value + shift) % alphabet_size for value in values]
    xored = [value ^ mask for value in values]
    pairs = pair_add_mod(values, alphabet_size)
    checksum = weighted_checksum(values, 251)

    keys = rng.choice(np.arange(seq_len), size=8, replace=False).tolist()
    key_rows = [f"k{index:02d}={values[position]:02x}" for index, position in enumerate(keys)]
    lookup_order = rng.permutation(len(keys)).tolist()
    lookup_values = [values[keys[index]] for index in lookup_order]

    return "\n".join(
        [
            f"<record {record_index:06d}>",
            f"source: {format_hex_sequence(values)}",
            f"copy: {format_hex_sequence(values)}",
            f"reverse: {format_hex_sequence(list(reversed(values)))}",
            f"rotate_left_{rotate_by:02d}: {format_hex_sequence(rotate_left(values, rotate_by))}",
            f"add_{shift:02d}_mod_64: {format_hex_sequence(mapped)}",
            f"xor_{mask:02x}: {format_hex_sequence(xored)}",
            f"pair_add_mod_64: {format_hex_sequence(pairs)}",
            f"checksum_mod_251: {checksum:03d}",
            "bindings: " + "; ".join(key_rows),
            "lookup_order: " + " ".join(f"k{index:02d}" for index in lookup_order),
            "lookup_values: " + format_hex_sequence(lookup_values),
            f"</record {record_index:06d}>",
            "",
        ]
    )


def make_synthetic_corpus(*, target_chars: int, seed: int, start_index: int) -> str:
    rng = np.random.default_rng(seed)
    records = []
    total_chars = 0
    record_index = start_index
    while total_chars < target_chars:
        record = make_synthetic_reasoning_record(record_index, rng)
        records.append(record)
        total_chars += len(record) + 1
        record_index += 1
    return "\n".join(records)


def load_synthetic_reasoning_dataset(args) -> TextDataset:
    val_fraction = float(args.val_fraction)
    if not 0.0 < val_fraction < 0.5:
        raise ValueError("--val-fraction must be between 0 and 0.5")

    min_required = max(4 * args.seq_len, args.seq_len + args.batch_size + 1)
    total_chars = max(int(args.max_corpus_chars), 20 * min_required)
    train_chars = max(int(total_chars * (1.0 - val_fraction)), 2 * min_required)
    val_chars = max(total_chars - train_chars, 2 * min_required)

    train_text = make_synthetic_corpus(
        target_chars=train_chars,
        seed=args.seed + 3101,
        start_index=0,
    )
    val_text = make_synthetic_corpus(
        target_chars=val_chars,
        seed=args.seed + 9109,
        start_index=10_000_000,
    )

    train_tokens = torch.tensor(list(train_text.encode("utf-8")), dtype=torch.long)
    val_tokens = torch.tensor(list(val_text.encode("utf-8")), dtype=torch.long)
    if train_tokens.numel() <= args.seq_len or val_tokens.numel() <= args.seq_len:
        raise ValueError("Synthetic train or validation stream is too short for the requested seq_len.")

    print(
        "Loaded synthetic reasoning byte corpus: "
        f"{train_tokens.numel()} train bytes, {val_tokens.numel()} val bytes"
    )
    return TextDataset(
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        vocab_size=256,
        source_files=(f"{HARD_DATASET_KIND}:seed={args.seed}",),
        kind=HARD_DATASET_KIND,
    )


def load_dataset(args) -> TextDataset:
    if args.dataset_kind == TINY_SHAKESPEARE_DATASET_KIND:
        return load_tiny_shakespeare_dataset(args)
    if args.dataset_kind == LOCAL_TEXT_DATASET_KIND:
        return load_real_text_dataset(args)
    if args.dataset_kind == HARD_DATASET_KIND:
        return load_synthetic_reasoning_dataset(args)
    raise ValueError(f"Unknown dataset kind: {args.dataset_kind}")


def sample_text_batch(*, token_buffer: torch.Tensor, batch_size: int, seq_len: int, generator: torch.Generator, device: torch.device):
    max_start = token_buffer.numel() - seq_len
    if max_start <= 0:
        raise ValueError("Token buffer is too short for the requested seq_len.")
    starts = torch.randint(0, max_start, (batch_size,), generator=generator, dtype=torch.long)
    offsets = starts.unsqueeze(1) + torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    batch = token_buffer[offsets]
    return batch.to(device)


def build_validation_batches(args, device: torch.device, dataset: TextDataset):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed + 2026)
    return [
        sample_text_batch(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            token_buffer=dataset.val_tokens,
            generator=generator,
            device=device,
        )
        for _ in range(args.val_batches)
    ]


def causal_lm_loss(model, input_ids: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=input_ids, use_cache=False).logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))


@torch.no_grad()
def evaluate_validation(model, val_batches: list[torch.Tensor]) -> float:
    model.eval()
    losses = []
    for batch in val_batches:
        loss = causal_lm_loss(model, batch)
        if not torch.isfinite(loss).item():
            model.train()
            return float("nan")
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def trial_seed(args, trial: TrialConfig) -> int:
    return int(args.seed + 97 * trial.hidden_size + 389 * trial.depth)


def build_trial_row(args, trial: TrialConfig, eta0: float, dataset: TextDataset) -> dict:
    src_dir = args.src_dir.resolve()
    return {
        "sweep": trial.sweep,
        "hidden_size": trial.hidden_size,
        "depth": trial.depth,
        "num_attention_heads": trial.num_attention_heads,
        "head_dim": args.head_dim,
        "base_hidden_size": args.base_hidden_size,
        "base_num_hidden_layers": args.base_num_hidden_layers,
        "proper_scaling": bool(args.proper_scaling),
        "depth_alpha": float(args.depth_alpha),
        "output_mult": float(args.output_mult),
        "initializer_range": float(args.initializer_range),
        "eta0": float(eta0),
        "wd0": float(args.wd0),
        "adam_eps_base": float(args.adam_eps_base),
        "steps": int(args.steps),
        "eval_every": int(args.eval_every),
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "vocab_size": int(dataset.vocab_size),
        "dataset_kind": dataset.kind,
        "dataset_num_files": len(dataset.source_files),
        "dataset_train_tokens": int(dataset.train_tokens.numel()),
        "dataset_val_tokens": int(dataset.val_tokens.numel()),
        "grad_clip": float(args.grad_clip),
        "src_dir": str(src_dir),
        "modeling_llama_path": str(src_dir / "modeling_llama.py"),
        "pretrain_path": str(src_dir / "pretrain.py"),
        "trial_seed": trial_seed(args, trial),
    }


def collect_param_group_rows(groups, base_row: dict):
    rows = []
    for group in groups:
        group_name = str(group.get("group_name", ""))
        rows.append(
            {
                **base_row,
                "group_name": group_name,
                "group_role": group_name.split(":", 1)[0] if ":" in group_name else group_name,
                "lr": float(group["lr"]),
                "weight_decay": float(group["weight_decay"]),
                "eps": float(group.get("eps", float("nan"))),
                "num_parameters": int(sum(parameter.numel() for parameter in group["params"])),
            }
        )
    return rows


def add_hidden_matrix_summary(summary_row: dict, groups):
    hidden_matrix_groups = [group for group in groups if str(group.get("group_name", "")).startswith("hidden_matrix:")]
    if not hidden_matrix_groups:
        summary_row["hidden_matrix_lr_min"] = float("nan")
        summary_row["hidden_matrix_lr_max"] = float("nan")
        summary_row["hidden_matrix_weight_decay_min"] = float("nan")
        summary_row["hidden_matrix_weight_decay_max"] = float("nan")
        return

    summary_row["hidden_matrix_lr_min"] = float(min(group["lr"] for group in hidden_matrix_groups))
    summary_row["hidden_matrix_lr_max"] = float(max(group["lr"] for group in hidden_matrix_groups))
    summary_row["hidden_matrix_weight_decay_min"] = float(min(group["weight_decay"] for group in hidden_matrix_groups))
    summary_row["hidden_matrix_weight_decay_max"] = float(max(group["weight_decay"] for group in hidden_matrix_groups))


def make_diverged_summary(
    base_row: dict,
    *,
    step: int,
    reason: str,
    last_finite_train_loss: float,
    last_finite_val_loss: float,
    last_grad_norm: float,
):
    return {
        **base_row,
        "diverged": True,
        "diverged_step": int(step),
        "divergence_reason": reason,
        "final_train_loss": float("nan"),
        "final_val_loss": float("nan"),
        "best_val_loss": float("nan"),
        "best_step": float("nan"),
        "last_finite_train_loss": last_finite_train_loss,
        "last_finite_val_loss": last_finite_val_loss,
        "last_grad_norm": last_grad_norm,
    }


def run_trial(
    args,
    trial: TrialConfig,
    eta0: float,
    modeling_module,
    pretrain_module,
    device: torch.device,
    val_batches,
    dataset: TextDataset,
):
    config_seed = trial_seed(args, trial)
    base_row = build_trial_row(args, trial, eta0, dataset)

    set_seed(config_seed)
    config = build_config(args, trial)
    config.vocab_size = dataset.vocab_size
    model = modeling_module.LlamaForCausalLM(config).to(device)

    if bool(getattr(config, "proper_scaling", False)):
        groups = pretrain_module.build_completep_adamw_param_groups(
            model,
            lr_base=float(eta0),
            wd_base=float(args.wd0),
            eps_base=float(args.adam_eps_base),
        )
    else:
        groups = [
            {
                "params": [param for param in model.parameters() if param.requires_grad],
                "lr": float(eta0),
                "weight_decay": float(args.wd0),
                "eps": float(args.adam_eps_base),
                "group_name": "adamw:all_trainable_parameters",
            }
        ]
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    param_group_rows = collect_param_group_rows(groups, base_row)
    add_hidden_matrix_summary(base_row, groups)

    train_generator = torch.Generator(device="cpu")
    train_generator.manual_seed(config_seed + 1000)

    final_train_loss = float("nan")
    final_val_loss = float("nan")
    best_val_loss = float("inf")
    best_step = None
    last_finite_train_loss = float("nan")
    last_finite_val_loss = float("nan")
    last_grad_norm = float("nan")

    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch = sample_text_batch(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            token_buffer=dataset.train_tokens,
            generator=train_generator,
            device=device,
        )
        loss = causal_lm_loss(model, batch)
        if not torch.isfinite(loss).item():
            summary = make_diverged_summary(
                base_row,
                step=step,
                reason="nonfinite_train_loss",
                last_finite_train_loss=last_finite_train_loss,
                last_finite_val_loss=last_finite_val_loss,
                last_grad_norm=last_grad_norm,
            )
            cleanup_trial(model, optimizer)
            return summary, param_group_rows

        loss_value = float(loss.item())
        if math.isfinite(loss_value):
            last_finite_train_loss = loss_value
        if loss_value > args.divergence_loss_threshold:
            summary = make_diverged_summary(
                base_row,
                step=step,
                reason="loss_threshold",
                last_finite_train_loss=last_finite_train_loss,
                last_finite_val_loss=last_finite_val_loss,
                last_grad_norm=last_grad_norm,
            )
            cleanup_trial(model, optimizer)
            return summary, param_group_rows

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        grad_norm_value = float(grad_norm.item())
        last_grad_norm = grad_norm_value
        if not torch.isfinite(grad_norm).item():
            summary = make_diverged_summary(
                base_row,
                step=step,
                reason="nonfinite_grad_norm",
                last_finite_train_loss=last_finite_train_loss,
                last_finite_val_loss=last_finite_val_loss,
                last_grad_norm=last_grad_norm,
            )
            cleanup_trial(model, optimizer)
            return summary, param_group_rows

        optimizer.step()
        final_train_loss = loss_value

        should_eval = (step % args.eval_every == 0) or (step == args.steps)
        if should_eval:
            val_loss = evaluate_validation(model, val_batches)
            if not math.isfinite(val_loss):
                summary = make_diverged_summary(
                    base_row,
                    step=step,
                    reason="nonfinite_val_loss",
                    last_finite_train_loss=last_finite_train_loss,
                    last_finite_val_loss=last_finite_val_loss,
                    last_grad_norm=last_grad_norm,
                )
                cleanup_trial(model, optimizer)
                return summary, param_group_rows

            final_val_loss = val_loss
            last_finite_val_loss = val_loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step

    summary = {
        **base_row,
        "diverged": False,
        "diverged_step": float("nan"),
        "divergence_reason": "",
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else float("nan"),
        "best_step": best_step if best_step is not None else float("nan"),
        "last_finite_train_loss": last_finite_train_loss,
        "last_finite_val_loss": last_finite_val_loss,
        "last_grad_norm": last_grad_norm,
    }
    cleanup_trial(model, optimizer)
    return summary, param_group_rows


def cleanup_trial(model, optimizer):
    del optimizer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_run_metadata(args, eta_values: list[float], trial_configs: list[TrialConfig], output_dir: Path, dataset: TextDataset):
    src_dir = args.src_dir.resolve()
    metadata = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "code": {
            "modeling_llama": str(src_dir / "modeling_llama.py"),
            "pretrain": str(src_dir / "pretrain.py"),
            "optimizer_groups": "pretrain.build_completep_adamw_param_groups when proper_scaling=true; standard AdamW otherwise",
            "model_class": "modeling_llama.LlamaForCausalLM",
        },
        "eta0_values": [float(value) for value in eta_values],
        "dataset": {
            "kind": dataset.kind,
            "vocab_size": dataset.vocab_size,
            "num_files": len(dataset.source_files),
            "train_tokens": int(dataset.train_tokens.numel()),
            "val_tokens": int(dataset.val_tokens.numel()),
            "source_files": list(dataset.source_files),
        },
        "trial_configs": [
            {
                "sweep": trial.sweep,
                "hidden_size": int(trial.hidden_size),
                "depth": int(trial.depth),
                "num_attention_heads": int(trial.num_attention_heads),
            }
            for trial in trial_configs
        ],
    }
    (output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2))


def main():
    args = apply_three_hour_preset(apply_quick_preset(parse_args()))
    if args.dataset_kind is None:
        args.dataset_kind = DEFAULT_DATASET_KIND
    device = resolve_device(args.device)
    describe_device(device)
    output_dir = prepare_output_dir(args.output_dir.expanduser().resolve(), args.overwrite)
    args.output_dir = output_dir

    eta_values = parse_lr_grid(args)
    trial_configs = build_trial_configs(args)
    dataset = load_dataset(args)
    modeling_module, pretrain_module = import_src_modules(args.src_dir)
    save_run_metadata(args, eta_values, trial_configs, output_dir, dataset)

    val_batches = build_validation_batches(args, device, dataset)

    summary_rows = []
    param_group_rows = []
    total_trials = len(trial_configs) * len(eta_values)
    completed_trials = 0

    for trial in trial_configs:
        for eta0 in eta_values:
            completed_trials += 1
            print(
                f"[{completed_trials}/{total_trials}] sweep={trial.sweep} "
                f"hidden_size={trial.hidden_size} depth={trial.depth} eta0={eta0:.6g}"
            )
            summary, group_rows = run_trial(
                args=args,
                trial=trial,
                eta0=float(eta0),
                modeling_module=modeling_module,
                pretrain_module=pretrain_module,
                device=device,
                val_batches=val_batches,
                dataset=dataset,
            )
            summary_rows.append(summary)
            param_group_rows.extend(group_rows)

    summary_df = pd.DataFrame(summary_rows).sort_values(["sweep", "hidden_size", "depth", "eta0"])
    param_group_df = pd.DataFrame(param_group_rows).sort_values(["sweep", "hidden_size", "depth", "eta0", "group_name"])

    summary_path = output_dir / "summary.csv"
    param_group_path = output_dir / "param_groups.csv"
    summary_df.to_csv(summary_path, index=False)
    param_group_df.to_csv(param_group_path, index=False)

    plot_summary(
        summary_df=summary_df,
        output_dir=output_dir / "plots",
        divergence_plot_multiplier=args.divergence_plot_multiplier,
    )

    print(f"\nSaved summary to: {summary_path}")
    print(f"Saved parameter groups to: {param_group_path}")
    print(f"Saved plots to: {output_dir / 'plots'}")


if __name__ == "__main__":
    main()
