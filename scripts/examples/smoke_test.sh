#!/usr/bin/env bash
# End-to-end smoke test on one GPU, without SLURM or W&B (a few minutes): a tiny CompleteP model
# (width 256, depth 2) goes through all three stages on GSM8k-Aug -- pretraining on the question
# text, SFT, and a few GRPO steps. It checks the installation and the pipeline plumbing; the
# resulting numbers are meaningless.
#
# Requires data/gsm8k-aug (python scripts/prepare_gsm8k_aug.py --out_dir data/gsm8k-aug) and the
# meta-llama/Llama-3.2-1B tokenizer and config (gated on the Hugging Face Hub).
#
# Usage:  ./scripts/examples/smoke_test.sh            # set PYTHON=/path/to/python to pick an interpreter

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export num_gpus=1 report_to=none WANDB_MODE=disabled
OUT="${OUT:-outputs/smoke_test}"
DATA="${DATA:-data/gsm8k-aug}"

echo "===== 1/3 pretrain ====="
model_name_or_path=llama from_pretrained=False proper_scaling=True \
set_hidden_size=256 set_num_hidden_layers=2 mlp_ratio=4 \
data_mode=text text_column=question dataset_path="$DATA/train" \
max_seq_length=512 max_steps=40 per_device_train_batch_size=16 total_batch_size=16 \
learning_rate=1e-3 warmup_steps=5 logging_steps=10 eval_steps=20 save_steps=40 \
eval_holdout_size=200 output_dir="$OUT/pretrain" \
  bash scripts/run_pretrain.sh

echo "===== 2/3 SFT ====="
model_name_or_path="$OUT/pretrain" tokenizer_name_or_path="$OUT/pretrain" from_pretrained=True proper_scaling=True \
dataset_name=zen-E/GSM8k-Aug dataset_path="$DATA/train" eval_dataset_path="$DATA/test" steps_column=cot \
max_seq_length=512 max_new_tokens=64 max_steps=40 per_device_train_batch_size=32 total_batch_size=32 \
per_device_eval_batch_size=32 max_eval_samples=32 \
learning_rate=1e-3 warmup_steps=5 logging_steps=10 eval_steps=20 save_steps=40 save_total_limit=1 \
output_dir="$OUT/sft" \
  bash scripts/run_finetune.sh

echo "===== 3/3 GRPO ====="
# sft_candidates + an alias path exercise the best-SFT selection used by chained sweeps.
model_name_or_path="$OUT/sft_best" sft_candidates="$OUT/sft" proper_scaling=True \
dataset_name=zen-E/GSM8k-Aug dataset_path="$DATA/train" eval_holdout_size=64 \
reward_mode=gsm8k prompt_template_path=scripts/config/prompt_templates.json prompt_template_key=gsm8k_qa \
num_generations=8 per_device_train_batch_size=8 total_batch_size=16 \
max_prompt_length=512 max_completion_length=64 \
learning_rate=0.0001220703125 max_steps=4 warmup_steps=1 logging_steps=1 \
eval_steps=2 save_steps=100 log_samples_every=0 \
output_dir="$OUT/grpo" \
  bash scripts/run_grpo.sh

echo "===== smoke test passed: $OUT ====="
