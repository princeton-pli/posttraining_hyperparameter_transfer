#!/usr/bin/env bash
#SBATCH --job-name=finetune
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=10
#SBATCH --mem-per-gpu=60G
#SBATCH --gres=gpu:2
#SBATCH --time=8:00:00
#SBATCH --output=outputs/slurm/finetune-%j.out
#SBATCH --error=outputs/slurm/finetune-%j.err
# Cluster-specific options (--account, --partition, --qos) are not set here: pass them on the
# sbatch command line, or through SBATCH_ARGS when submitting with scripts/submit_finetune.sh.

set -eo pipefail
# W&B logging is on by default; set report_to=none to disable it. On compute nodes without
# internet access, export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline before submitting.
export WANDB_MODE="${WANDB_MODE:-online}"

# ============================================================================
# PATHS AND SETUP
# ============================================================================

REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

num_gpus=${num_gpus:-$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)}
echo "[INFO] Number of GPUs: $num_gpus"

PYTHON="${PYTHON:-python}"

master_port=${master_port:-$(${PYTHON} -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')}

# ============================================================================
# MODEL
# ============================================================================

# Finetune a properly-scaled checkpoint produced by pretrain.py:
#   model_name_or_path=<ckpt dir>, from_pretrained=True, tokenizer_name_or_path=<ckpt dir>
# Or train from scratch with model_name_or_path="llama", from_pretrained=False.
model_name_or_path=${model_name_or_path:-"llama"}
tokenizer_name_or_path=${tokenizer_name_or_path:-"meta-llama/Llama-3.2-1B"}
from_pretrained=${from_pretrained:-False}
num_hidden_layers=${num_hidden_layers:-""}
resume_from_checkpoint=${resume_from_checkpoint:-""}

# ModelArguments (custom Llama / CompleteP scaling). Used when from_pretrained=False
# with model_name_or_path="llama"; ignored when loading a scaled checkpoint (its
# config already carries these). Leave blank to use dataclass defaults.
# Forwarded only when explicitly set (e.g. via sweep yaml); an explicit value
# overrides the checkpoint config's proper_scaling, unset defers to it.
proper_scaling=${proper_scaling:-""}
depth_alpha=${depth_alpha:-""}
output_mult=${output_mult:-""}
base_hidden_size=${base_hidden_size:-""}
base_num_hidden_layers=${base_num_hidden_layers:-""}
base_intermediate_size=${base_intermediate_size:-""}
template_config=${template_config:-""}
set_hidden_size=${set_hidden_size:-""}
set_intermediate_size=${set_intermediate_size:-""}
mlp_ratio=${mlp_ratio:-""}
set_num_hidden_layers=${set_num_hidden_layers:-""}
set_num_attention_heads=${set_num_attention_heads:-""}

# ============================================================================
# DATASET
# ============================================================================

# dataset_name selects the data AND (via task=auto / eval_answer_style=auto)
# the task + eval answer-extraction style:
#   *gsm8k*           -> math task, question/answer, '####' extraction
#   *numina* / *math* -> math task, problem/solution, '\boxed{}' extraction
#   *wikisql*         -> wikisql task (text-to-SQL, exact-match SQL accuracy)
dataset_name=${dataset_name:-"openai/gsm8k"}

# Task flag forwarded to src/finetune.py (see src/components/tasks).
# "auto" derives the task from dataset_name; the wikisql case below sets it
# explicitly since WikiSQL loads from local dataset_path splits.
task=${task:-""}

# Auto-apply dataset-specific defaults (case-insensitive). Only fills values the
# caller hasn't set; explicit overrides win.
dataset_name_lc=$(echo "${dataset_name}" | tr '[:upper:]' '[:lower:]')
case "${dataset_name_lc}" in
    *numina*|*math*)
        : "${question_column:=problem}"
        : "${answer_column:=solution}"
        : "${max_seq_length:=1024}"
        : "${max_new_tokens:=512}"
        : "${eval_holdout_size:=500}"
        : "${dataset_split:=train}"
        : "${eval_split:=test}"
        dataset_config="default"
        ;;
    *gsm8k-aug*|*gsm8k_aug*)
        # GSM8k-Aug (zen-E/GSM8k-Aug): question / cot (steps) / answer (number).
        # steps_column=cot -> completion is "<cot> #### <answer>".
        : "${question_column:=question}"
        : "${answer_column:=answer}"
        : "${steps_column:=cot}"
        : "${max_seq_length:=512}"
        : "${max_new_tokens:=256}"
        : "${dataset_split:=train}"
        : "${eval_split:=test}"
        dataset_config=""
        ;;
    *gsm8k*)
        : "${question_column:=question}"
        : "${answer_column:=answer}"
        : "${max_seq_length:=512}"
        : "${max_new_tokens:=256}"
        : "${dataset_split:=train}"
        : "${eval_split:=test}"
        : "${dataset_config:=main}"
        ;;
    *wikisql*)
        # WikiSQL (Salesforce/wikisql): the hub repo is script-based and cannot
        # be loaded with datasets>=3, so train/eval come from local splits made
        # by `python scripts/prepare_wikisql.py --out_dir data/wikisql`.
        : "${task:=wikisql}"
        : "${dataset_path:=data/wikisql/train}"
        : "${eval_dataset_path:=data/wikisql/validation}"
        : "${max_seq_length:=512}"
        : "${max_new_tokens:=128}"
        : "${dataset_split:=train}"
        : "${eval_split:=validation}"
        dataset_config=""
        ;;
    *kodcode*)
        # KodCode coding SFT (KodCode/KodCode-Light-RL-10K): question ->
        # r1_solution, easy-difficulty rows only (filtered by the kodcode
        # task). Only a train split exists, so eval comes from a holdout.
        # Generation eval executes each row's pytest `test` suite against the
        # generated code (needs pytest in the training env). Easy-row token
        # p99: prompt+solution 969, solution 377.
        : "${task:=kodcode}"
        : "${question_column:=question}"
        : "${answer_column:=r1_solution}"
        : "${max_seq_length:=1024}"
        : "${max_new_tokens:=512}"
        : "${eval_holdout_size:=500}"
        : "${dataset_split:=train}"
        : "${eval_split:=train}"
        dataset_config=""
        ;;
    *if_multi_constraints*|*ifeval*)
        # Verified IF SFT data: prompt/response pairs joined with ground_truth
        # constraints by `python scripts/prepare_if_sft.py --out_dir data/if_sft`.
        # max_seq_length / max_new_tokens match the GRPO IF settings
        # (max_prompt_length 512 + max_completion_length 1024).
        : "${task:=if}"
        : "${dataset_path:=data/if_sft/train}"
        : "${max_seq_length:=1536}"
        : "${max_new_tokens:=1024}"
        : "${eval_holdout_size:=500}"
        : "${dataset_split:=train}"
        dataset_config=""
        ;;
esac

task=${task:-"auto"}
dataset_path=${dataset_path:-""}
eval_dataset_path=${eval_dataset_path:-""}
dataset_config=${dataset_config-"main"}   # NOTE: `-` (not `:-`) preserves empty string
dataset_split=${dataset_split:-"train"}
eval_split=${eval_split:-"test"}
question_column=${question_column:-"question"}
answer_column=${answer_column:-"answer"}
steps_column=${steps_column:-""}
use_chat_template=${use_chat_template:-False}
eval_answer_style=${eval_answer_style:-"auto"}
eval_holdout_size=${eval_holdout_size:-""}
train_tokenized_cache=${train_tokenized_cache:-""}
eval_tokenized_cache=${eval_tokenized_cache:-""}
max_eval_samples=${max_eval_samples:--1}
num_proc=${num_proc:-4}

# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================

max_seq_length=${max_seq_length:-512}
max_new_tokens=${max_new_tokens:-256}
learning_rate=${learning_rate:-2e-5}
num_train_epochs=${num_train_epochs:-3}
max_steps=${max_steps:-3000}
per_device_train_batch_size=${per_device_train_batch_size:-16}
per_device_eval_batch_size=${per_device_eval_batch_size:-32}
total_batch_size=${total_batch_size:-128}
gradient_accumulation_steps="${gradient_accumulation_steps:-$((total_batch_size / num_gpus / per_device_train_batch_size))}"
warmup_steps=${warmup_steps:-200}
weight_decay=${weight_decay:-0.01}
logging_steps=${logging_steps:-50}
eval_strategy=${eval_strategy:-steps}
eval_steps=${eval_steps:-500}
save_strategy=${save_strategy:-steps}
save_steps=${save_steps:-1000}
save_total_limit=${save_total_limit:-4}
seed=${seed:-42}
min_lr_rate=${min_lr_rate:-0.1}
gradient_checkpointing=${gradient_checkpointing:-True}

# ============================================================================
# OUTPUT CONFIGURATION
# ============================================================================

model_slug=$(echo "${model_name_or_path}" | sed 's|.*/||')
ds_slug=$(echo "${dataset_name}" | sed 's|.*/||')
run_name_postfix=${run_name_postfix:-""}
run_name=${run_name:-"finetune_${model_slug}_${ds_slug}_lr${learning_rate}${run_name_postfix:+_${run_name_postfix}}"}
output_dir=${output_dir:-"outputs/${run_name}"}
output_file="${output_dir}/train.log"
project_name=${project_name:-"math-finetune"}
report_to=${report_to:-"wandb"}

mkdir -p "${output_dir}" outputs/slurm

# ============================================================================
# BUILD OPTIONAL ARGS
# ============================================================================

OPTIONAL_ARGS=""
[ "$num_gpus" -gt 1 ]               && OPTIONAL_ARGS="${OPTIONAL_ARGS} --disable_tqdm True"
[ -n "${tokenizer_name_or_path}" ]  && OPTIONAL_ARGS="${OPTIONAL_ARGS} --tokenizer_name_or_path ${tokenizer_name_or_path}"
[ -n "${num_hidden_layers}" ]       && OPTIONAL_ARGS="${OPTIONAL_ARGS} --num_hidden_layers ${num_hidden_layers}"
[ -n "${resume_from_checkpoint}" ]  && OPTIONAL_ARGS="${OPTIONAL_ARGS} --resume_from_checkpoint ${resume_from_checkpoint}"
[ -n "${dataset_path}" ]            && OPTIONAL_ARGS="${OPTIONAL_ARGS} --dataset_path ${dataset_path}"
[ -n "${dataset_name}" ]            && OPTIONAL_ARGS="${OPTIONAL_ARGS} --dataset_name ${dataset_name}"
[ -n "${dataset_config}" ]          && OPTIONAL_ARGS="${OPTIONAL_ARGS} --dataset_config ${dataset_config}"
[ -n "${eval_dataset_path}" ]       && OPTIONAL_ARGS="${OPTIONAL_ARGS} --eval_dataset_path ${eval_dataset_path}"
[ -n "${eval_holdout_size}" ]       && OPTIONAL_ARGS="${OPTIONAL_ARGS} --eval_holdout_size ${eval_holdout_size}"
[ -n "${steps_column}" ]            && OPTIONAL_ARGS="${OPTIONAL_ARGS} --steps_column ${steps_column}"
[ -n "${train_tokenized_cache}" ]   && OPTIONAL_ARGS="${OPTIONAL_ARGS} --train_tokenized_cache ${train_tokenized_cache}"
[ -n "${eval_tokenized_cache}" ]    && OPTIONAL_ARGS="${OPTIONAL_ARGS} --eval_tokenized_cache ${eval_tokenized_cache}"

# ModelArguments forwarding (CompleteP scaling)
[ -n "${proper_scaling}" ]          && OPTIONAL_ARGS="${OPTIONAL_ARGS} --proper_scaling ${proper_scaling}"
[ -n "${depth_alpha}" ]             && OPTIONAL_ARGS="${OPTIONAL_ARGS} --depth_alpha ${depth_alpha}"
[ -n "${output_mult}" ]             && OPTIONAL_ARGS="${OPTIONAL_ARGS} --output_mult ${output_mult}"
[ -n "${base_hidden_size}" ]        && OPTIONAL_ARGS="${OPTIONAL_ARGS} --base_hidden_size ${base_hidden_size}"
[ -n "${base_num_hidden_layers}" ]  && OPTIONAL_ARGS="${OPTIONAL_ARGS} --base_num_hidden_layers ${base_num_hidden_layers}"
[ -n "${base_intermediate_size}" ]  && OPTIONAL_ARGS="${OPTIONAL_ARGS} --base_intermediate_size ${base_intermediate_size}"
[ -n "${template_config}" ]         && OPTIONAL_ARGS="${OPTIONAL_ARGS} --template_config ${template_config}"
[ -n "${set_hidden_size}" ]         && OPTIONAL_ARGS="${OPTIONAL_ARGS} --set_hidden_size ${set_hidden_size}"
[ -n "${set_intermediate_size}" ]   && OPTIONAL_ARGS="${OPTIONAL_ARGS} --set_intermediate_size ${set_intermediate_size}"
[ -n "${mlp_ratio}" ]               && OPTIONAL_ARGS="${OPTIONAL_ARGS} --mlp_ratio ${mlp_ratio}"
[ -n "${set_num_hidden_layers}" ]   && OPTIONAL_ARGS="${OPTIONAL_ARGS} --set_num_hidden_layers ${set_num_hidden_layers}"
[ -n "${set_num_attention_heads}" ] && OPTIONAL_ARGS="${OPTIONAL_ARGS} --set_num_attention_heads ${set_num_attention_heads}"

# Handle max_steps vs num_train_epochs
if [ "${max_steps}" -gt 0 ] 2>/dev/null; then
    STEP_ARGS="--max_steps ${max_steps}"
else
    STEP_ARGS="--num_train_epochs ${num_train_epochs}"
fi

# ============================================================================
# TRAINING COMMAND
# ============================================================================

echo "============================================================================"
echo "[INFO] SFT Finetuning (CompleteP scaling)"
echo "============================================================================"
echo "[INFO] Run name:           $run_name"
echo "[INFO] Model:              $model_name_or_path (from_pretrained=$from_pretrained)"
echo "[INFO] Task:               $task"
echo "[INFO] Dataset:            ${dataset_path:-${dataset_name}}${dataset_config:+ (${dataset_config})}"
echo "[INFO] Columns:            q=$question_column  a=$answer_column${steps_column:+  steps=$steps_column}"
echo "[INFO] Eval answer style:  $eval_answer_style"
echo "[INFO] Max seq length:     $max_seq_length   max_new_tokens: $max_new_tokens"
echo "[INFO] Learning rate:      $learning_rate"
echo "[INFO] Max steps:          $max_steps"
echo "[INFO] Batch size:         $per_device_train_batch_size x $gradient_accumulation_steps x $num_gpus"
echo "[INFO] Num GPUs:           $num_gpus"
echo "[INFO] Output dir:         $output_dir"
echo "============================================================================"

${PYTHON} -m torch.distributed.run \
    --standalone \
    --nproc_per_node=${num_gpus} \
    --master_port=${master_port} \
    src/finetune.py \
    --model_name_or_path ${model_name_or_path} \
    --from_pretrained ${from_pretrained} \
    --task ${task} \
    --dataset_split ${dataset_split} \
    --eval_split ${eval_split} \
    --question_column ${question_column} \
    --answer_column ${answer_column} \
    --use_chat_template ${use_chat_template} \
    --eval_answer_style ${eval_answer_style} \
    --max_seq_length ${max_seq_length} \
    --max_new_tokens ${max_new_tokens} \
    --max_eval_samples ${max_eval_samples} \
    --num_proc ${num_proc} \
    --output_dir ${output_dir} \
    --run_name ${run_name} \
    --do_train True \
    --do_eval True \
    --learning_rate ${learning_rate} \
    ${STEP_ARGS} \
    --per_device_train_batch_size ${per_device_train_batch_size} \
    --per_device_eval_batch_size ${per_device_eval_batch_size} \
    --gradient_accumulation_steps ${gradient_accumulation_steps} \
    --warmup_steps ${warmup_steps} \
    --weight_decay ${weight_decay} \
    --max_grad_norm 0 \
    --lr_scheduler_type cosine_with_min_lr \
    --lr_scheduler_kwargs "{\"min_lr_rate\": ${min_lr_rate}}" \
    --logging_steps ${logging_steps} \
    --eval_strategy ${eval_strategy} \
    --eval_steps ${eval_steps} \
    --save_strategy ${save_strategy} \
    --save_steps ${save_steps} \
    --save_total_limit ${save_total_limit} \
    --bf16 True \
    --gradient_checkpointing ${gradient_checkpointing} \
    --report_to ${report_to} \
    --remove_unused_columns False \
    --project_name ${project_name} \
    --seed ${seed} \
    ${OPTIONAL_ARGS} \
    2>&1 | tee "${output_file}"

echo "[INFO] Finished: $run_name"
