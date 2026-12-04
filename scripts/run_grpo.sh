#!/usr/bin/env bash
#SBATCH --job-name=grpo-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=10
#SBATCH --mem-per-gpu=60G
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --account=pli
#SBATCH --partition=pli-c
#SBATCH --output=outputs/slurm/grpo-%j.out
#SBATCH --error=outputs/slurm/grpo-%j.err

##SBATCH --qos=pli-cp

module load proxy/default
set -eo pipefail
export WANDB_MODE="online"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export LD_LIBRARY_PATH=/scratch/gpfs/CSES/ydong/miniforge3/lib:$LD_LIBRARY_PATH
# ============================================================================
# PATHS AND SETUP
# ============================================================================

REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

# mkdir -p outputs/slurm

num_gpus=${num_gpus:-$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)}
echo "[INFO] Number of GPUs: $num_gpus"

# PYTHON="${PYTHON:-$HOME/miniforge3/envs/posttrain/bin/python}"
PYTHON="${PYTHON:-$HOME/miniforge3/bin/python}"
master_port=${master_port:-$(${PYTHON} -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')}

# ============================================================================
# MODEL
# ============================================================================

model_name_or_path=${model_name_or_path:-"Qwen/Qwen2.5-1.5B-Instruct"}
# Default the tokenizer to the model checkpoint dir: pretrain.py saves the
# tokenizer alongside the model, and loading a *different* tokenizer (e.g. Qwen
# vs. Llama) causes a CUDA `indexSelectLargeIndex` assert when token IDs
# exceed the pretrained embedding table.
tokenizer_name_or_path=${tokenizer_name_or_path:-"${model_name_or_path}"}

# ============================================================================
# DATASET
# ============================================================================

dataset_path=${dataset_path:-""}
dataset_name=${dataset_name:-"AI-MO/NuminaMath-CoT"}

# Task flag forwarded to src/train_grpo.py (see src/components/tasks). "auto"
# derives the task from the dataset name/path; math/graph runs keep the legacy
# column/sep formatting, wikisql routes prompts + rewards through the Task.
task=${task:-""}

# Auto-apply dataset-specific column / config defaults for hub math datasets
# (case-insensitive). Only fills values the caller hasn't already set; explicit
# overrides win. Skipped when dataset_path is set (e.g. local graph data), since
# the case keys on the hub dataset_name only.
#   *numina* / *math* -> problem/solution, config "default", '\boxed{}' reward
#   *gsm8k*           -> question/answer,  config "main",    '####'     reward
#   *wikisql*         -> wikisql task, local splits from scripts/prepare_wikisql.py
#   *if_multi_constraints* / *ifeval* -> messages/ground_truth, 'if' constraint-checker reward
#   *kodcode*         -> kodcode task (easy rows only), unit-test-execution reward
if [ -z "${dataset_path}" ]; then
  dataset_name_lc=$(echo "${dataset_name}" | tr '[:upper:]' '[:lower:]')
  case "${dataset_name_lc}" in
    *if_multi_constraints*|*ifeval*)
        : "${prompt_column:=messages}"
        : "${solution_column:=ground_truth}"
        ;;
    *numina*|*math*)
        : "${prompt_column:=problem}"
        : "${solution_column:=solution}"
        : "${dataset_config:=default}"
        ;;
    *gsm8k*)
        : "${prompt_column:=question}"
        : "${solution_column:=answer}"
        : "${dataset_config:=main}"
        ;;
    *wikisql*)
        : "${task:=wikisql}"
        : "${dataset_path:=data/wikisql/train}"
        : "${eval_dataset_path:=data/wikisql/validation}"
        : "${max_prompt_length:=256}"
        : "${max_completion_length:=128}"
        ;;
    *kodcode*)
        # KodCode/KodCode-Light-RL-10K: the kodcode task keeps easy rows only,
        # prompts "Question: {question}\nAnswer:" (same prefix as kodcode SFT)
        # and rewards 1.0 iff the completion passes the row's pytest `test`
        # suite (pytest must be installed in the training env). Easy-row token
        # p99: question 685, r1_solution 377.
        # filter_prompt_length=False keeps the pre-split row set identical to
        # finetune.py's (6601 easy rows; the filter would drop 3 long prompts
        # and completely reshuffle the eval-holdout split), so SFT and GRPO
        # hold out the SAME eval rows. TRL 1.3.0 does not truncate prompts, so
        # the 3 long prompts (<= ~2k tokens) simply pass through.
        : "${task:=kodcode}"
        : "${prompt_column:=question}"
        : "${solution_column:=r1_solution}"
        : "${filter_prompt_length:=False}"
        : "${max_prompt_length:=1024}"
        : "${max_completion_length:=512}"
        ;;
  esac
fi
task=${task:-"auto"}

dataset_config=${dataset_config:-""}
dataset_split=${dataset_split:-"train"}
prompt_column=${prompt_column:-"question"}
solution_column=${solution_column:-"answer"}
steps_column=${steps_column:-""}
question_answer_sep=${question_answer_sep:-"##"}
prompt_template_path=${prompt_template_path:-""}
prompt_template_key=${prompt_template_key:-""}
filter_missing_solution=${filter_missing_solution:-True}
filter_prompt_length=${filter_prompt_length:-True}
train_tokenized_cache=${train_tokenized_cache:-""}
eval_tokenized_cache=${eval_tokenized_cache:-""}
num_proc=${num_proc:-4}
# Forwarded only when explicitly set (e.g. via sweep yaml); an explicit value
# overrides the checkpoint config's proper_scaling, unset defers to it.
proper_scaling=${proper_scaling:-""}

# ============================================================================
# GRPO HYPERPARAMETERS
# ============================================================================

beta=${beta:-0.0}
epsilon=${epsilon:-0.2}
epsilon_high=${epsilon_high:-""}
num_iterations=${num_iterations:-1}
scale_rewards=${scale_rewards:-group}
loss_type=${loss_type:-dapo}
importance_sampling_level=${importance_sampling_level:-token}
num_generations=${num_generations:-16}
generation_batch_size=${generation_batch_size:-""}
max_prompt_length=${max_prompt_length:-1024}
max_completion_length=${max_completion_length:-1024}
temperature=${temperature:-1.0}
top_p=${top_p:-1.0}
top_k=${top_k:-0}
min_p=${min_p:-""}
mask_truncated_completions=${mask_truncated_completions:-False}
step_reward_weight=${step_reward_weight:-0.0}
reward_mode=${reward_mode:-auto}
log_samples_every=${log_samples_every:-100}
log_samples_n=${log_samples_n:-10}

# ============================================================================
# vLLM (rollout generation)
# ============================================================================

use_vllm=${use_vllm:-False}
vllm_gpu_memory_utilization=${vllm_gpu_memory_utilization:-0.3}
vllm_tensor_parallel_size=${vllm_tensor_parallel_size:-1}

# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================

learning_rate=${learning_rate:-1e-5}
max_steps=${max_steps:-1000}
per_device_train_batch_size=${per_device_train_batch_size:-1}
# Eval generation batch per device (multiple of num_generations); empty = HF default 8, i.e. one prompt
# per device per batch, which makes generation-based evals very slow for large models.
per_device_eval_batch_size=${per_device_eval_batch_size:-""}
total_batch_size=${total_batch_size:-128}
gradient_accumulation_steps="${gradient_accumulation_steps:-$((total_batch_size / num_gpus / per_device_train_batch_size))}"
warmup_steps=${warmup_steps:-100}
weight_decay=${weight_decay:-0.0}
min_lr_rate=${min_lr_rate:-0.5}
logging_steps=${logging_steps:-200}
eval_holdout_size=${eval_holdout_size:-0}
eval_dataset_path=${eval_dataset_path:-""}
eval_strategy=${eval_strategy:-steps}
eval_steps=${eval_steps:-200}
save_steps=${save_steps:-500}
save_total_limit=${save_total_limit:-3}
save_only_model=${save_only_model:-""}
seed=${seed:-42}
gradient_checkpointing=${gradient_checkpointing:-True}

# ============================================================================
# FSDP (optional; leave empty to disable)
# ============================================================================

fsdp=${fsdp:-""}
fsdp_config=${fsdp_config:-""}

# ============================================================================
# OUTPUT CONFIGURATION
# ============================================================================

model_slug=$(echo "${model_name_or_path}" | sed 's|.*/||')
run_name_postfix=${run_name_postfix:-""}
run_name=${run_name:-"grpo_${model_slug}_lr${learning_rate}_ng${num_generations}${run_name_postfix:+_${run_name_postfix}}"}
output_dir=${output_dir:-"outputs/${run_name}"}
output_file="${output_dir}/train.log"
project_name=${project_name:-"posttraining-grpo"}

mkdir -p "${output_dir}"

# ============================================================================
# OPTIONAL: pick the best finished SFT run among candidates at job start.
# Used by chained sweeps (SFT LR sweep -> GRPO) where the best SFT checkpoint
# is unknown at submission time. model_name_or_path must then be an *alias*
# path (a symlink location, never an existing real directory): the chosen run
# dir is linked there, so run names stay stable and loading goes through it.
# ============================================================================
sft_candidates=${sft_candidates:-""}
if [ -n "${sft_candidates}" ]; then
  if [ -e "${model_name_or_path}" ] && [ ! -L "${model_name_or_path}" ]; then
    echo "[ERROR] sft_candidates is set but model_name_or_path=${model_name_or_path} is a real path, not an alias" >&2
    exit 1
  fi
  chosen=$(${PYTHON} scripts/select_best_sft.py --candidates "${sft_candidates}" --out "${output_dir}/selected_sft.json")
  if [ -z "${chosen}" ]; then
    echo "[ERROR] no finished SFT candidate among: ${sft_candidates}" >&2
    exit 1
  fi
  mkdir -p "$(dirname "${model_name_or_path}")"
  ln -sfn "${chosen}" "${model_name_or_path}"
  echo "[INFO] Selected SFT checkpoint: ${chosen} -> ${model_name_or_path}"
fi

# ============================================================================
# BUILD OPTIONAL ARGS
# ============================================================================

OPTIONAL_ARGS=""
[ "$num_gpus" -gt 1 ] && OPTIONAL_ARGS="${OPTIONAL_ARGS} --disable_tqdm True"
[ -n "${save_only_model}" ] && OPTIONAL_ARGS="${OPTIONAL_ARGS} --save_only_model ${save_only_model}"
[ -n "${tokenizer_name_or_path}" ]  && OPTIONAL_ARGS="${OPTIONAL_ARGS} --tokenizer_name_or_path ${tokenizer_name_or_path}"
[ -n "${dataset_path}" ]            && OPTIONAL_ARGS="${OPTIONAL_ARGS} --dataset_path ${dataset_path}"
[ -n "${eval_dataset_path}" ]       && OPTIONAL_ARGS="${OPTIONAL_ARGS} --eval_dataset_path ${eval_dataset_path}"
[ -n "${dataset_config}" ]          && OPTIONAL_ARGS="${OPTIONAL_ARGS} --dataset_config ${dataset_config}"
[ -n "${steps_column}" ]            && OPTIONAL_ARGS="${OPTIONAL_ARGS} --steps_column ${steps_column}"
[ -n "${prompt_template_path}" ]    && OPTIONAL_ARGS="${OPTIONAL_ARGS} --prompt_template_path ${prompt_template_path}"
[ -n "${prompt_template_key}" ]     && OPTIONAL_ARGS="${OPTIONAL_ARGS} --prompt_template_key ${prompt_template_key}"
[ -n "${train_tokenized_cache}" ]   && OPTIONAL_ARGS="${OPTIONAL_ARGS} --train_tokenized_cache ${train_tokenized_cache}"
[ -n "${eval_tokenized_cache}" ]    && OPTIONAL_ARGS="${OPTIONAL_ARGS} --eval_tokenized_cache ${eval_tokenized_cache}"
[ -n "${generation_batch_size}" ]   && OPTIONAL_ARGS="${OPTIONAL_ARGS} --generation_batch_size ${generation_batch_size}"
[ -n "${per_device_eval_batch_size}" ] && OPTIONAL_ARGS="${OPTIONAL_ARGS} --per_device_eval_batch_size ${per_device_eval_batch_size}"
[ -n "${epsilon_high}" ]            && OPTIONAL_ARGS="${OPTIONAL_ARGS} --epsilon_high ${epsilon_high}"
[ -n "${min_p}" ]                   && OPTIONAL_ARGS="${OPTIONAL_ARGS} --min_p ${min_p}"
[ -n "${fsdp}" ]                    && OPTIONAL_ARGS="${OPTIONAL_ARGS} --fsdp \"${fsdp}\""
[ -n "${fsdp_config}" ]             && OPTIONAL_ARGS="${OPTIONAL_ARGS} --fsdp_config ${fsdp_config}"
[ -n "${proper_scaling}" ]          && OPTIONAL_ARGS="${OPTIONAL_ARGS} --proper_scaling ${proper_scaling}"
# Alignment-exponent learning rates (src/practical); empty = plain CompleteP.
[ -n "${alignment_spec:-}" ]        && OPTIONAL_ARGS="${OPTIONAL_ARGS} --alignment_spec ${alignment_spec}"
# ============================================================================
# TRAINING COMMAND
# ============================================================================

echo "============================================================================"
echo "[INFO] GRPO Training"
echo "============================================================================"
echo "[INFO] Run name:             $run_name"
echo "[INFO] Model:                $model_name_or_path"
echo "[INFO] Task:                 $task"
echo "[INFO] Dataset:              ${dataset_path:-${dataset_name}}"
echo "[INFO] Learning rate:        $learning_rate"
echo "[INFO] Max steps:            $max_steps"
echo "[INFO] Num generations:      $num_generations"
echo "[INFO] Batch size:           $per_device_train_batch_size x $gradient_accumulation_steps x $num_gpus"
echo "[INFO] Max prompt length:    $max_prompt_length"
echo "[INFO] Max completion len:   $max_completion_length"
echo "[INFO] Temperature / top_p:   $temperature / $top_p"
echo "[INFO] use_vllm:             $use_vllm"
echo "[INFO] beta / epsilon:       $beta / $epsilon"
echo "[INFO] loss / rewards:       $loss_type / $scale_rewards"
echo "[INFO] Num GPUs:             $num_gpus"
echo "[INFO] Output dir:           $output_dir"
echo "============================================================================"

${PYTHON} -m torch.distributed.run \
    --standalone \
    --nproc_per_node=${num_gpus} \
    --master_port=${master_port} \
    src/train_grpo.py \
    --model_name_or_path ${model_name_or_path} \
    --task ${task} \
    --dataset_name ${dataset_name} \
    --dataset_split ${dataset_split} \
    --prompt_column ${prompt_column} \
    --solution_column ${solution_column} \
    --question_answer_sep "${question_answer_sep}" \
    --filter_missing_solution ${filter_missing_solution} \
    --filter_prompt_length ${filter_prompt_length} \
    --num_proc ${num_proc} \
    --beta ${beta} \
    --epsilon ${epsilon} \
    --num_iterations ${num_iterations} \
    --scale_rewards ${scale_rewards} \
    --loss_type ${loss_type} \
    --importance_sampling_level ${importance_sampling_level} \
    --num_generations ${num_generations} \
    --max_prompt_length ${max_prompt_length} \
    --max_completion_length ${max_completion_length} \
    --temperature ${temperature} \
    --top_p ${top_p} \
    --top_k ${top_k} \
    --mask_truncated_completions ${mask_truncated_completions} \
    --step_reward_weight ${step_reward_weight} \
    --reward_mode ${reward_mode} \
    --log_samples_every ${log_samples_every} \
    --log_samples_n ${log_samples_n} \
    --use_vllm ${use_vllm} \
    --vllm_gpu_memory_utilization ${vllm_gpu_memory_utilization} \
    --vllm_tensor_parallel_size ${vllm_tensor_parallel_size} \
    --output_dir ${output_dir} \
    --run_name ${run_name} \
    --learning_rate ${learning_rate} \
    --max_steps ${max_steps} \
    --per_device_train_batch_size ${per_device_train_batch_size} \
    --gradient_accumulation_steps ${gradient_accumulation_steps} \
    --warmup_steps ${warmup_steps} \
    --weight_decay ${weight_decay} \
    --lr_scheduler_type cosine_with_min_lr \
    --lr_scheduler_kwargs "{\"min_lr_rate\": ${min_lr_rate}}" \
    --logging_steps ${logging_steps} \
    --eval_holdout_size ${eval_holdout_size} \
    --eval_strategy ${eval_strategy} \
    --eval_steps ${eval_steps} \
    --save_steps ${save_steps} \
    --save_total_limit ${save_total_limit} \
    --bf16 True \
    --gradient_checkpointing ${gradient_checkpointing} \
    --report_to wandb \
    --remove_unused_columns False \
    --project_name ${project_name} \
    --seed ${seed} \
    ${OPTIONAL_ARGS} \
    2>&1 | tee "${output_file}"

echo "[INFO] Finished: $run_name"
