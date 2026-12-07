#!/usr/bin/env bash
#SBATCH --job-name=pretrain
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=10
#SBATCH --mem-per-gpu=60G
#SBATCH --gres=gpu:8
#SBATCH --time=24:00:00
#SBATCH --account=pli
#SBATCH --partition=pli-c
#SBATCH --output=outputs/slurm/pretrain-%j.out
#SBATCH --error=outputs/slurm/pretrain-%j.err


##SBATCH --qos=pli-cp
module load proxy/default
set -eo pipefail
export WANDB_MODE="online"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# ============================================================================
# PATHS AND SETUP
# ============================================================================

REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

num_gpus=${num_gpus:-$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)}
echo "[INFO] Number of GPUs: $num_gpus"

# PYTHON="${PYTHON:-$HOME/miniforge3/envs/posttrain/bin/python}"
PYTHON="${PYTHON:-$HOME/miniforge3/bin/python}"

master_port=${master_port:-$(${PYTHON} -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')}

# ============================================================================
# MODEL
# ============================================================================

model_name_or_path=${model_name_or_path:-"llama"}
tokenizer_name_or_path=${tokenizer_name_or_path:-"meta-llama/Llama-3.2-1B"}
from_pretrained=${from_pretrained:-False}
num_hidden_layers=${num_hidden_layers:-""}
resume_from_checkpoint=${resume_from_checkpoint:-""}

# ModelArguments (custom Llama / CompleteP scaling). Leave blank to use dataclass defaults.
proper_scaling=${proper_scaling:-False}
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

dataset_path=${dataset_path:-""}
dataset_name=${dataset_name:-""}
dataset_config=${dataset_config:-""}
dataset_split=${dataset_split:-"train"}

# Data mode: "graph" (question/answer with question masking, default) or
# "text" (plain text, e.g. HuggingFaceFW/fineweb-edu; full next-token loss).
data_mode=${data_mode:-"graph"}

# Column config: set text_column for plain text, or question/answer for Q+A.
# Set steps_column (a list[str] field) to also train on reasoning steps:
# text = <question><sep><step1><sep>...<sep><answer>, loss on steps + answer.
text_column=${text_column:-""}
question_column=${question_column:-"question"}
answer_column=${answer_column:-"answer"}
steps_column=${steps_column:-"steps"}
question_answer_sep=${question_answer_sep:-"##"}

eval_holdout_size=${eval_holdout_size:-500}
eval_dataset_path=${eval_dataset_path:-""}
train_tokenized_cache=${train_tokenized_cache:-""}
eval_tokenized_cache=${eval_tokenized_cache:-""}
num_proc=${num_proc:-4}

# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================

max_seq_length=${max_seq_length:-2048}
max_pack_blocks=${max_pack_blocks:-8}
learning_rate=${learning_rate:-1e-4}
max_steps=${max_steps:-5000}
per_device_train_batch_size=${per_device_train_batch_size:-8}
per_device_eval_batch_size=${per_device_eval_batch_size:-16}
total_batch_size=${total_batch_size:-256}
gradient_accumulation_steps="${gradient_accumulation_steps:-$((total_batch_size / num_gpus / per_device_train_batch_size))}"
warmup_steps=${warmup_steps:-200}
weight_decay=${weight_decay:-0.1}
logging_steps=${logging_steps:-200}
eval_strategy=${eval_strategy:-steps}
eval_steps=${eval_steps:-500}
save_strategy=${save_strategy:-steps}
save_steps=${save_steps:-1000}
save_total_limit=${save_total_limit:-5}
seed=${seed:-42}
min_lr_rate=${min_lr_rate:-0.1}
gradient_checkpointing=${gradient_checkpointing:-True}
# JSON passed through to --gradient_checkpointing_kwargs, e.g. '{"use_reentrant": false}' (recommended with FSDP).
gradient_checkpointing_kwargs=${gradient_checkpointing_kwargs:-""}

# ============================================================================
# FSDP (optional; leave empty to disable). fsdp holds space-separated HF options,
# e.g. "full_shard auto_wrap"; fsdp_config is a JSON file (scripts/config/fsdp_llama3b.json).
# Both are appended to the training command below with proper quoting (OPTIONAL_ARGS is
# word-split, so a value with spaces cannot go through it).
# ============================================================================

fsdp=${fsdp:-""}
fsdp_config=${fsdp_config:-""}
if [ -n "${fsdp}" ]; then
  export FSDP_STATE_DICT_TYPE="${FSDP_STATE_DICT_TYPE:-FULL_STATE_DICT}"   # consolidated checkpoints: SFT loads them like DDP ones
fi

# ============================================================================
# OUTPUT CONFIGURATION
# ============================================================================

model_slug=$(echo "${model_name_or_path}" | sed 's|.*/||')
run_name_postfix=${run_name_postfix:-""}
run_name=${run_name:-"pretrain_${model_slug}_lr${learning_rate}${run_name_postfix:+_${run_name_postfix}}"}
output_dir=${output_dir:-"outputs/${run_name}"}
output_file="${output_dir}/train.log"
project_name=${project_name:-"posttraining"}

mkdir -p "${output_dir}"

# ============================================================================
# BUILD OPTIONAL ARGS
# ============================================================================

OPTIONAL_ARGS=""
[ "$num_gpus" -gt 1 ]              && OPTIONAL_ARGS="${OPTIONAL_ARGS} --disable_tqdm True"
[ -n "${tokenizer_name_or_path}" ] && OPTIONAL_ARGS="${OPTIONAL_ARGS} --tokenizer_name_or_path ${tokenizer_name_or_path}"
[ -n "${num_hidden_layers}" ]      && OPTIONAL_ARGS="${OPTIONAL_ARGS} --num_hidden_layers ${num_hidden_layers}"
# Auto-resume for chained segments (auto_resume=1): exit 0 if the run already
# finished (train_results.json), else continue from the newest complete checkpoint
# in output_dir (HF Trainer restores optimizer/scheduler/dataloader state).
auto_resume=${auto_resume:-0}
if [ "${auto_resume}" = "1" ]; then
  if [ -f "${output_dir}/train_results.json" ]; then
    echo "[INFO] auto_resume: ${output_dir} already has train_results.json; nothing to do."
    exit 0
  fi
  latest_ckpt=""
  for c in $(ls -d "${output_dir}"/checkpoint-* 2>/dev/null | sed -E 's/.*checkpoint-//' | sort -n -r); do
    if [ -f "${output_dir}/checkpoint-${c}/trainer_state.json" ]; then latest_ckpt="${output_dir}/checkpoint-${c}"; break; fi
  done
  if [ -n "${latest_ckpt}" ]; then
    resume_from_checkpoint="${latest_ckpt}"
    echo "[INFO] auto_resume: resuming from ${resume_from_checkpoint}"
  else
    echo "[INFO] auto_resume: no complete checkpoint in ${output_dir}; starting from scratch"
  fi
fi
[ -n "${resume_from_checkpoint}" ] && OPTIONAL_ARGS="${OPTIONAL_ARGS} --resume_from_checkpoint ${resume_from_checkpoint}"
[ -n "${dataset_path}" ]           && OPTIONAL_ARGS="${OPTIONAL_ARGS} --dataset_path ${dataset_path}"
[ -n "${dataset_name}" ]           && OPTIONAL_ARGS="${OPTIONAL_ARGS} --dataset_name ${dataset_name}"
[ -n "${dataset_config}" ]         && OPTIONAL_ARGS="${OPTIONAL_ARGS} --dataset_config ${dataset_config}"
[ -n "${data_mode}" ]              && OPTIONAL_ARGS="${OPTIONAL_ARGS} --data_mode ${data_mode}"
[ -n "${text_column}" ]            && OPTIONAL_ARGS="${OPTIONAL_ARGS} --text_column ${text_column}"

# Question/answer columns only apply to graph (Q+A) mode.
if [ "${data_mode}" != "text" ] && [ -z "${text_column}" ]; then
  OPTIONAL_ARGS="${OPTIONAL_ARGS} --question_column ${question_column} --answer_column ${answer_column} --question_answer_sep \"${question_answer_sep}\""
  [ -n "${steps_column}" ]         && OPTIONAL_ARGS="${OPTIONAL_ARGS} --steps_column ${steps_column}"
else
  # Text mode: cap blocks per micro-batch to bound LM-head / cross-entropy memory.
  OPTIONAL_ARGS="${OPTIONAL_ARGS} --max_pack_blocks ${max_pack_blocks}"
fi
[ -n "${eval_dataset_path}" ]      && OPTIONAL_ARGS="${OPTIONAL_ARGS} --eval_dataset_path ${eval_dataset_path}"
[ -n "${train_tokenized_cache}" ]  && OPTIONAL_ARGS="${OPTIONAL_ARGS} --train_tokenized_cache ${train_tokenized_cache}"
[ -n "${eval_tokenized_cache}" ]   && OPTIONAL_ARGS="${OPTIONAL_ARGS} --eval_tokenized_cache ${eval_tokenized_cache}"

# ModelArguments forwarding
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
[ -n "${alignment_spec:-}" ]        && OPTIONAL_ARGS="${OPTIONAL_ARGS} --alignment_spec ${alignment_spec}"
[ -n "${snapshot_steps:-}" ]        && OPTIONAL_ARGS="${OPTIONAL_ARGS} --snapshot_steps ${snapshot_steps}"

# ============================================================================
# TRAINING COMMAND
# ============================================================================

echo "============================================================================"
echo "[INFO] Causal LM Pretraining"
echo "============================================================================"
echo "[INFO] Run name:           $run_name"
echo "[INFO] Model:              $model_name_or_path"
echo "[INFO] From pretrained:    $from_pretrained"
echo "[INFO] Dataset:            ${dataset_path:-${dataset_name}}${dataset_config:+ (${dataset_config})}"
echo "[INFO] Data mode:          $data_mode"
if [ "${data_mode}" != "text" ] && [ -z "${text_column}" ]; then
  echo "[INFO] Question column:    $question_column  Answer column: $answer_column"
else
  echo "[INFO] Text column:        ${text_column:-text}"
fi
echo "[INFO] Max seq length:     $max_seq_length"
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
    src/pretrain.py \
    --model_name_or_path ${model_name_or_path} \
    --from_pretrained ${from_pretrained} \
    --dataset_split ${dataset_split} \
    --max_seq_length ${max_seq_length} \
    --eval_holdout_size ${eval_holdout_size} \
    --num_proc ${num_proc} \
    --output_dir ${output_dir} \
    --run_name ${run_name} \
    --do_train True \
    --do_eval True \
    --learning_rate ${learning_rate} \
    --max_steps ${max_steps} \
    --per_device_train_batch_size ${per_device_train_batch_size} \
    --per_device_eval_batch_size ${per_device_eval_batch_size} \
    --gradient_accumulation_steps ${gradient_accumulation_steps} \
    --warmup_steps ${warmup_steps} \
    --weight_decay ${weight_decay} \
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
    --report_to wandb \
    --remove_unused_columns False \
    --project_name ${project_name} \
    --seed ${seed} \
    ${OPTIONAL_ARGS} \
    ${fsdp:+--fsdp "${fsdp}"} \
    ${fsdp_config:+--fsdp_config "${fsdp_config}"} \
    ${gradient_checkpointing_kwargs:+--gradient_checkpointing_kwargs "${gradient_checkpointing_kwargs}"} \
    2>&1 | tee "${output_file}"

echo "[INFO] Finished: $run_name"
