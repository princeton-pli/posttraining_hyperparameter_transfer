#!/usr/bin/env bash
#SBATCH --job-name=math-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=10
#SBATCH --mem-per-gpu=80G
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --output=outputs/slurm/math-eval-%j.out
#SBATCH --error=outputs/slurm/math-eval-%j.err
# Cluster-specific options (--account, --partition, --qos) are not set here: pass them on the
# sbatch command line. On compute nodes without internet access, export HF_HUB_OFFLINE=1
# TRANSFORMERS_OFFLINE=1 before submitting.

set -eo pipefail

# ============================================================================
# PATHS AND SETUP
# ============================================================================

REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p outputs/slurm

PYTHON="${PYTHON:-python}"

# ============================================================================
# CONFIGURATION
# ============================================================================

# Required: a checkpoint dir (must contain the tokenizer saved at train time).
checkpoint_path=${checkpoint_path:-""}

dataset_name=${dataset_name:-"openai/gsm8k"}

# Task forwarded to src/eval_math.py (see src/components/tasks); "auto"
# derives it from dataset_name.
task=${task:-""}

# Dataset-specific defaults (case-insensitive on dataset_name), mirroring
# run_finetune.sh / run_grpo.sh. Only sets vars the caller hasn't set.
#   *numina* / *math* -> problem/solution, config "default", '\boxed{}' extraction
#   *gsm8k*           -> question/answer,  config "main",    '####'     extraction
#   *wikisql*         -> wikisql task, local split from scripts/prepare_wikisql.py
dataset_name_lc=$(echo "${dataset_name}" | tr '[:upper:]' '[:lower:]')
case "${dataset_name_lc}" in
    *numina*|*math*)
        : "${dataset_config:=default}"
        : "${eval_split:=test}"
        : "${prompt_column:=problem}"
        : "${answer_column:=solution}"
        : "${max_new_tokens:=1024}"
        ;;
    *gsm8k*)
        : "${dataset_config:=main}"
        : "${eval_split:=test}"
        : "${prompt_column:=question}"
        : "${answer_column:=answer}"
        : "${max_new_tokens:=512}"
        ;;
    *wikisql*)
        : "${task:=wikisql}"
        : "${dataset_path:=data/wikisql/test}"
        : "${eval_split:=test}"
        : "${max_new_tokens:=128}"
        dataset_config=""
        ;;
esac

task=${task:-"auto"}
dataset_path=${dataset_path:-""}
dataset_config=${dataset_config-"main"}     # NOTE: `-` (not `:-`) preserves empty string
eval_split=${eval_split:-"test"}
prompt_column=${prompt_column:-"question"}
answer_column=${answer_column:-"answer"}
eval_answer_style=${eval_answer_style:-"auto"}
use_chat_template=${use_chat_template:-""}

# Eval mode. greedy=1 -> single-shot exact-match accuracy. greedy=0 -> sampled pass@k.
greedy=${greedy:-1}
k=${k:-"1"}
n_samples=${n_samples:-1}
temperature=${temperature:-0.8}
top_p=${top_p:-0.95}
batch_size=${batch_size:-8}
max_new_tokens=${max_new_tokens:-512}
max_eval_samples=${max_eval_samples:-""}
eval_holdout_size=${eval_holdout_size:-0}
split_seed=${split_seed:-42}
eval_seed=${eval_seed:-""}
device=${device:-"cuda"}
attn_implementation=${attn_implementation:-"flash_attention_2"}

# ============================================================================
# VALIDATION
# ============================================================================

if [ -z "$checkpoint_path" ]; then
    echo "[ERROR] checkpoint_path is required."
    echo "Usage: checkpoint_path=outputs/my_model sbatch scripts/run_eval_math.sh"
    echo "       checkpoint_path=outputs/my_model dataset_name=AI-MO/NuminaMath-CoT bash scripts/run_eval_math.sh"
    exit 1
fi

echo "============================================================================"
echo "[INFO] Task Evaluation (math: GSM-8K / NuminaMath; text-to-SQL: WikiSQL)"
echo "============================================================================"
echo "[INFO] Checkpoint:       $checkpoint_path"
echo "[INFO] Task:             $task"
echo "[INFO] Dataset:          ${dataset_path:-${dataset_name}} (config=$dataset_config, split=$eval_split)"
echo "[INFO] Columns:          prompt=$prompt_column, answer=$answer_column"
echo "[INFO] Answer style:     $eval_answer_style"
echo "[INFO] Mode:             $([ "$greedy" = "1" ] && echo greedy-accuracy || echo "pass@k (k=$k, n=$n_samples, T=$temperature)")"
echo "[INFO] Holdout:          eval_holdout_size=$eval_holdout_size (seed=$split_seed)"
echo "[INFO] max_new_tokens:   $max_new_tokens   batch_size: $batch_size"
echo "============================================================================"

# ============================================================================
# BUILD COMMAND
# ============================================================================

CMD="${PYTHON} src/eval_math.py --checkpoint_path ${checkpoint_path}"
CMD="${CMD} --task ${task}"
CMD="${CMD} --dataset_name ${dataset_name} --eval_split ${eval_split}"
CMD="${CMD} --prompt_column ${prompt_column} --answer_column ${answer_column}"
CMD="${CMD} --eval_answer_style ${eval_answer_style}"
CMD="${CMD} --k ${k} --n_samples ${n_samples} --temperature ${temperature} --top_p ${top_p}"
CMD="${CMD} --max_new_tokens ${max_new_tokens} --batch_size ${batch_size}"
CMD="${CMD} --eval_holdout_size ${eval_holdout_size} --split_seed ${split_seed}"
CMD="${CMD} --device ${device} --attn_implementation ${attn_implementation}"

[ "${greedy}" = "1" ]            && CMD="${CMD} --greedy"
[ -n "${dataset_path}" ]         && CMD="${CMD} --dataset_path ${dataset_path}"
[ -n "${dataset_config}" ]       && CMD="${CMD} --dataset_config ${dataset_config}"
[ -n "${max_eval_samples}" ]     && CMD="${CMD} --max_eval_samples ${max_eval_samples}"
[ -n "${use_chat_template}" ]    && CMD="${CMD} --use_chat_template"
[ -n "${eval_seed}" ]            && CMD="${CMD} --eval_seed ${eval_seed}"

echo "[INFO] Running: $CMD"
eval $CMD

echo "[INFO] Evaluation complete for: $checkpoint_path"
