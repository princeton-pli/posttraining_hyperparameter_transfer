#!/usr/bin/env bash
#SBATCH --job-name=grpo_align
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=48G
#SBATCH --time=01:00:00
#SBATCH --account=pli
#SBATCH --partition=pli-c
#SBATCH --qos=pli-cp
#SBATCH --output=outputs/slurm/grpo_alignment/%x-%j.out
#SBATCH --error=outputs/slurm/grpo_alignment/%x-%j.err
# Usage: sbatch scripts/probe_grpo_alignment.sbatch <task> <lrs: best|rest|all|list> <arms...>
# Writes results/grpo_alignment/raw/<task>_<lrs>_<arms joined by ->.csv (resumable).
set -euo pipefail
cd /scratch/gpfs/CSES/ydong/posttraining
TASK="$1"; LRS="$2"; shift 2
ARMS=("$@")
TAG=$(IFS=-; echo "${ARMS[*]}")
PYTHON="${PYTHON:-$HOME/miniforge3/bin/python}"
echo "task=$TASK lrs=$LRS arms=${ARMS[*]} host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
"$PYTHON" src/probe_grpo_alignment.py --task "$TASK" --lrs "$LRS" --arms "${ARMS[@]}" \
  --out-csv "results/grpo_alignment/raw/${TASK}_${LRS}_${TAG}.csv"
