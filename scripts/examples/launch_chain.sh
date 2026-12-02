#!/usr/bin/env bash
# Submit the three-stage chain for one model as SLURM jobs with dependencies:
#
#   pretrain  ->  SFT learning-rate sweep (afterok pretrain)  ->  GRPO learning-rate sweep (afterany SFT)
#
# Each GRPO job picks the best finished SFT run when it starts (sft_candidates in the GRPO config).
# Defaults: the sample configs (width 512, depth 8, CompleteP, GSM8k-Aug).
#
# Usage:
#   SBATCH_COMMON="--account=<account> --partition=<partition>" ./scripts/examples/launch_chain.sh
#
# Prepare the data first (see README): the FineWeb-Edu token cache and data/gsm8k-aug.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

SBATCH_COMMON="${SBATCH_COMMON:-}"                                   # sbatch options for every job
PRETRAIN_CFG="${PRETRAIN_CFG:-scripts/config/sample_pretrain.yaml}"
PRETRAIN_TAG="${PRETRAIN_TAG:-pretrain_512_depth8_completep}"        # the pretrain run the SFT config starts from
SFT_CFG="${SFT_CFG:-scripts/config/sample_sft_gsm8k.yaml}"
GRPO_CFG="${GRPO_CFG:-scripts/config/sample_grpo_gsm8k.yaml}"

# submit <submit script> <config> [sbatch options]: submits every run of the config and prints
# "<job id> <run tag>" per job.
submit() {
  local out
  out=$(SWEEP_PARAMS_YAML="$2" SBATCH_ARGS_BASE="${SBATCH_COMMON} ${3:-}" "scripts/$1" 2>&1) || { echo "$out" >&2; exit 1; }
  echo "$out" | sed -n 's/.*Train job id: \([0-9][0-9]*\) *(tag: \(.*\))$/\1 \2/p'
}

pretrain_jobs=$(submit submit_pretrain.sh "$PRETRAIN_CFG")
echo "[stage 1] pretrain:"; echo "$pretrain_jobs" | sed 's/^/  /'
pretrain_id=$(awk -v tag="$PRETRAIN_TAG" '$2 == tag {print $1}' <<<"$pretrain_jobs")
[ -n "$pretrain_id" ] || { echo "[ERROR] no pretrain job with tag $PRETRAIN_TAG" >&2; exit 1; }

sft_jobs=$(submit submit_finetune.sh "$SFT_CFG" "--dependency=afterok:${pretrain_id} --kill-on-invalid-dep=yes")
echo "[stage 2] SFT (afterok ${pretrain_id}):"; echo "$sft_jobs" | sed 's/^/  /'
sft_ids=$(awk '{print $1}' <<<"$sft_jobs" | paste -sd: -)
[ -n "$sft_ids" ] || { echo "[ERROR] no SFT job submitted" >&2; exit 1; }

# afterany: a GRPO job starts once every SFT job has ended and uses the best of those that finished.
grpo_jobs=$(submit submit_grpo.sh "$GRPO_CFG" "--dependency=afterany:${sft_ids} --kill-on-invalid-dep=yes")
echo "[stage 3] GRPO (afterany ${sft_ids}):"; echo "$grpo_jobs" | sed 's/^/  /'
