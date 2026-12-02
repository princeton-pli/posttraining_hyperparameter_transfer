#!/usr/bin/env bash
# Pretrain the 3B model (scripts/config/sample_pretrain_3b_fsdp.yaml: 4 GPUs, FSDP) as a chain of
# sub-24-hour SLURM jobs. Every segment runs the same config with auto_resume=1: it continues from
# the newest checkpoint in output_dir, and exits at once if the run has already finished, so spare
# segments cost nothing.
#
# Usage:
#   SBATCH_COMMON="--account=<account> --partition=<partition>" N_SEGMENTS=5 \
#     ./scripts/examples/launch_pretrain_3b_segments.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

SBATCH_COMMON="${SBATCH_COMMON:-}"
CFG="${CFG:-scripts/config/sample_pretrain_3b_fsdp.yaml}"
N_SEGMENTS="${N_SEGMENTS:-5}"

prev=""
for seg in $(seq 1 "$N_SEGMENTS"); do
  dep=""
  [ -n "$prev" ] && dep="--dependency=afterany:${prev} --kill-on-invalid-dep=yes"
  out=$(SWEEP_PARAMS_YAML="$CFG" SBATCH_ARGS_BASE="${SBATCH_COMMON} ${dep}" scripts/submit_pretrain.sh 2>&1) || { echo "$out" >&2; exit 1; }
  prev=$(echo "$out" | sed -n 's/.*Train job id: \([0-9][0-9]*\).*/\1/p' | tail -n 1)
  [ -n "$prev" ] || { echo "$out" >&2; echo "[ERROR] segment $seg was not submitted" >&2; exit 1; }
  echo "segment ${seg}/${N_SEGMENTS}: job ${prev}${dep:+ (${dep%% *})}"
done
