#!/bin/bash
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
set -euo pipefail
umask 077
: "${RFI_AI_REPO:?}" "${RFI_AI_PYTHON:?}" "${RFI_AI_PROTOCOL:?}" "${RFI_AI_PLAN:?}" "${RFI_AI_RUN:?}" "${RFI_AI_CHECKPOINTS:?}" "${RFI_AI_ACTION:?}"
: "${RFI_NAME:?}" "${RFI_DATA_DIR:?}" "${RFI_CHECKPOINTS_ROOT:?}"
cd "$RFI_AI_REPO"
export PYTHONPATH="$RFI_AI_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$RFI_AI_RUN/environment"
"$RFI_AI_PYTHON" -m pip list --format=json > "$RFI_AI_RUN/environment/packages-${SLURM_JOB_ID}.json"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$RFI_AI_RUN/environment/gpu-${SLURM_JOB_ID}.csv"
args=("$RFI_AI_ACTION" --protocol "$RFI_AI_PROTOCOL" --plan "$RFI_AI_PLAN" --run "$RFI_AI_RUN" --checkpoints "$RFI_AI_CHECKPOINTS" --device cuda --workers "${RFI_AI_WORKERS:-2}")
if [[ "$RFI_AI_ACTION" == train ]]; then
  : "${RFI_AI_CANDIDATES:?}" "${SLURM_ARRAY_TASK_ID:?}" "${RFI_AI_PHASE:?}"
  candidate=$("$RFI_AI_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))[int(sys.argv[2])])' "$RFI_AI_CANDIDATES" "$SLURM_ARRAY_TASK_ID")
  args+=(--candidate "$candidate" --phase "$RFI_AI_PHASE")
elif [[ "$RFI_AI_ACTION" == pilot ]]; then
  args+=(--overfit-steps 3)
fi
exec "$RFI_AI_PYTHON" -m cs163_rfi.ai_label_training "${args[@]}"
