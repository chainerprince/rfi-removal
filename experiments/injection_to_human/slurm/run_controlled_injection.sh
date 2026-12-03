#!/bin/bash
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --time=24:00:00
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
: "${RFI_WORK_ROOT:?}" "${RFI_CONTROLLED_ROOT:?}" "${RFI_CONTROLLED_MODE:?profile, train, train-levels or train-flat}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$RFI_CONTROLLED_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
cd "$SLURM_SUBMIT_DIR"
PYTHON="${RFI_PYTHON:-$RFI_WORK_ROOT/notebook-venv/bin/python}"
args=("$RFI_CONTROLLED_MODE" --root "$RFI_CONTROLLED_ROOT")
case "$RFI_CONTROLLED_MODE" in
  profile) ;;
  train)
    index="${RFI_CONTROLLED_INDEX:-${SLURM_ARRAY_TASK_ID:?}}"
    [[ "$index" =~ ^([0-9]|10)$ ]] || { echo "Expected arm index0..10" >&2; exit 2; }
    if (( index < 8 )); then args=(train-levels --root "$RFI_CONTROLLED_ROOT" --index "$index"); else args=(train-flat --root "$RFI_CONTROLLED_ROOT" --index "$index"); fi
    ;;
  train-levels|train-flat) args+=(--index "${RFI_CONTROLLED_INDEX:-${SLURM_ARRAY_TASK_ID:?}}") ;;
  *) echo "Use profile, train, train-levels or train-flat" >&2; exit 2 ;;
esac
exec "$PYTHON" -m cs163_rfi.controlled_injection "${args[@]}"
