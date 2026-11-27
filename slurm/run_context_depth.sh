#!/bin/bash
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
: "${RFI_WORK_ROOT:?}" "${RFI_CONTEXT_DEPTH_MODE:?prepare, preflight, run or summarize}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="$RFI_WORK_ROOT/notebook-venv/bin/python"
if [[ "$RFI_CONTEXT_DEPTH_MODE" == run ]]; then
  "$PYTHON" -m cs163_rfi.context_depth run --depth "${RFI_CONTEXT_DEPTH:?2 or 4}"
else
  "$PYTHON" -m cs163_rfi.context_depth "$RFI_CONTEXT_DEPTH_MODE"
fi
