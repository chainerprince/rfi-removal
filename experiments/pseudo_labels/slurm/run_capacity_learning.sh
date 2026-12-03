#!/bin/bash
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="$RFI_WORK_ROOT/venv/bin/python"
case "${RFI_CAPACITY_MODE:?Set prepare, preflight or run}" in
  prepare) "$PYTHON" scripts/capacity_learning/prepare.py ;;
  preflight) "$PYTHON" scripts/capacity_learning/preflight.py ;;
  run)
    "$PYTHON" -m cs163_rfi.capacity_pseudo all
    "$PYTHON" scripts/capacity_learning/verify.py
    "$PYTHON" scripts/capacity_learning/plot_learning_curves.py
    ;;
  finish)
    "$PYTHON" -m cs163_rfi.capacity_pseudo evaluate
    "$PYTHON" -m cs163_rfi.capacity_pseudo summarize
    "$PYTHON" scripts/capacity_learning/verify.py
    "$PYTHON" scripts/capacity_learning/plot_learning_curves.py
    ;;
  finalize) "$RFI_WORK_ROOT/notebook-venv/bin/python" scripts/capacity_learning/finalize.py ;;
  *) exit 2 ;;
esac
