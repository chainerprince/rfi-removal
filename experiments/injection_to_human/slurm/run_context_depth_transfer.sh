#!/bin/bash
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
: "${RFI_WORK_ROOT:?}" "${RFI_TRANSFER_MANIFEST:?}" "${RFI_REAL_DATA:?}" "${RFI_RAW_ROOT:?}"
"$RFI_WORK_ROOT/notebook-venv/bin/python" -m cs163_rfi.context_depth summarize
"$RFI_WORK_ROOT/notebook-venv/bin/python" scripts/context_depth_transfer.py \
 --manifest "$RFI_TRANSFER_MANIFEST" --real-data "$RFI_REAL_DATA" --raw-root "$RFI_RAW_ROOT"
