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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
: "${RFI_WORK_ROOT:?}" "${RFI_NAME:?}" "${RFI_DATA_DIR:?}" "${RFI_CHECKPOINTS_ROOT:?}" "${RFI_INJECTION_DATA_DIR:?}"
"$RFI_WORK_ROOT/notebook-venv/bin/python" -m cs163_rfi.event_generalization "${RFI_ABLATION_ACTION:?}"
