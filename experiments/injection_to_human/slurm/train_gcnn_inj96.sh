#!/bin/bash
# Train gcnn_inj96, the Global CNN of notebooks/week_10/combined_failure_analysis.ipynb, from scratch on the
# injected full-96 data (cs163_rfi.failure_train). Needs RFI_FULL96_INJECTION_DIR in .env.
# Writes results/failure_analysis/training/gcnn_inj96.pt; copy it to
# $RFI_CHECKPOINTS_ROOT/$RFI_NAME/failure_analysis/ to analyse it with slurm/run_failure_analysis.sh.
# Submit from the repository root:  sbatch slurm/train_gcnn_inj96.sh
#SBATCH --job-name=rfi-train-gcnn-inj96
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
PYTHON="${RFI_PYTHON:-$PWD/.conda/bin/python}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PYTHON" -m cs163_rfi.failure_train
