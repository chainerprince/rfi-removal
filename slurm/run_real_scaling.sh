#!/bin/bash
#SBATCH --job-name=rfi-two-pol-scaling
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
set -euo pipefail
: "${RFI_WORK_ROOT:?Set private experiment directory}"
: "${RFI_DEADLINE:?Set absolute ISO-8601 deadline including timezone}"
export RFI_NAME=${RFI_NAME:?Set experiment name}
export RFI_DATA_DIR=${RFI_DATA_DIR:?Set RFI_DATA_DIR}
export RFI_CHECKPOINTS_ROOT=${RFI_CHECKPOINTS_ROOT:?Set external checkpoint root}
export RFI_INJECTION_DATA_DIR=${RFI_INJECTION_DATA_DIR:?Set generated dataset folder}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
PYTHON="$RFI_WORK_ROOT/venv/bin/python"
# Always summarize finished and unfinished runs, including after a time limit.
trap '"$PYTHON" -m cs163_rfi.real_scaling summary' EXIT
trap 'exit 124' TERM INT
export DSA110_RFI_BACKGROUNDS=${DSA110_RFI_BACKGROUNDS:-$RFI_WORK_ROOT/data/backgrounds-joint-v2}
"$PYTHON" scripts/real_scaling/benchmark.py
remaining=$("$PYTHON" -c 'import datetime,os,time; print(max(0,int(datetime.datetime.fromisoformat(os.environ["RFI_DEADLINE"]).timestamp()-time.time())))')
if [ "$remaining" -le 0 ]; then exit 1; fi
# Preserve saved checkpoints on interruption; never present an unfinished run as converged.
timeout --signal=TERM --kill-after=30s "$remaining" "$PYTHON" -m cs163_rfi.real_scaling all --workers 2 --max-epochs 100 --sizes 100 500 2000 200 1000
