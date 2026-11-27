#!/bin/bash
#SBATCH --job-name=rfi-two-pol-size
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
set -euo pipefail
: "${RFI_WORK_ROOT:?Set the private experiment root}"
: "${RFI_TRAIN_SIZE:?Set one of 100, 200, 500, 1000, 2000}"
: "${RFI_DEADLINE:?Set an absolute timezone-aware deadline}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
PYTHON="$RFI_WORK_ROOT/venv/bin/python"
"$PYTHON" scripts/real_scaling/capture_environment.py
remaining=$("$PYTHON" -c 'import datetime,os,time; print(max(0,int(datetime.datetime.fromisoformat(os.environ["RFI_DEADLINE"]).timestamp()-time.time())))')
if [ "$remaining" -le 0 ]; then exit 1; fi
timeout --signal=TERM --kill-after=30s "$remaining" "$PYTHON" -m cs163_rfi.real_scaling train --size "$RFI_TRAIN_SIZE" --workers 2 --max-epochs "${RFI_MAX_EPOCHS:-100}"
