#!/bin/bash
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="$RFI_WORK_ROOT/venv/bin/python"
if [[ "${RFI_WEAK_MODE:-preflight}" == preflight ]]; then
  "$PYTHON" scripts/weak_learning/preflight.py
else
  tar --exclude='__pycache__' -czf "$RFI_WEAK_DATA_DIR/../implementation.tar.gz" \
    src/cs163_rfi/context_models.py src/cs163_rfi/models.py src/cs163_rfi/weak_data.py \
    src/cs163_rfi/weak_learning.py src/cs163_rfi/pseudo_learning.py src/cs163_rfi/real_scaling.py \
    tests/test_weak_pseudo.py scripts/weak_learning slurm/run_weak_gpu.sh notebooks/week_05
  remaining=$("$PYTHON" -c 'import datetime,os,time; print(max(0,int(datetime.datetime.fromisoformat(os.environ["RFI_WEAK_DEADLINE"]).timestamp()-time.time())))')
  test "$remaining" -gt 0
  timeout --signal=TERM --kill-after=30s "$remaining" "$PYTHON" -m cs163_rfi.pseudo_learning all
  "$PYTHON" scripts/weak_learning/verify.py
fi
