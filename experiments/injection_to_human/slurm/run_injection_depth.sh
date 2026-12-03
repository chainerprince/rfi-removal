#!/bin/bash
#SBATCH --account=mlprojects
#SBATCH --partition=expansion
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
set -euo pipefail
umask 077
: "${RFI_WORK_ROOT:?Set the private experiment root}"
: "${RFI_INJECTION_DATA_DIR:?Set the saved injected dataset}"
: "${RFI_DEPTH_MODE:?prepare, preflight, run or summarize}"
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="$RFI_WORK_ROOT/notebook-venv/bin/python"
if [[ "$RFI_DEPTH_MODE" == run ]]; then
  "$PYTHON" scripts/depth_experiment/runtime.py
  "$PYTHON" scripts/depth_experiment/experiment.py run --seed "${RFI_DEPTH_SEED:?Set a supplied training seed}"
else
  "$PYTHON" scripts/depth_experiment/experiment.py "$RFI_DEPTH_MODE"
  if [[ "$RFI_DEPTH_MODE" == summarize ]]; then
    "$PYTHON" scripts/depth_experiment/finalize.py
  fi
fi
