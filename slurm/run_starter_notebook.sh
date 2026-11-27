#!/bin/bash
#SBATCH --job-name=rfi-starter-notebook
#SBATCH --account=mlprojects
#SBATCH --partition=expansion
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
: "${RFI_WORK_ROOT:?Set the private experiment directory}"
: "${RFI_NOTEBOOK_ENV:?Set the private notebook environment}"
: "${RFI_REAL_BACKGROUNDS_DIR:?Set the shared real-background folder}"
: "${RFI_INJECTION_DEMO_DIR:?Set a separate private demo folder}"
cd "$RFI_WORK_ROOT/repo"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export DSA110_RFI_BACKGROUNDS="$RFI_REAL_BACKGROUNDS_DIR"
export JUPYTER_RUNTIME_DIR="$RFI_WORK_ROOT/notebook-runtime/$SLURM_JOB_ID"
mkdir -p "$JUPYTER_RUNTIME_DIR"
chmod 700 "$JUPYTER_RUNTIME_DIR"
PYTHON="$RFI_NOTEBOOK_ENV/bin/python"
"$PYTHON" -m ipykernel install --prefix "$RFI_NOTEBOOK_ENV" \
    --name rfi-starter --display-name 'Python (RFI starter)'
"$PYTHON" scripts/real_scaling/check_starter_notebook.py
exec "$PYTHON" -m jupyter lab --no-browser --ip=0.0.0.0 \
    --port="${RFI_NOTEBOOK_PORT:-8891}" --ServerApp.port_retries=0 \
    --ServerApp.root_dir="$RFI_WORK_ROOT" --ServerApp.allow_remote_access=True \
    --ServerApp.log_level=WARN
