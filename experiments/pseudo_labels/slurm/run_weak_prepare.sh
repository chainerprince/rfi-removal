#!/bin/bash
#SBATCH --job-name=rfi-weak-prepare
#SBATCH --account=mlprojects
#SBATCH --partition=expansion
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
: "${RFI_WORK_ROOT:?Set private experiment root}"
: "${RFI_MODEL_REFERENCE:?Set supplied architecture notebook path}"
: "${RFI_WEAK_DATA_DIR:?Set private frozen-data directory}"
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="$RFI_WORK_ROOT/venv/bin/python"
"$PYTHON" tests/test_weak_pseudo.py
"$PYTHON" - <<'PY'
from cs163_rfi import paths
from cs163_rfi.weak_data import prepare
assert paths.ANNOTATIONS_DIR is not None and paths.UNLABELLED_DIR is not None
prepare(paths.ANNOTATIONS_DIR, paths.UNLABELLED_DIR, paths.WEAK_DATA_DIR,
        paths.RESULTS_DIR / "weak_pseudo_v1", rounds=3, add_per_round=100)
print("Frozen data preparation completed.", flush=True)
PY
