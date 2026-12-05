#!/bin/bash
# Regenerate every result of notebooks/week_10/combined_failure_analysis.ipynb, then execute the notebook.
# CPU only (about 30 minutes). Needs in .env: RFI_KIT_DIR, RFI_FULL96_INJECTION_DIR, RFI_CHECKPOINTS_ROOT,
# RFI_NAME (weights: $RFI_CHECKPOINTS_ROOT/$RFI_NAME/failure_analysis/<model>.pt), and the kit's dsa110_rfi
# package installed in the environment (python -m pip install --no-deps -e "$RFI_KIT_DIR").
# Submit from the repository root:  sbatch slurm/run_failure_analysis.sh
#SBATCH --job-name=rfi-failure-analysis
#SBATCH --account=mlprojects
#SBATCH --partition=expansion
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
PYTHON="${RFI_PYTHON:-$PWD/.conda/bin/python}"
MODEL="${RFI_FAILURE_MODEL:-gcnn_inj96}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

# injected full-96 test split: scores, exact injected power, frames
"$PYTHON" -m cs163_rfi.failure_event_recall infer --model "$MODEL"
"$PYTHON" -m cs163_rfi.failure_injected_inr resim --model "$MODEL"
"$PYTHON" -m cs163_rfi.failure_gallery build --model "$MODEL"
# human-labelled v1 frames: scores, measured excess, frames
"$PYTHON" -m cs163_rfi.failure_human predict --model "$MODEL"
"$PYTHON" -m cs163_rfi.failure_human prepare --model "$MODEL"
"$PYTHON" -m cs163_rfi.failure_human gallery --model "$MODEL"

# a kernel for this exact interpreter (the environment's default python3 kernel may point elsewhere)
"$PYTHON" -m ipykernel install --prefix "$(dirname "$(dirname "$PYTHON")")" \
    --name rfi-failure-analysis --display-name 'Python (RFI failure analysis)'
mkdir -p executed_notebooks
"$PYTHON" -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 \
    --ExecutePreprocessor.kernel_name=rfi-failure-analysis \
    --output-dir executed_notebooks notebooks/week_10/combined_failure_analysis.ipynb
echo "Executed notebook: executed_notebooks/combined_failure_analysis.ipynb"
