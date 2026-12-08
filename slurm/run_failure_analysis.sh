#!/bin/bash
# Regenerate every result of notebooks/week_10/combined_failure_analysis.ipynb, then execute the notebook.
# CPU only (about 1 hour). Needs in .env: RFI_KIT_DIR, RFI_FULL96_INJECTION_DIR, RFI_CHECKPOINTS_ROOT and
# RFI_NAME (weights: $RFI_CHECKPOINTS_ROOT/$RFI_NAME/failure_analysis/{best_weights,gcnn_inj96}.pt), and the
# kit's dsa110_rfi package installed in the environment (python -m pip install --no-deps -e "$RFI_KIT_DIR").
# Submit from the repository root:  sbatch slurm/run_failure_analysis.sh
#SBATCH --job-name=rfi-failure-analysis
#SBATCH --account=mlprojects
#SBATCH --partition=expansion
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
PYTHON="${RFI_PYTHON:-$PWD/.conda/bin/python}"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 PYTHONUNBUFFERED=1

# scores of both models on the three test sets: injected, human-labelled, AI-labelled
for MODEL in best_weights gcnn_inj96; do
    "$PYTHON" -m cs163_rfi.failure_event_recall infer --model "$MODEL"
    for TEST in v1_human ai_labelled; do
        "$PYTHON" -m cs163_rfi.failure_human predict --model "$MODEL" --test "$TEST"
    done
done
# cost of each kind of error for best_weights: exact injected power per pixel, measured excess in each box
"$PYTHON" -m cs163_rfi.failure_injected_inr resim --model best_weights
for TEST in v1_human ai_labelled; do
    "$PYTHON" -m cs163_rfi.failure_human prepare --model best_weights --test "$TEST"
done
# the script's boxes on the human-labelled frames; AP and pixel counts of every test set
"$PYTHON" -m cs163_rfi.failure_compare heuristic
"$PYTHON" -m cs163_rfi.failure_compare summary

# a kernel for this exact interpreter (the environment's default python3 kernel may point elsewhere)
"$PYTHON" -m ipykernel install --prefix "$(dirname "$(dirname "$PYTHON")")" \
    --name rfi-failure-analysis --display-name 'Python (RFI failure analysis)'
mkdir -p executed_notebooks
"$PYTHON" -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 \
    --ExecutePreprocessor.kernel_name=rfi-failure-analysis \
    --output-dir executed_notebooks notebooks/week_10/combined_failure_analysis.ipynb
echo "Executed notebook: executed_notebooks/combined_failure_analysis.ipynb"
