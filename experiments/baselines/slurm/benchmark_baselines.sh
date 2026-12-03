#!/bin/bash
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
: "${RFI_WORK_ROOT:?}" "${RFI_INJECTION_DATA_DIR:?}" "${RFI_BASELINE_BACKGROUNDS:?}" "${RFI_BASELINE_RECIPE:?}" "${RFI_BASELINE_RUNTIME_OUTPUT:?}" "${RFI_BASELINE_RUNTIME_DEVICE:?}" "${RFI_BENCH_INPUT:?}" "${RFI_BENCH_INPUT_SHA:?}"
"$RFI_WORK_ROOT/notebook-venv/bin/python" -m cs163_rfi.baseline_runtime \
 --dataset "$RFI_INJECTION_DATA_DIR" --backgrounds "$RFI_BASELINE_BACKGROUNDS" \
 --recipe "$RFI_BASELINE_RECIPE" --output "$RFI_BASELINE_RUNTIME_OUTPUT" \
 --sample-id 220 --device "$RFI_BASELINE_RUNTIME_DEVICE" \
 --model-input "$RFI_BENCH_INPUT" --model-input-sha256 "$RFI_BENCH_INPUT_SHA" \
 --threads 1 --warmup 5 --iterations 20
