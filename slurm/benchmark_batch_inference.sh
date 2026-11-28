#!/bin/bash
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:45:00
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
: "${RFI_WORK_ROOT:?}" "${RFI_BENCH_CHECKPOINT:?}" "${RFI_BENCH_SHA:?}" "${RFI_BENCH_INPUT:?}" "${RFI_BENCH_INPUT_SHA:?}" "${RFI_BENCH_OUTPUT:?}"
"$RFI_WORK_ROOT/notebook-venv/bin/python" -m cs163_rfi.batch_inference_benchmark \
 --checkpoint "$RFI_BENCH_CHECKPOINT" --checkpoint-sha256 "$RFI_BENCH_SHA" \
 --input "$RFI_BENCH_INPUT" --input-sha256 "$RFI_BENCH_INPUT_SHA" \
 --output "$RFI_BENCH_OUTPUT" --batch-sizes 1 20 50 100 200 500 --warmup 20 --iterations 100
