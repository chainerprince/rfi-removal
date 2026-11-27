#!/bin/bash
#SBATCH --account=mlprojects
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:45:00
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
: "${RFI_WORK_ROOT:?}" "${RFI_REAL_DATA:?}" "${RFI_RAW_ROOT:?}" "${RFI_DECODER_CHECK:?}" "${RFI_REAL_CONTEXT_PREVIOUS:?}" "${RFI_REAL_CONTEXT_CHECKPOINT:?}" "${RFI_REAL_CONTEXT_DEPTH:?}" "${RFI_REAL_CONTEXT_OUTPUT:?}"
rfi_flags=()
if [[ "${RFI_REAL_CONTEXT_ALL96:-0}" == 1 ]]; then rfi_flags+=(--include-all96); fi
"$RFI_WORK_ROOT/notebook-venv/bin/python" scripts/rescore_real_context.py \
 --previous "$RFI_REAL_CONTEXT_PREVIOUS" --checkpoint "$RFI_REAL_CONTEXT_CHECKPOINT" --depth "$RFI_REAL_CONTEXT_DEPTH" \
 --real-data "$RFI_REAL_DATA" --raw-root "$RFI_RAW_ROOT" --decoder-check "$RFI_DECODER_CHECK" \
 --output "$RFI_REAL_CONTEXT_OUTPUT" "${rfi_flags[@]}"
