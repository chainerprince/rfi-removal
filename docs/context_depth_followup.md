# Context-controlled injection depth follow-up

## Historical ten-antenna study

The original 2/4/8-convolution sweep studies local-only models. This follow-up holds robust normalization, row/column pooling and antenna-mean context fixed while varying depth. It separates model capacity from missing spatial and array context.

This follow-up adds depths 2 and 4 with those same contexts, retaining the verified eight-layer checkpoint as an anchor only after exact identity/provenance checks. Fixed controls: feed B, width16, 2,000 training/200 validation images, robust per-image/feed median/IQR normalization, local and context channels normalized separately, masked BCE, Adam3e-4, seed163 and identical sampler order. Maximum100 epochs, minimum20, patience10 and significant validation AP gain0.001 match the frozen diagnostic. Maximum validation AP selects checkpoints/depth; the test set is never used by this sweep. One seed and depth-dependent parameter count limit conclusions.

`context_depth.py` leaves the frozen original implementation unchanged. Depth8 has identical state keys, initialized weights, outputs and gradients. Preparation reconstructs context arrays and fingerprints source/data metadata. GPU preflight checks native shapes, finite outputs/gradients and decreasing optimization loss for every depth. Runs save resumable optimizer/RNG state and fully rescore static training and validation at the selected checkpoint. Generated results go to ignored local `results/context_depth_v1`; preserve them in private project storage. Weights stay under the configured private checkpoint root. No outputs are committed.

Run preparation on CPU, preflight on the intended GPU, then independent depths2/4 after the preflight succeeds. Finally summarize after both jobs complete. Use `slurm/run_context_depth.sh` with `RFI_CONTEXT_DEPTH_MODE` set to `prepare`, `preflight`, `run`, or `summarize`; training also requires `RFI_CONTEXT_DEPTH=2` or `4`. The same configured injection dataset, checkpoint root and installed v2 starter package as the existing diagnostic are required. A source/input change fails closed; use an isolated experiment namespace rather than overwriting an existing recipe. The reused depth8 anchor was already tested in the prior publication study; this is a validation-controlled follow-up, not a newly untouched test study.

After both training jobs succeed, `slurm/run_context_depth_transfer.sh` summarizes the validation-only sweep, rebuilds `depth_comparison.png` and `learning_curves.png`, freezes the winning checkpoint and evaluates its identical weights on both test domains. `selected_transfer.csv` and `selected_transfer.png` keep this follow-up separate from the previously published eight-layer results. The loss curves distinguish online training BCE from epoch-end validation BCE; the final AP bars use static checkpoints on both splits.

Transfer adapts the loader, not the learned layers: preserve `[local-feed power, same-feed antenna mean]`, time/frequency axis order, normalization and output-mask coordinates. The B-trained detector runs separately on each feed; an unannotated partner is excluded from metrics. The selected checkpoint hash is checked before and after inference. Changing feature/output channel counts would require a separately declared fine-tuning study and cannot be called same-weights transfer.


Raw real-data axes are `(integration, antenna, frequency, time sample, feed)`. Verify the adapter against official complex-voltage decoding before interpreting transfer. Saved-result notebook cells require the corresponding external result bundle.

## Controlled full-array correction

Generate the 96-axis export with the supplied kit's `--antennas all --bad-antennas ignore`, in a new directory. Numeric `--antennas 96` requests 96 good antennas and fails when any are flagged; an existing output directory can silently reuse older recordings.

The corrected entry points are `cs163_rfi.controlled_injection_data` and `cs163_rfi.controlled_injection`. They retain the original physical target images, split membership and row order, while reading the regenerated 96-axis source recordings. Injection context averages all source antennas except flagged bad axes, independently of the selected targets. Human evaluation uses the frozen all-96 cache. This preserves the encoder study’s human inputs; the older flat-model transfer used matched ten-antenna context, so its comparison also changes human context from ten to 96. Injection context excludes flagged bad antennas, whereas human context retains all 96.

Preparation requires the regenerated dataset's `target_context_protocol.json`, `verification.json` and `preflight.json`. It verifies every payload checksum, maps retained indices through physical antenna IDs, checks joint background/template split isolation and independently reconstructs every context mean. Preparation extracts only the original 2,000 training and 200 validation rows, whether the historical manifest also contains test rows or not; held-out test targets remain in their separate protocol. Use a new output namespace. Both the eight encoder-level models and the full-resolution 2/4/8-convolution models train from scratch; the historical eight-layer anchor is not reused. Local-only paired scaling inputs remain unchanged and require an invariance check rather than retraining.

```bash
python -m cs163_rfi.controlled_injection_data \
  --source-root "$FULL_ARRAY_BUNDLE" --old-manifest "$OLD_LEVELS_MANIFEST" \
  --old-flat-manifest "$OLD_FLAT_MANIFEST" --output "$PREPARED"
python -m cs163_rfi.controlled_injection configure \
  --root "$RUN" --prepared "$PREPARED" --old-levels-config "$OLD_LEVELS_CONFIG" \
  --historical-levels-source "$OLD_LEVELS_SOURCE" --old-flat-recipe "$OLD_FLAT_RECIPE"
python -m cs163_rfi.controlled_injection approve-profile --root "$RUN"
python -m cs163_rfi.controlled_injection profile --root "$RUN"  # GPU allocation
```

Inspect `native_preflight.json`: all eleven arms must pass native-shape optimization, initialized-weight and historical forward/gradient parity checks. Review the measured cold/warm input costs and GPU memory before `approve-training --root "$RUN"`. Then run `train-levels --index 0` through `7`, and `train-flat --index 8` through `10`, inside GPU allocations. These explicit approval commands generate checksum-bound receipts; they never launch scheduler jobs themselves. The reusable Slurm entry point is `slurm/run_controlled_injection.sh`: set `RFI_CONTROLLED_ROOT`, `RFI_WORK_ROOT` and `RFI_CONTROLLED_MODE=profile`, then submit a short GPU pilot. After approval, `RFI_CONTROLLED_MODE=train sbatch --array=0-10%4 slurm/run_controlled_injection.sh` runs all arms with at most four concurrent GPUs.

Request at least 128 GiB of host RAM for the 84 GiB native working set to avoid repeated page-cache eviction.

The original stopping rules remain: minimum 20 epochs, patience 10, improvement 0.001; encoder-level runs can extend their 100-epoch cap to 200, while the historical flat-depth cap is 100. Reaching a cap is not convergence. `freeze --root "$RUN"` checks all saved states and rejects budget-limited arms pending an explicit review. Reproduce exact training/validation AP and compare saved best/last states before selecting a checkpoint or opening human evaluation. Preserve the original synthetic checkpoint and normalization for the separate synthetic-to-injection transfer experiment.

### Frozen-checkpoint evaluation

Use `scripts/evaluate_controlled_injection.py` in compute allocations; it never trains models. Freeze all eleven arms first. The metric preflight uses only synthetic native-sized scores and checks the repository AP implementation against scikit-learn, including ties, underflow and event-weighted bootstrap. Its receipt pins the metric source, evaluator and runtime.

```bash
python -m cs163_rfi.controlled_injection freeze --root "$RUN"
METRIC_SHA=$(python -c 'from cs163_rfi import exact_metrics; import hashlib; from pathlib import Path; print(hashlib.sha256(Path(exact_metrics.__file__).read_bytes()).hexdigest())')
python scripts/evaluate_controlled_injection.py metric-preflight \
  --output "$METRIC_RECEIPT" --expected-metric-sha256 "$METRIC_SHA"  # GPU
python scripts/evaluate_controlled_injection.py configure \
  --root "$RUN" --output "$EVALUATION" --metric-receipt "$METRIC_RECEIPT" \
  --expected-metric-sha256 "$METRIC_SHA"
python scripts/evaluate_controlled_injection.py validation-ap --output "$EVALUATION"  # GPU
python scripts/evaluate_controlled_injection.py training-ap --output "$EVALUATION"    # GPU
```

Training AP covers all 2,000 images at the frozen best checkpoint of each of the eleven models. Validation covers all 200 images for both best and last states of all eleven arms. Review raw-logit, probability and historical histogram AP, including rankings and best/last reversals. `approve-validation` retains the original saved-best policy and chooses each family's winner using injection validation only. If score ordering differs or AP differs by more than 0.001, it requires the explicit `--accept-score-fidelity` review flag; that flag does not replace a checkpoint.

```bash
python scripts/evaluate_controlled_injection.py approve-validation --output "$EVALUATION"
python scripts/evaluate_controlled_injection.py prepare-human --output "$EVALUATION" \
  --human132 "$HUMAN132_MANIFEST" --strict27 "$STRICT27_MANIFEST" \
  --old-overlap "$SOURCE_OVERLAP_RECEIPT" --context-transition "$HUMAN_CONTEXT_RECEIPT"
python scripts/evaluate_controlled_injection.py prepare-injection --output "$EVALUATION"
python scripts/evaluate_controlled_injection.py approve-human --output "$EVALUATION"
python scripts/evaluate_controlled_injection.py approve-injection --output "$EVALUATION"
python scripts/evaluate_controlled_injection.py human-ap --output "$EVALUATION"     # GPU
python scripts/evaluate_controlled_injection.py injection-ap --output "$EVALUATION" # GPU
python scripts/evaluate_controlled_injection.py export --output "$EVALUATION"
```

Input preparation computes predetermined per-image/feed statistics without model predictions or label-dependent fitting. Each injection feed gets its own context, normalization, mask and ignore geometry. Human evaluation includes all eight encoder models, the validation-selected flat model and the newly trained eight-layer reference, deduplicated when identical. Injection-test evaluation includes the latter two on the original 200 physical targets per feed. The human benchmark retains the 132 shared-source frames and strict 27-frame subgroup; source-event bootstrap intervals use shared draws across models and suppress unsupported intervals.

`reports/model_ap.csv`, `selected_transfer.csv` and `pixel_ap_ci.csv` contain final exact raw-logit Pixel AP. `final_verification.json` rechecks checkpoint/report hashes, full-pixel coverage, cohort support, paired draws and selection gates before marking results verified. Keep these outputs, score arrays, private manifests and weights outside Git. The output-free `context_depth_transfer.ipynb` displays an external verified result bundle.
