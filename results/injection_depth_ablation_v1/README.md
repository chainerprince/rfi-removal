# Normalization and context diagnostic

This single-seed follow-up tests two possible contributors to the injection-depth train/validation gap. The original experiment remains unchanged.

| Arm | Normalization | Spatial/array context |
| --- | --- | --- |
| global_plain | Original pooled clean-training mean/std | Original 8-layer local CNN; completed reference |
| robust_plain | Per-image median and IQR scale | Same 8-layer local CNN |
| global_context | Original pooled clean-training mean/std | 8-layer CNN + axial feature pooling + retained-good-antenna mean input |
| robust_context | Per-image median and IQR scale | Same context model |

The robust transform uses linear power: `(power - median) / max(IQR / 1.3489795, 1)`. Statistics are computed separately for each input image/feed, without truth or ignore masks. The scale floor is one stored uint8 power unit. The context channel is normalized separately under the robust policy. Feed B is retained throughout to isolate the original depth experiment; this is not a new two-polarization benchmark.

All available retained good antennas contribute to context. The injection dataset retains 10 antennas per recording, so this is not the 96-antenna context used in the human-label experiment. Masks remain specific to the target antenna/feed and are never averaged. Context combines two additions; this diagnostic cannot distinguish axial pooling's effect from antenna averaging's effect.

All arms use the same 2,000 training and 200 validation images, seed 163, independent sampler RNG, unweighted valid-pixel BCE, Adam 3e-4, maximum 100 epochs, minimum 20, patience 10 and significant AP improvement 0.001. The best validation-AP checkpoint is selected. Original global/plain results are reused from the completed, source-frozen run. This is a single-seed diagnostic; repeat promising findings across seeds before making strong causal claims. The test set is not used.

Validation BCE and its positive/background components are logged each epoch. Online training BCE reflects changing weights during an epoch; matched static train/validation AP and BCE are evaluated at completion. Results will be written to `comparison.csv`, `comparison.png` and `status.json` by the dependent finalizer.

Preflight checks cover exact robust quantiles, constant-image safety, correct antenna averaging axes, long-range axial gradients, native-resolution model geometry, finite gradients, decreasing optimization loss and exact original-input parity. Training jobs depend on successful preflight. Checkpoints and derived context caches stay outside the repo under the configured checkpoint root.

Jobs: preparation 8393264; preflight 8393403; robust/plain 8393424; global/context 8393425; robust/context 8393426.
