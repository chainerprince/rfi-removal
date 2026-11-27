# Injection-depth generalization review

All nine saved best-validation-AP checkpoints were evaluated without retraining. Training and validation use the same weights, evaluation mode, normalization, valid-pixel masks and BCE definition. AP reproduced to numerical precision for both splits; validation score histograms matched the saved originals exactly. Dataset pixel counts and frozen implementation SHA also passed. No test set was evaluated.

## Findings

Across three seeds, the 8-layer model has training/validation AP 0.51028/0.03619 and matched BCE 0.009268/0.012427. Validation BCE is about 34% higher, not fourteen times higher. AP and BCE are different metrics and their numerical scales cannot be compared.

RFI-positive conditional BCE is 3.3512 on training versus 6.0751 on validation; background BCE is 0.001370 versus 0.001971. Positive pixels constitute only 0.2358%/0.1722% of training/validation valid pixels, so pooled BCE hides much of the positive-class error. Conditional losses are diagnostics, not a change to the training objective.

The AP gap is real and consistent with overfitting and/or a train/validation distribution difference. Existing validation AP curves mostly improve and plateau; two 8-layer seeds have small final declines, while the third peaks at the final epoch. This does not show a large late-stage collapse. Earlier stopping alone is unlikely to eliminate the gap, since the reported checkpoints already maximize validation AP among saved epochs.

About 97% of validation positive pixels are in carrier or mixed recordings. Family-specific diagnostics show poor validation generalization within families as well; the family mix alone does not explain the gap. Family AP is prevalence-dependent and some validation families have very few positive pixels, so family rankings require caution. These observations do not isolate memorization from background, injection-strength or morphology differences.

## Files

- `matched_checkpoint_losses.png`: mean and sample SD across three seeds; static checkpoint losses, not epoch histories.
- `matched_checkpoint_metrics.csv`: all nine checkpoints, both splits, pooled and conditional BCE plus AP.
- `family_metrics.csv`: AP and pixel counts by interference family.
- `diagnostics_seed_*.json`: verification evidence, checkpoint hashes and raw diagnostics.
- `summary.csv`: means and sample SD.
- `../learning_curves.png`: original online training BCE and validation AP histories. Validation BCE was not recorded per epoch and cannot be reconstructed from only the best checkpoints.

Next checks should focus on grouped, family-aware generalization and qualitative false negatives/positives, rather than concluding that more epochs or more capacity alone will solve detection. Preserve the test set for final evaluation. Future training should log matched training/validation BCE and positive/background components each epoch.

## Additional implementation audit

Rebuilt the native manifest directly from the catalog and recording metadata; all identifying/split/antenna fields matched the frozen manifest. Checked all 2,000 training and 200 validation inputs against independent native-array slicing and packed-mask decoding, the official loader, and the training Dataset adapter. Power normalization, truth, valid masks and tensor dimensions agreed exactly throughout. Recomputed training-clean normalization also matched the saved values exactly.

All seven existing scientific tests passed: supplied-notebook AST parity (except the installed-package adapter), architecture/parameter counts, receptive fields, ignored-pixel loss gradients, AP ties/ignore/calibration, cross-depth shuffle order and training-only normalization. Code inspection found no sigmoid-before-BCE, training/validation preprocessing mismatch, disabled training gradients, validation optimizer updates or wrong checkpoint selection.

For seed 163, depth 8, an additional fixed random sample of 8,192 valid pixels per image compared exact scikit-learn AP on raw scores with AP on the reported quantized scores. Training: raw probability AP 0.507418 versus binned AP 0.507378 (16,384,000 sampled pixels). Validation: raw probability AP 0.043230 versus binned AP 0.043221 (1,638,400 sampled pixels). These are diagnostic subsample APs, not replacements for the full benchmark scores. Quantization does not explain the large gap in this audit. Raw logits gave essentially the same result.

The same dataset cohort does not guarantee matched independent cases: the saved splits are isolated by observation events and measured RFI templates. Training has 200 injected recordings, 122 background blocks and 53 background events; validation has 20 injected recordings, 14 background blocks and six background events. The 10 antennas within a recording are related cases. This audit found no implementation error accounting for the gap, but does not prove that the supplied label generator or experimental design is ideal. A useful next diagnostic would compare within-training held-out recordings against the event-held-out validation split, with matched interference families/strengths, without tuning on the test set.

Machine-readable audit evidence: `implementation_audit.json`. The all-image alignment checks cover every training and validation input; the raw-score AP comparison is a pixel subsample and one checkpoint only. No training or shared-data changes were made.

## Normalization and architecture findings

The original depth implementation matches its supplied notebook, but it does not implement the subsequently requested per-image/per-polarization normalization or the axial/antenna context of the human-label models. It uses a single scalar mean/std pooled over clean training antennas in feed B. Clean feed-B image means range from 3.2809 to 4.9434 in training and 3.8442 to 4.5833 in validation; standard deviations vary similarly. These measurements establish scale variation, not its causal effect on AP.

The plain depth-2/4/8 models have theoretical receptive fields of 5x5, 9x9 and 17x17 pixels, confirmed by gradient-support tests. Effective learned receptive fields can be smaller. There is no global pooling, downsampling or antenna-mean channel. Thus a deeper local network can learn more local patterns while remaining unable to use long-range spectral/time morphology or spatial array context. This is a plausible contributor, not a demonstrated explanation for the entire gap.

A separate single-seed 2x2 diagnostic is launched under `results/injection_depth_ablation_v1`: original/global/plain reference, robust/plain, global/context, robust/context. The robust transform is label-free per-image/feed median and IQR scaling. The context bundle adds axial feature pooling and a mean over the 10 retained good antennas, not the unavailable 96 antennas. All other training/split/selection settings stay fixed. Native-resolution preflight passed before training. The two context additions are bundled, so their individual effects remain unseparated. Per-image normalization can also remove informative absolute power or shift under high RFI occupancy; its value must be measured rather than assumed.
