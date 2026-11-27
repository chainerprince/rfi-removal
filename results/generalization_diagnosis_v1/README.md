# Diagnosis of the injection-depth train/validation AP gap

The evidence supports **source-pool generalization failure plus insufficient model context**. The AP gap is genuine; loading/evaluation checks passed. The study does not identify a unique causal percentage for background novelty, RFI-template novelty, morphology or signal strength, because these factors are coupled in the saved dataset.

## Controlled results

All scores below are pooled **valid-pixel AP** from the same selected checkpoint for training and validation. Seed 163; 2,000 training images from 200 recordings and 200 validation images from 20 recordings. This experiment uses **feed B only**. Antenna context averages the ten retained good antennas, not 96. Targets remain specific to the local antenna/feed.

| Configuration | Parameters | Train AP | Validation AP |
| --- | ---: | ---: | ---: |
| Original local CNN | 16,417 | 0.5117 | 0.0364 |
| Robust normalization only | 16,417 | 0.5403 | 0.0377 |
| Original normalization + both contexts | 17,345 | 0.9243 | 0.5097 |
| Robust normalization + both contexts | 17,345 | 0.9208 | 0.6291 |
| Robust + antenna mean only | 16,561 | 0.7349 | 0.1661 |
| Robust + axial pooling only | 17,201 | 0.7753 | 0.3022 |
| Robust + parameter-matched local control | 17,345 | 0.5388 | 0.0367 |

[Comparison and learning curves](diagnosis_comparison.png) · [Exact scores and losses](completed_comparisons.csv)

**Context is useful information, not simply extra parameters.** The full-context model and the local parameter control both have 17,345 parameters and identical initialized tensors. Their validation APs are 0.6291 and 0.0367. Antenna averaging alone reaches 0.1661; row/column pooling alone reaches 0.3022. Their combination performs best in this diagnostic. The original eight-convolution CNN has a theoretical receptive field of only 17×17 pixels and has neither input antenna means nor axial pooling.

**Normalization is an interacting factor, not the main explanation by itself.** Replacing the pooled training scalar with label-free per-image/feed median and IQR scaling barely improves the local CNN (0.0364 → 0.0377), but improves the context model (0.5097 → 0.6291). Robust scaling is `(power − median) / max(IQR / 1.3489795, 1)`, in stored linear-power units; local and antenna-mean channels are scaled separately. Neither labels nor ignore masks enter these statistics.

## Why the same broad domain still gives a large gap

**The local model transfers to new recordings from familiar source pools.** A separate, background-block-disjoint probe trains on 1,480 images and holds out 520 images from observation events still represented in training. The original 200-image validation set contains unseen observation events. The same selected local model scores:

| Population | Pixel AP |
| --- | ---: |
| Training | 0.5404 |
| Familiar-event held-out recordings | 0.5514 |
| Unseen-event validation | 0.0359 |

This argues against memorizing individual training frames as the whole explanation. After matching family, recording-level reference-strength bands and class proportions, familiar/unseen AP remains **0.4285 / 0.0451**. This comparison covers **77.8% of validation positives** and excludes the weak-carrier cell with no matching support. The familiar subset also excludes three recordings with unseen measured-template events. Background and template novelty remain confounded; this is not proof that background novelty alone causes the drop.

[Event comparison](event_generalization.png) · [Matching details](difficulty/event_holdout/summary.json) · [Excluded cells](difficulty/event_holdout/matching_support_audit.json)

**Validation positives are less distinguishable by local power.** Raw-power ROC AUC is 0.651 in training versus 0.537 in validation. Positive/background power means are 9.69/4.13 versus 5.44/4.48. Within mixed recordings, AUC is 0.642 versus 0.535. These measurements establish a local-contrast difference even without a trained model; they do not bound what a spatial model could achieve. Weak, persistent structures can benefit from aggregation beyond a small patch.

**Positive-pixel composition also differs.** Impulses contribute 25.4% of training positives but 0.7% of validation positives; carrier and mixed recordings contribute 97.1% of validation positives. Standardizing the original CNN's training predictions to validation's family/strength/class mixture lowers training AP from 0.5117 to 0.4156, still above 0.0364. Coarse composition explains part, but not all, of the gap. AP weights pixels: millions of correlated pixels do not imply millions of independent examples. Validation contains only six background observation events.

[Input separability](power_separability/input_separability.png) · [Family comparison](family_comparison.png)

## What the diagnosis does and does not establish

The original local model already fails on training carriers (AP 0.0343). Robust context raises carrier AP to 0.8672 training / 0.8042 validation, supporting a context limitation for that family, with only one carrier validation recording. Mixed and radar generalization remain imperfect. The robust-context overall gap is still 0.2917. Selected error panels show [recovered structure](qualitative/large_gain_1.png), [a second recovery](qualitative/large_gain_2.png), [a remaining localized-transient miss](qualitative/remaining_failure.png), and [clean false positives](qualitative/clean_false_positives.png); they are illustrative extremes, not an error-frequency estimate. Display-only temporal pooling preserves rare targets; all metrics use native pixels.

Validation AP generally improves and plateaus rather than showing a dramatic late collapse. Reporting already selects the highest validation-AP checkpoint, so simply stopping earlier is not an established remedy. Original validation BCE was not logged per epoch; [matched saved-checkpoint losses](../injection_depth_v1/generalization_review/matched_checkpoint_losses.png) provide the valid loss comparison. New runs record validation BCE and its positive/background components each epoch.

These are single-seed controlled diagnostics, not multi-seed confidence estimates. The original depth study's three seeds consistently performed poorly. No final test-set evaluation or tuning was used. These findings concern the injected, feed-B experiment and do not directly establish why human-box pseudo-label learning succeeds or fails.

The supported next baseline retains robust per-image/feed normalization plus axial and antenna context. Further validation should add independent held-out source events, report family/source breakdowns alongside primary pixel AP, and repeat the useful controls across seeds.

## Verification and reproduction

The private execution audit verified seven new runs: source/checkpoint hashes, finite weights/metrics, best-epoch selection, stopping rules, background/recording split boundaries, unchanged original source/input inventory, valid/positive counts and independent AP rescoring. All 2,200 inputs were checked against official/native decoding; all 220 context recordings were reconstructed independently from power only. A raw-score subsample check found negligible AP-binning effects. No labels enter context features or robust normalization.

Sources are in `src/cs163_rfi/{depth_ablation,context_diagnosis,event_generalization}.py`; controllers and auditors are in `scripts/depth_experiment/`. Weights and operational runtime/backup records stay outside the published results under the configured checkpoint root. Scientific configurations, histories and summary metrics accompany the result folders. Published [native-resolution preflight checks](../injection_depth_ablation_v1/preflight.json), [context checks](../injection_context_components_v1/preflight.json) and [input-count verification](power_separability/verification.json) provide compact supporting records.

To replay saved-weight metrics on HPC, use the recorded environment and configured data/checkpoint roots, then run from the repo inside an allocated GPU session:

```bash
python scripts/depth_experiment/difficulty_diagnosis.py robust_context
python scripts/depth_experiment/difficulty_diagnosis.py event_holdout
```

The first two commands require a GPU. Other accepted arms are `original_global_plain`, `robust_plain`, `global_context`, `robust_antenna_only`, `robust_axial_only`, and `robust_local_capacity`. Training entry points are `python -m cs163_rfi.depth_ablation`, `python -m cs163_rfi.context_diagnosis`, and `python -m cs163_rfi.event_generalization`; their Slurm launchers preserve the recorded protocol and skip completed trials. Fresh training requires isolated output directories. Saved-checkpoint AP has been independently reproduced; full fresh multi-seed training replication is outside this diagnostic.
