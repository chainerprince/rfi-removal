# Context-controlled depth and selected-model transfer

## Context

The original local-only depth study had a large generalization gap. This study holds robust normalization, row/column global pooling and antenna-mean input fixed while changing convolution depth. It tests whether extra depth still helps once that missing context is present.

## Setup

Feed B, width 16, 2,000 training and 200 validation images, seed 163. Use label-free per-image/feed median/IQR normalization, ten retained good antennas, masked BCE and Adam 0.0003. All arms use maximum 100 epochs, minimum 20, patience 10 and significant AP improvement 0.001. Actual update budgets differ because stopping occurs independently. The verified eight-layer checkpoint is reused; two and four layers are newly trained. Select maximum synthetic-validation pixel AP, with exact ties favoring shallower depth. No test scores select the model.

## Depth results

| Depth | Parameters | Train AP | Validation AP | AP gap | Best epoch | Epochs run |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 3,425 | 0.8943 | 0.6548 | 0.2395 | 52 | 62 |
| 4 | 8,065 | 0.9107 | 0.6468 | 0.2640 | 33 | 43 |
| 8 | 17,345 | 0.9208 | 0.6291 | 0.2917 | 12 | 22 |

The two-layer model wins validation selection with 3,425 parameters. More depth fits training data better but does not improve validation AP in this single-seed comparison. Context helps substantially; it does not eliminate the train/validation gap. These point differences do not establish population-level superiority.

[Depth comparison](depth_comparison.png) and [learning curves](learning_curves.png). Training BCE is online with changing weights; validation BCE is epoch-end. The AP table uses static selected checkpoints on both splits.

## Verification and reproduction

[Verification](verification.json) rechecks all 960 frozen native files, independently decodes native arrays, matches valid/positive pixel counts and reproduces full train/validation AP for both new models. It also reconstructs stopping counters and checks every plotted history row against saved state. The native loader converts stored uint8 power to float32 before normalization; the independent decoder preserves that order exactly.

See [protocol](../../docs/context_depth_followup.md) and the [review notebook](../../notebooks/week_10/context_depth_transfer.ipynb). Rebuild depth figures with `python scripts/plot_context_depth.py`. Weights and per-image histograms remain outside Git. GPU timings elsewhere benchmark the original eight-layer checkpoint; this selected model requires its own latency measurement.

## Frozen selected-model transfer

The selected two-layer checkpoint is unchanged between domains. It was trained on feed B and applied independently to A; the real B/A subsets contain different annotated frames. Synthetic test has 200 images per feed; real evaluation uses all 132 human-labelled frames, 66 per feed. No human/test AP selected this model.

| Feed | Synthetic test AP | Real AP |
|---|---:|---:|
| B | 0.7882 | 0.2797 |
| A | 0.7137 | 0.1861 |
| pooled | 0.7460 | 0.2336 |

The eight-layer reference reaches 0.7598 synthetic / 0.4028 real pooled AP on the same cohorts. Thus the synthetic-validation winner transfers worse here; higher validation AP does not guarantee stronger real-data detection. These are single-seed point comparisons, and the four-layer model was not selected for external test evaluation.

Real masks fill human boxes, unlike injected pixel truth. There is zero exact training-background-block overlap, but 86/132 real frames share training source events. The observed gap combines data and label-definition differences; it does not isolate a causal polarization or domain effect.

[Transfer table](selected_transfer.csv) and [figure](selected_transfer.png). Corrected real inputs select the final feed axis in packed `(integration, antenna, frequency, two time samples, feed)` voltages. The official complex-voltage decoder verifies both feeds and local/10/96-antenna means; all raw-source and cached-label hashes match the frozen protocol. Earlier matched10 real scores are superseded. Model weights and native synthetic scores are unchanged.

Reproduce with `scripts/context_depth_transfer.py --transfer-output` pointing to the corrected private output, or create a fresh versioned output using the corrected loader. `scripts/rescore_real_context.py` reuses verified synthetic scores and reruns real inference only; `scripts/check_real_voltage_decoder.py` is its official decoding gate.
