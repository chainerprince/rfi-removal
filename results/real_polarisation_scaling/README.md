# Two-polarisation scaling results

All five runs and the final independent audit completed on 20 November 2026; the audit finished at 03:42 Pacific. Each image contains both feeds, with separate predicted masks. The fixed holdouts contain 100 validation and 100 test images.

| Training images | Test AP | Precision | Recall | F1 | Best / final epoch |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.110905 | 0.1631 | 0.1517 | 0.1572 | 47 / 50 |
| 200 | 0.118185 | 0.1631 | 0.1566 | 0.1598 | 40 / 42 |
| 500 | 0.148918 | 0.2660 | 0.1712 | 0.2084 | 63 / 65 |
| 1000 | 0.160872 | 0.3538 | 0.1731 | 0.2324 | 66 / 76 |
| 2000 | 0.161034 | 0.4427 | 0.1690 | 0.2447 | 51 / 61 |

AP improves with training size, but the difference between 1,000 and 2,000 images is only 0.000162. This single-seed experiment does not establish a significant difference. At 2,000 images the validation-selected cutoff gives about 44% precision and 17% recall, so most labelled interference remains undetected at that operating point.

Every checkpoint was selected by validation AP. One global cutoff per model maximized validation F1 and was frozen before evaluating the shared test set. Both feeds use independent sigmoid outputs. Ignored pixels contribute to neither loss nor metrics. AP uses 65,536 probability bins.

Verification passed for all five checkpoints: hashes, architecture, finite weights, normalization, stopping histories, validation/test pixel counts, independently recomputed scikit-learn AP, validation-F1 cutoffs, and confusion counts. The nine real-record loader comparisons and all 960 dataset-file checksum checks passed. The full background/template event catalogs have zero cross-split event overlap. All nine scientific setup tests passed in the training runtime. The notebook executed successfully on HPC with training disabled and locally using only the saved aggregate results.

Read [completed_results.csv](completed_results.csv) for full pooled/per-feed scores, [verification.json](verification.json) for the result audit, [protocol_summary.json](protocol_summary.json) for sampling and source-isolation evidence, and [runtime_summary.json](runtime_summary.json) for the matching H200 runtimes. [scaling_scores.png](scaling_scores.png) shows the comparison. Each `n_XXXX` directory contains its history, normalization, frozen selection, score histograms and result.

The test measures injected held-out data, not naturally occurring hand-labelled RFI. Antennas from the same recording are correlated, and only one seed was run per size. Earlier starter-grid scores use different data and threshold calibration and are not directly comparable.

Raw observations, full image/source identities, package inventories and checkpoints remain with the private HPC experiment. Weights follow `CHECKPOINT_DIR / "real_polarisation_scaling" / "n_XXXX" / "best.pt"`. See the [notebook protocol](../../notebooks/week_04/README.md) for generation and rerun procedures.
