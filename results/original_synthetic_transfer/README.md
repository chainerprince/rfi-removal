# Original synthetic-to-real transfer

The frozen 30,604-parameter **Global CNN** is the earlier original-v1 combined axial-context and antenna-average model, checkpoint `cf2168…523eb`. It is distinct from the injection-trained eight-layer model. Historical validation/test Pixel AP is 0.8137/0.9004; those scores were reused from the earlier run. This study freshly evaluates the same weights on all 132 human-labelled real images.

| Evaluation | Pixel AP |
|---|---:|
| Original synthetic train | 0.8912 |
| Original synthetic validation | 0.8137 |
| Original synthetic test | 0.9004 |
| Real, all96 context | 0.3099 |
| Real, matched10 context (secondary) | 0.2907 |

The primary real result is B 0.3718, A 0.2242, pooled 0.3099. B/A contain different annotated frames; the synthetic training feed is X, so their difference is not a controlled polarization effect.

Each feed uses `[local power, same-feed antenna mean]`. Fixed clean-training local/mean normalization is preserved. Native spatial shape changes from 4096×128 to 4096×384; learned channels, weights and output coordinates are unchanged, with no resizing or fine-tuning. Real context uses all96 as requested; matched10 is predeclared secondary because synthetic training had ten antennas.

The run verifies the original checkpoint, all raw/cache hashes and frozen human protocol, compares first/last data to the official voltage decoder, checks native shapes and confirms the checkpoint is unchanged afterward. Pixel AP uses the same 65,536-bin float64 quantization as the earlier notebook. Human boxes are a coarse proxy for pixel truth, so the gap also changes label definition and prevalence. No real labels select models, normalization or thresholds.

[Summary](transfer_summary.json), [table](comparison.csv), [figure](comparison.png) and [notebook](../../notebooks/week_10/synthetic_to_real.ipynb). Rebuild the plot with `python scripts/plot_synthetic_transfer.py`. For fresh inference, run `python -m cs163_rfi.synthetic_transfer --help`; raw data, model weights and detailed private inventories remain outside Git.

[Training evaluation](training_evaluation.json) freshly scores all 1,000 original training images at the same frozen epoch-36 checkpoint. Pixel AP 0.891177 agrees with independent scikit-learn AP. It is a static checkpoint score, not an invented per-epoch history; no training or threshold selection occurred.
