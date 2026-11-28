# RFI detection — CS163

Detect interference in native time × frequency power images. Read the notebooks in week order. Week 1 is supplied starter code; Weeks 2–3 contain the team's experiments.

| Week | Notebook | Purpose |
| --- | --- | --- |
| 1 | [Starter and baselines](notebooks/week_01/starter.ipynb) | Load data; run SK, bandpass and combined flagging; inspect errors. |
| 1 | [Baseline comparison](notebooks/week_01/baselines.ipynb) | Corrected pooled validation totals, error examples and optional FAR sweep. |
| 2 | [Grid search](notebooks/week_02/grid_search.ipynb) | CNN/U-Net × widths 8/16 × BCE/MSE/L1 × rates 0.0003/0.001. |
| 2 | [Results](notebooks/week_02/results.ipynb) | Rank the 24 validation results and compare factor means. |
| 3 | [Duty-cycle evaluation](notebooks/week_03/duty_cycle_A_eval_sweep.ipynb) | Compare a fixed U-Net and statistical methods across duty cycles. |
| 3 | [Duty-group training](notebooks/week_03/duty_cycle_B_train_mix.ipynb) | Train with low, high or combined duty cycles. |
| 3 | [Family analysis](notebooks/week_03/family_analysis.ipynb) | Compare pooled error rates with recording-level bootstrap intervals. |
| 3 | [Source strength](notebooks/week_03/source_strength.ipynb) | Analyze the fixed full-data model by power band; optionally train balanced groups. |
| 3 | [Imbalance remedies](notebooks/week_03/imbalance_remedies.ipynb) | Compare foreground crops, focal loss and weighted BCE. |
| 3 | [Dataset scaling](notebooks/week_03/dataset_scaling.ipynb) | Train on nested subsets of 10–100 recordings. |
| 4 | [Real-data starter](notebooks/week_04/starter_real_data.ipynb) | Supplied real-data loading, injection and inspection examples. |
| 4 | [Two-polarisation scaling](notebooks/week_04/two_polarisation_scaling.ipynb) | Grid-selected CNN on 100–2,000 injected paired inputs. |
| 5 | [Human boxes and pseudo-label learning](notebooks/week_05/weak_pseudo_learning.ipynb) | Date-isolated CNN/U-Net self-training with all-96-antenna context and matched human-only controls. |
| 8 | [Injection model depth](notebooks/week_08/injection_model_depth.ipynb) | Supplied 2/4/8-layer full-resolution CNN comparison, width 16, three seeds, feed B; validation only. |
| 9 | [Larger models and pseudo-label continuation](notebooks/week_09/weak_capacity_learning.ipynb) | Wider/deeper axial CNN/U-Net with fixed data; best-teacher versus sequential-student learning and human-only controls. |
| 10 | [Original synthetic-to-real transfer](notebooks/week_10/synthetic_to_real.ipynb) | Original Global CNN on synthetic data and 132 real frames. |
| 10 | [Context-controlled depth and transfer](notebooks/week_10/context_depth_transfer.ipynb) | Validation-selected 2/4/8-layer comparison and frozen-weight transfer. |

The original synthetic **Global CNN** is [global_cnn.py](src/cs163_rfi/global_cnn.py): the no-skip width-8 encoder/decoder with row/column feature pooling, logit pooling and aligned ten-antenna mean power. `make_global_input` produces local-power and antenna-mean channels for the same X polarization; labels remain local. Separate fixed normalization statistics come from clean training recordings. This is distinct from the later injection-trained eight-layer model. Global CNN Pixel AP is 0.8912 train, 0.8137 validation and 0.9004 test; the presentation outline contains the figures.

## Run

Run `bash setup.sh`, configure [.env.example](.env.example) as `.env`, then activate `conda activate ./.conda` and start `python -m jupyter lab`. Use the same kernel and run each notebook from its first cell. See [notebook setup](notebooks/README.md) for Colab and [CONTRIBUTING.md](CONTRIBUTING.md) for the cluster.

`RFI_DATA_DIR` must contain `dataset.csv`. Checkpoints stay outside git under `RFI_CHECKPOINTS_ROOT/RFI_NAME`; metrics and plots go in `results/`. Reusable experiment code lives in `src/cs163_rfi/`; original notebooks are preserved in `notebooks/archive/`.

For the full grid, run all four architecture/width pairs. On the cluster:

```sh
RFI_ARCHITECTURE=cnn RFI_BASE_CHANNELS=8 sbatch slurm/run_unet_grid.sh
```

Repeat for CNN/16, U-Net/8 and U-Net/16. Choose GPU for training. Test evaluation is opt-in where indicated.

## Weeks 1–3 protocol

- **Data:** 200 recordings, ten antennas each; split 100/60/40 by recording. Each antenna input/target is `[1, 4096, 128]`.
- **Normalization:** one mean/std from the five clean training recordings: `4.257218322753906` / `4.2564571117143295`. Statistical flaggers receive raw power.
- **Models:** predict logits. BCE uses logits; MSE/L1 use sigmoid probabilities. CNN/8 has 26,441 parameters; U-Net/8 has 29,321.
- **Selection:** checkpoints use validation AP. The grid matches clean-validation FPR; imbalance/scaling choose validation-F1 thresholds. Test does not select models or thresholds.
- **Metrics:** precision = TP/(TP+FP), recall = TP/(TP+FN), FPR = FP/(FP+TN). Pool native-pixel counts before ratios. Pixel AP summarizes ranking across thresholds; the grid uses 65,536 probability bins.

The best grid CNN uses BCE and learning rate 0.0003: validation AP `0.6408918`, recall `0.6849259`. Compact historical tables are in `results/reference/`; floating-point results can vary across GPU/software versions. Source-strength analysis uses RFI-only groups and a frozen clean-FPR cutoff; the balanced-band training section records its separate validation-F1 protocol.

## Real-data weak-label experiment

Week 5 uses 132 completed, usable human annotations from the unlabelled real dataset. The frozen split is 79/20/33 paired inputs over disjoint training/validation/test dates. Each input has local B/A power and the B/A power averaged over all 96 antennas; only annotated local feeds contribute supervised loss. Both architectures use axial global context from the supplied antenna-comparison notebook, with two output masks.

Pseudo-label rounds use positive agreement, negative agreement and ignored uncertainty, with validation-calibrated gates. Human-only continuation controls have matching training budgets. Validation selects checkpoints and stopping; test evaluation follows a frozen selection file. Results and checks are in [results/weak_pseudo_v1](results/weak_pseudo_v1). **Pixel AP here uses filled human boxes as a coarse proxy**, so it is not directly comparable with the injected pixel-mask results above.

## Context and generalization diagnostics

The [diagnostic report](results/generalization_diagnosis_v1/README.md) separates
normalization, antenna context and row/column global pooling on the injected
dataset. With robust per-image normalization, adding both context components
raised validation pixel AP from `0.0377` to `0.6291` in the matched single-seed
comparison. This is a validation result, not a new held-out test estimate.

## Original synthetic-to-real transfer

The [transfer notebook](notebooks/week_10/synthetic_to_real.ipynb) uses the original synthetic Global CNN checkpoint (`cf2168…523eb`), not the injection-trained model. Historical validation/test Pixel AP is 0.8137/0.9004; newly measured all-132 real Pixel AP is 0.3099 with all96 context and 0.2907 with matched10 context. Weights and fixed training normalization are preserved. See [details](results/original_synthetic_transfer/README.md).

## Separate injection-to-real evaluation

The [separate injection study](results/publication_v1/README.md) compares a frozen injection-trained model against SK and
bandpass baselines and measures inference runtime by GPU type. The same weights
are evaluated on synthetic test masks and all 132 usable human-annotated real
images, without training on those human labels. The model was trained on feed B;
results on other feeds must be reported separately. Ten-antenna mean context
matching training is primary; all-96-antenna mean context is a secondary
sensitivity check. Both include row/column global average pooling.

The 132 images form the external evaluation cohort for this frozen model. They
were previously split 79/20/33 in the separate human-supervised experiments, so
they are not 132 previously untouched project-wide test images. Human boxes are
coarse labels, unlike injected pixel masks; the domain comparison also includes
that label difference. The completed same-weights evaluation gives pooled pixel AP `0.7598` on
synthetic data and `0.4028` on real images. Feed B changes from `0.7999` to
`0.5159`; feed A, which was not the training feed, changes from `0.7201` to
`0.2686`.

Real-data antenna context now follows the official packed time/feed layout, independently verified against complex-voltage decoding. The corrected real AP supersedes the earlier primary figures.

Median FP32 model-forward runtime at batch size one is `23.56 ms` on P100,
`13.17 ms` on V100, `9.70 ms` on L40S and `6.08 ms` on H200. These timings
exclude loading, preprocessing and host/device transfer; consult the study for
the measured tensor shape and protocol.

The [runtime protocol](docs/runtime_protocol.md) adds the official SK/bandpass stages and [published reference timings](docs/runtime_literature.md). Statistical full-block and amortized throughput measurements are distinguished from CNN batch-one forward latency.

## Follow-up experiments

The [presentation outline](docs/presentation_outline.md) separates completed results from pending studies. The [completed context-controlled depth sweep](results/context_depth_v1/README.md) selects two layers on synthetic validation, but that model transfers worse to real data than the eight-layer reference. One seed limits the conclusion. The [AI-label grid](docs/next_experiments.md) awaits the dataset; [heterogeneous weak teachers](docs/multimodel_followup.md) remain a lower-priority controlled follow-up.
