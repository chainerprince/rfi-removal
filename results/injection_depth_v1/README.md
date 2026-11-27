# Injection model depth: supplied experiment

The source and protocol are described in the [review notebook](../../notebooks/week_08/injection_model_depth.ipynb) and [implementation guide](../../notebooks/week_08/README.md). The original supplied notebook is retained unchanged in private/ignored storage. [launch.json](launch.json) records the HPC jobs; `complete.json` is written only when all nine trials, backups and notebook execution are verified.

All nine trials completed and passed independent checkpoint rescoring, count checks, input checksum checks, backup verification and review-notebook execution. All arms stopped under the configured patience rule, before the 100-epoch cap. The three parallel seed jobs took 2 h 25 min to 3 h 12 min; independent rescoring took under three minutes per seed.

| Convolution depth | Validation pixel AP, mean ± seed SD | Training pixel AP, mean | Validation recall at FPR ≤ 0.001, mean |
|---|---:|---:|---:|
| 2 | 0.01214 ± 0.00056 | 0.34121 | 0.02206 |
| 4 | 0.01989 ± 0.00070 | 0.44769 | 0.03221 |
| 8 | 0.03619 ± 0.00060 | 0.51028 | 0.04436 |

Depth 8 has the highest validation AP in every seed, but the large training–validation gap remains. Increasing depth also increases receptive field, parameter count and training duration, so this does not isolate depth alone or establish the cause of the gap. These are validation results used for checkpoint selection; the held-out test set remains unevaluated.

Open [the depth comparison](depth_comparison.png), [learning curves](learning_curves.png), or [per-trial values](summary.csv). The executed notebook is saved locally at `executed_notebooks/RFI_injection_model-depth_experiment_executed.ipynb`.

The grid compares plain full-resolution CNNs of depth 2/4/8, width 16, over seeds 163/164/165. Each input is one retained antenna's feed-B power image. There is no resizing or temporal averaging. Nominal receptive fields are 5/9/17; parameter counts are 2,497/7,137/16,417. This is a depth/context/parameter comparison, not a parameter-matched study or a reproduction of the earlier encoder–decoder baseline.

The saved injection dataset is unchanged from the previous scaling experiment. It contains 200/20/20 train/validation/test recordings with ten retained good antennas each. All 2,000 training and 200 validation feed-B images are used; test evaluation is disabled. [data_audit.json](data_audit.json) records valid/positive pixel counts, training-clean normalization and all-file hashing. `dataset_lineage.json` compares these hashes with the historical frozen dataset. Joint background/RFI-template observing-event isolation is checked across splits.

[recipe.json](recipe.json) freezes notebook, implementation, controller, kit-source and input-catalog hashes. [preflight.json](preflight.json) records native-resolution forward/backward checks, learning, checkpoint reloads and original training/evaluation integration. Seven scientific checks verify reference-code parity (except the installed-package import adapter), parameter counts, receptive fields, zero ignored-pixel gradients, clean-only training normalization, AP/FPR and sample-order control. Per-seed runtime files retain GPU, CUDA/cuDNN, driver and package versions.

Training uses the supplied masked BCE, Adam 0.0003, batch size one, minimum 20 / maximum 100 epochs, patience 10, significant AP improvement 0.001, and best validation AP checkpoint selection. Capped arms are not called converged. Thresholded metrics use the supplied validation-negative FPR target 0.001. AP is computed on 65,536 score bins. The reported standard deviations describe three training seeds, not confidence intervals over independent observing backgrounds.

Completed results are saved as `summary.csv`, `depth_comparison.csv`, `depth_comparison.png` and `learning_curves.png`. Each seed/arm folder contains verified metrics, training history and aggregate family metrics. Independent verification checks saved checkpoint epochs, stopping rules, confusion counts, quantized AP and maximal feasible FPR cutoff, followed by a final all-array checksum pass. Separate read-only rescoring jobs independently decode native arrays and reproduce both training and validation AP from all nine saved checkpoints to within 1e-10; complete validation score histograms must match exactly. Model checkpoints, full sample identities, per-background reports and qualitative telescope images remain private on HPC; small checkpoint/source backups are retained in private home storage. The executed review copy is `executed_notebooks/RFI_injection_model-depth_experiment_executed.ipynb`.
