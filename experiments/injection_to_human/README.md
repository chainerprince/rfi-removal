# Injection training to human evaluation

This folder contains copies of the implementation and supporting files. See the [copy and execution notes](../README.md#copies-and-execution) before running them.

Train and select models using RFI injected into measured backgrounds, then evaluate frozen checkpoints on human-box-labelled real observations. Keep injection test results and human-box results separate.

## Included files

| Experiment/component | Implementation | Entry point or protocol |
| --- | --- | --- |
| Controlled full-array inputs | [controlled_injection_data.py](controlled_injection_data.py) | [Full-array correction](docs/context_depth_followup.md#controlled-full-array-correction) |
| Controlled levels/flat-CNN reruns | [controlled_injection.py](controlled_injection.py) | [run_controlled_injection.sh](slurm/run_controlled_injection.sh) |
| Eight-arm encoder–decoder levels grid | [run_rfi_levels_experiment.py](run_rfi_levels_experiment.py) | Module CLI: `train`, `run`, `test`, `describe`, `self-test` |
| Frozen human evaluation | [transfer_evaluation.py](transfer_evaluation.py) | [evaluate_controlled_injection.py](scripts/evaluate_controlled_injection.py) |
| Context/depth follow-up | [context_depth.py](context_depth.py) | [context_depth_transfer.ipynb](notebooks/context_depth_transfer.ipynb) |
| Historical local-only depth sweep | [injection_depth.py](injection_depth.py) | [Week 8 protocol](../../notebooks/week_08/README.md) |
| Historical paired-feed scaling | [real_scaling.py](real_scaling.py) | [two_polarisation_scaling.ipynb](notebooks/two_polarisation_scaling.ipynb) |
| Global CNN failure analysis (injected test split and human frames) | [failure_common.py](failure_common.py), [failure_train.py](failure_train.py), [failure_event_recall.py](failure_event_recall.py), [failure_injected_inr.py](failure_injected_inr.py), [failure_gallery.py](failure_gallery.py), [failure_human.py](failure_human.py) | [combined_failure_analysis.ipynb](notebooks/combined_failure_analysis.ipynb), [train_gcnn_inj96.sh](slurm/train_gcnn_inj96.sh), [run_failure_analysis.sh](slurm/run_failure_analysis.sh) |

## Configuration and standing

Follow the controlled full-array procedure for corrected context experiments. It retains the original physical target images while averaging context over usable antennas in the 96-axis export. Historical local-only, paired-feed and contextual experiments have different inputs and should retain separate run identities.

The levels runner defaults to width 8, levels 2/3/4/5, skips off/on, axial context enabled and **antenna averaging disabled**. Including the antenna mean requires `--antenna-mean`; normalization and target-antenna selection also need to be recorded. Its `run` command trains all eight models and evaluates their frozen checkpoints on human labels. Use injection validation to select architecture; human test scores must not select the winner.

The repository runner is an adapted version of the sibling local `Week9/run_rfi_levels_experiment.py`, not a byte-identical copy. Use the maintained package implementation rather than replacing it with the local copy. Inspect its options from the repository root:

```sh
python -m cs163_rfi.run_rfi_levels_experiment train --help
```

Code and launchers are available. Corrected result bundles and selected checkpoints were unavailable in the local review on 2026-12-03, so this index does not name a verified winner. Restore matching external protocols/results before making a performance comparison.
