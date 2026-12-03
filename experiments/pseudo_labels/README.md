# Human supervision and pseudo-label learning

This folder contains copies of the implementation and supporting files. See the [copy and execution notes](../README.md#copies-and-execution) before running them.

Test whether CNN/U-Net teacher consensus on additional unlabelled observations improves performance beyond training on human boxes alone. Human-only baselines and continuation controls belong to this same experiment.

## Included files

| Component | Location |
| --- | --- |
| Human data and frozen splits | [weak_data.py](weak_data.py) |
| Shared training, calibration and pseudo-mask handling | [weak_learning.py](weak_learning.py) |
| Original experiment controller | [pseudo_learning.py](pseudo_learning.py) |
| Larger models and training | [capacity_models.py](capacity_models.py), [capacity_training.py](capacity_training.py) |
| Larger-model teacher policies | [capacity_pseudo.py](capacity_pseudo.py) |
| Original notebook and GPU launcher | [weak_pseudo_learning.ipynb](notebooks/weak_pseudo_learning.ipynb), [run_weak_gpu.sh](slurm/run_weak_gpu.sh) |
| Larger-model protocol and launcher | [Week 9 README](../../notebooks/week_09/README.md), [run_capacity_learning.sh](slurm/run_capacity_learning.sh) |
| Preparation/verification helpers | [weak_learning/](../../scripts/weak_learning/), [capacity_learning/](../../scripts/capacity_learning/) |

## Branches within a run

- `baseline`: train CNN and U-Net on human labels to initialize the teachers and controls.
- `control`: continue training on human labels only, matching the continuation budget.
- `ssl`: continue with human labels plus accepted teacher-consensus pseudo labels.

The current controllers orchestrate the combined comparison; they do not expose a dedicated human-only CLI. The original experiment retains validation-improving teachers. Larger-model experiments compare `best_teacher` with `latest_student`; see the Week 9 protocol for their precise parent-selection rules.

## Configuration and standing

Use frozen observing-date splits and separate feed labels. Record actual student scores separately from retained-teacher scores. Selection and stopping use validation; human test dates are evaluated after selection freezes.

The original notebook reports that two pseudo-label rounds did not improve validation AP, so the selected SSL pathway retained its human-supervised baselines. Reported test AP was 0.1863/0.2355 for CNN/U-Net, compared with 0.3981/0.3883 for validation-selected human-only continuation. These are existing notebook claims, not a new inference reproduction.

The larger-model result bundles were unavailable in the local review on 2026-12-03. Restore matching checkpoints, histories and protocols before identifying the strongest configuration across these experiments.
