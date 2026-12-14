# AI-label direction

This folder contains copies of the implementation and supporting files. See the [copy and execution notes](../README.md#copies-and-execution) before running them.

Train models on automatically generated boxes and evaluate the validation-selected winner on an external human-labelled cohort. The folder retains the team's AI-label name. The current supplied labels come from deterministic vertical/horizontal box detection on rendered RGB images; the documented source is not an LLM prediction pipeline.

## Included files

| Component | Location |
| --- | --- |
| Label provenance/rendering audit | [ai_label_audit.py](ai_label_audit.py) |
| Native inputs and label masks | [ai_label_data.py](ai_label_data.py) |
| Isolation checks and frozen preparation | [ai_label_prepare.py](ai_label_prepare.py) |
| Training, selection and final evaluation | [ai_label_training.py](ai_label_training.py) |
| Architecture configuration | [ai_label_grid.json](configs/ai_label_grid.json) |
| Job controller and Slurm launcher | [ai_label_grid.py](scripts/ai_label_grid.py), [ai_label_grid.sh](slurm/ai_label_grid.sh) |
| Plotting and plan checks | [plot_ai_label_grid.py](scripts/plot_ai_label_grid.py), [validate_ai_label_plan.py](scripts/validate_ai_label_plan.py) |
| Full protocol and execution commands | [next_experiments.md](docs/next_experiments.md) |

## Configuration and standing

The corrected v3 cohort has 200 labelled frames: 160 training and 40 validation, grouped by observing date. Its frames, source blocks and source events are isolated from the 132 human evaluation frames. Pixels outside automatic boxes are weak negatives rather than confirmed clean pixels.

The eight candidates vary skips off/on, width 8/16 and convolutions per block 2/4. All retain axial feature pooling, axial logit mixing and all-96-antenna mean context. Inputs are `[local B, local A, mean B, mean A]`; outputs are separate local-feed masks. Unannotated feeds contribute no loss or metrics.

Screen all eight for ten epochs, continue the top two under the frozen budget, then freeze the validation-selected winner before human evaluation. Follow the full protocol for audit, preparation, GPU pilot and resumable job orchestration.

The validation-selected CNN 16/4 and its verified weights are included in `models/`. See the [final-model tutorial](../../tutorials/README.md), [human labels](../../data/human_labels/README.md), and the retraining section of the main README. Raw data and generated caches remain external to Git.
