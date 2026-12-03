# Original synthetic Global CNN

This folder contains copies of the implementation and supporting files. See the [copy and execution notes](../README.md#copies-and-execution) before running them.

Detect RFI in the original v1 synthetic dataset using local single-feed power and the aligned mean over ten antennas. The width-8 encoder/decoder has no skips; row/column feature averages and axial logit mixing supply global context while preserving pixelwise outputs. The two inputs are features of one feed, not two polarizations.

## Included files

| Component | Location |
| --- | --- |
| Original model and input features | [global_cnn.py](global_cnn.py) |
| Shared architecture and context modules | [context_models.py](context_models.py) |
| Frozen synthetic-to-real/injection evaluation | [synthetic_transfer.py](synthetic_transfer.py) |
| Transfer notebook | [synthetic_to_real.ipynb](notebooks/synthetic_to_real.ipynb) |
| Historical model/loss grid | [experiment.py](../../src/cs163_rfi/experiment.py), [grid_search.ipynb](../../notebooks/week_02/grid_search.ipynb) |
| Architecture/input checks | [test_global_cnn.py](../../tests/test_global_cnn.py) |

## Configuration and standing

The original model architecture and frozen-transfer evaluator are available. Its checkpoint and matching provenance/normalization metadata must be restored from external storage. The historical grid is a separate experiment; it is not a dedicated reproduction recipe for the selected contextual Global CNN.

The saved-artifact audit reviewed on 2026-12-03 identifies the combined axial-context plus antenna-mean run as the strongest located synthetic bundle: validation AP 0.813675, reported test AP 0.900367, selected epoch 36, 30,604 parameters. The checkpoint SHA-256 is `cf2168d69d151845f0339c25498090e4b781a1f6464d2c9bea05a72f994523eb`. That audit checked checkpoint/summary consistency; it did not independently reproduce test AP. The audit and result bundle are external and are not supplied by this repository.

Use the [root README transfer procedure](../../README.md#datasets-and-models) with the original checkpoint and metadata. Preserve its fixed training normalization and feature meanings across domains. Report human-box evaluation separately from synthetic pixel-mask evaluation.
