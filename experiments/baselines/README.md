# Statistical baselines

This folder contains copies of the implementation and supporting files. See the [copy and execution notes](../README.md#copies-and-execution) before running them.

Compare learned detectors with statistical RFI flaggers on matched inputs, truth and valid-pixel masks. Keep the original synthetic starter detectors separate from the native v2 deployed-detector workflow.

## Included files

| Component | Location |
| --- | --- |
| Original starter validation | [baselines.py](baselines.py) |
| Original flagger adapter | [flagging.py](flagging.py) |
| Pinned original detector source | [vendor/dsa110/](../../vendor/dsa110/README.md) |
| Frozen-model/statistical comparison | [statistical_comparison.py](statistical_comparison.py) |
| Native v2 mask preparation | [publication_baselines.py](scripts/publication_baselines.py) |
| Original comparison notebook | [baselines.ipynb](notebooks/baselines.ipynb) |
| Runtime implementation and launcher | [baseline_runtime.py](baseline_runtime.py), [benchmark_baselines.sh](slurm/benchmark_baselines.sh) |
| Runtime definitions | [runtime_protocol.md](docs/runtime_protocol.md) |

## Configuration and standing

SK, bandpass and combined flagging are available through the original adapter. The native v2 preparation script uses the separately installed v2 kit, reconstructs frozen injections, verifies their identity, then saves official SK/bandpass outputs. It is a preparation step rather than a model-training script. See its CLI and the controlled experiment protocol for required external inputs.

Binary flag-output AP and neural probability-score AP use different score representations; label them explicitly. Thresholded comparisons must state precision, recall and achieved FPR. Match geometry, device/batch settings and timing boundaries when comparing runtime.

Implementations are present. A strongest baseline or fastest method must be identified from the matching external evaluation/runtime bundle for the chosen dataset and operating point.
