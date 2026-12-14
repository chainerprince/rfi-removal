# Final-model tutorial

Run the validation-selected real-data **Global CNN 16/4**: width 16, four
convolutions per block, no encoder–decoder skips, row/column global pooling and
96-antenna mean context. It has 242,053 parameters. This is the model trained on
automated boxes, not the earlier synthetic-trained Global CNN.

## 1. Install

From the repository root, with Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python tutorials/final_model.py --help
```

The tutorial takes explicit paths and does not require `.env`, Slurm or notebook
state. CPU inference works; CUDA is substantially faster at native resolution.
Use a fresh output directory for each command.

## 2. Run one measured block and display predictions

Use an original unlabelled DSA-110 packed-voltage `.npy` block and a physical
antenna index from 0 to 95:

```bash
python tutorials/final_model.py --device cpu --output results/tutorial_frame \
  predict --raw /path/to/block.npy --antenna 20
```

Open `results/tutorial_frame/prediction.png`. Rows are polarizations **B, A**;
columns show measured power, RFI probability and the frozen binary mask.
`prediction.npz` contains native `[2,4096,384]` logits, probabilities and masks;
`prediction.json` records normalization and channel order. Time is the first
array dimension; the plot transposes it to the horizontal axis.

The loader decodes power from the supplied packed 4-bit complex voltages and
averages all 96 aligned antennas independently for each feed. It normalizes
`[local B, local A, mean B, mean A]` separately using the image median and IQR.
The model predicts two independent local masks. It does not average labels,
combine polarizations, crop, resize, tile or refit its decision threshold.

For already decoded data, create a `.npz` file containing `local_power` and
`antenna_mean`, each `[2,time,frequency]` in B/A order, and
`context_antennas=np.arange(96)`. Supply **unnormalized power**, not a PNG or RGB
image. Optional Boolean `truth` and `valid` arrays of the same shape add an error
visualization. Then run:

```bash
python tutorials/final_model.py --output results/tutorial_power \
  predict --power /path/to/power_pair.npz
```

## 3. Reproduce the frozen 132-frame human benchmark

The private data stay on HPC. The original evaluation protocol is:

```text
/resnick/scratch/xxie3/rfi-ai-grid-v3-20261128/data/protocol.json
```

Use a compute allocation with access to that cache, install this checkout, and run:

```bash
python tutorials/final_model.py --device cuda --output results/tutorial_human \
  evaluate \
  --protocol /resnick/scratch/xxie3/rfi-ai-grid-v3-20261128/data/protocol.json \
  --split human_test --verify-reference
```

This checks every input/mask checksum, the frozen cohort identity and the
reported metrics. It evaluates **132 frames, 207,618,048 pixels and 3,713,447
positive pixels**, using the original pixel-centre, upper-bound-exclusive human
box masks. Neither test labels nor scores alter weights or thresholds.

| Measurement | Expected result |
|---|---:|
| Pixel AP, 65,536 probability bins | approximately 0.504585 |
| Precision at the frozen cutoff | 0.472705 |
| Recall at the frozen cutoff | 0.609788 |
| F1 at the frozen cutoff | 0.532566 |
| Pixel AP from the binary mask | 0.295229 |

The deployment rule is `floor(probability * 65535) >= 2654`, preserving the
original validation calibration. Probability-score AP and binary-mask AP are
different evaluations of the same checkpoint, not different models.

For the unrounded-logit AP used in the full-score benchmark (approximately
0.507658), add `--exact-ap`. The full-cohort CPU sort can require more than
8 GiB of RAM and about 1 GiB of temporary disk; use an appropriately sized HPC
allocation. Temporary score files are removed on completion.

Outputs include:

- `metrics.json`: freshly computed pooled metrics and reference-check status.
- `precision_recall.png` and `.npz`: pooled precision–recall curve and counts.
- `human_benchmark.png` and `.json`: the reproduced CNN compared with the four
  frozen statistical-baseline measurements from the final benchmark. The
  baseline detectors are **not rerun** by this command.
- `example_probabilities.png`: both output feeds for the first cached pair;
  the validity mask determines which feed enters the evaluation.

The report's separate failure-analysis AP of approximately 0.515 used inclusive
box edges and 4,096 bins. It is not the target of this original-mask reproduction.

## Scope

These commands reproduce the selected model's inference, human evaluation and
comparison plots without training. The weekly notebooks retain the training,
synthetic-context ablation, runtime and pseudo-label experiment implementations;
those use separate checkpoints and result bundles. This tutorial does not
substitute this real-data model for the synthetic runtime model or recreate
unrelated experiments from recorded numbers.
