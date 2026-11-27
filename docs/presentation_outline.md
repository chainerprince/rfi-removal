# Presentation outline and experiment queue

## Recap

1. **Synthetic detection:** frozen contextual CNN versus supplied SK and bandpass. Explain per-row/per-column global feature pooling and same-feed antenna-mean input. Show `results/publication_v1/synthetic_baselines.png`; report precision, recall and FPR together. Statistical masks have binary-score AP, unlike CNN ranking AP.
2. **Runtime:** show `results/publication_v1/gpu_runtime.png` for P100/V100/L40S/H200. Batch-one forward latency excludes preprocessing, antenna averaging and data transfer. Add the planned SK/bandpass timing measurements with their raw-moment and flagging stages identified. Keep [published ML runtime references](runtime_literature.md) in a separate qualitative comparison with original hardware and units; do not claim an external method was benchmarked on our task.
3. **Same-weights transfer:** show `results/publication_v1/sim2real.png`. Synthetic pooled pixel AP 0.7598 versus all-132 real AP 0.4028; show feeds separately. B is the training feed, A is transfer. Disclose coarse box labels and source-event overlap.

## Last week's results

4. **Weak-label learning with limited human data:** introduce the frozen 79/20/33 human split and budget-matched human-only continuation. The existing pipeline already used CNN/U-Net consensus. Show actual students and retained teachers separately. Stagnation from insufficient new information is a hypothesis, not an established cause.
5. **Capacity and context:** distinguish three studies: the original local-only depth sweep; corrected normalization/context diagnostics; and larger human-supervised/weak-learning architectures that already had context. Contextual 8-layer validation AP is 0.6291 versus local robust 0.0377. This does not yet establish a contextual depth trend. Larger-model weak-learning CNN gains are promising point estimates; all reported date-bootstrap intervals include zero.
6. **External/heuristic labeling (Prince):** reserve a slide for coworker-supplied results. Separate API-produced labels from the pixel-intensity heuristic, including cost, speed, human evaluation, dataset size and exclusions. The team's report that this works well is pending artifact verification here.

## This week's study

7. **Injection-trained transfer (Lei):** corrected contextual depth comparison is complete. Two layers win synthetic validation (0.6548), but reach only 0.7460 synthetic-test / 0.2336 real AP. The eight-layer reference reaches 0.7598 / 0.4028. Weights are frozen within each comparison; the model was selected without test scores. Never select the depth on human AP.
8. **Training on AI-labeled data (Prince/Selina):** pending dataset delivery. Compare a small predeclared architecture grid, including depth/capacity, with context and normalization fixed. Use source-isolated AI train/validation groups; reserve all 132 human images for external evaluation and report annotation provenance.
9. **Added model diversity:** lower-priority controlled continuation experiment. Compare the existing two-model consensus with a genuinely different teacher. Use the historical human training/validation/test protocol; its 33 test images, not all 132, are held out when human labels train the model. Compare intersection and union with ignored uncertain pixels and matched training budgets.

## Queue and release gates

| Priority | Work | State / gate |
|---|---|---|
| 1 | Controlled contextual depth 2/4/8 | Completed both new runs; frozen depth-8 identity, shared inputs and independent AP verified. |
| 1 | Validation-selected model transfer | Completed: selected depth 2 and eight-layer reference evaluated with the corrected real adapter; all native/raw hashes verified. |
| 2 | AI-label architecture grid | Design/validation scaffolding only until labels, masks, source identities and provenance arrive. |
| 3 | Heterogeneous weak teachers | Queued design; requires a pinned model/source/license/input/metric adapter before GPU launch. |

Each new run must pass dataset hashes, source-group isolation, normalization/antenna-axis checks, finite loss/gradients, model geometry and checkpoint provenance before full training. Keep test results out of stopping, calibration and hyperparameter decisions. Publish completed verified results separately from pending work.
