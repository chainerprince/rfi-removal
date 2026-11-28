# Presentation outline

## Recap: original synthetic dataset

1. **Detection performance:** reuse the earlier original-v1 Global CNN study (ten antennas, one X feed, 4096×128). Train/validation/test Pixel AP: Global CNN 0.8912/0.8137/0.9004, SK 0.03258/0.01849/0.04250, bandpass 0.25229/0.24410/0.51333. Model validation/test scores are historical; training AP and missing statistical counts were evaluated without retraining. CNN AP uses probability scores; baselines use flag outputs. The fixed split has 100/60/40 recordings.
2. **Inference runtime:** use the same historical Global CNN checkpoint, original-v1 native inputs and statistical methods. Show simple figures for batch-one latency and batches 1/20/50/100/200/500. Native statistical blocks contain ten images, not 192. GPU statistical adapters must match supplied CPU masks exactly. Report timing boundaries and memory failures outside the figure. No extra notebook.

3. **Original synthetic-to-real transfer:** the original Global CNN weights give validation/test Pixel AP 0.8137/0.9004 and all-132 real Pixel AP 0.3099 (all96), or 0.2907 with matched10 context. Same checkpoint and fixed normalization, no resizing; coarse box labels differ from synthetic truth. Separate injection-trained depth results remain later studies.

## Later experiments: injection and unlabelled datasets

## Last week's results

4. **Weak-label learning with limited human data:** introduce the frozen 79/20/33 human split and budget-matched human-only continuation. The existing pipeline already used CNN/U-Net consensus. Show actual students and retained teachers separately. Add the freshly measured stage-best checkpoint AP on the same 79 human-training inputs beside the archived validation/test curves. These measurements do not independently rule out undertraining. Stagnation from insufficient new information is a hypothesis, not an established cause.
5. **Capacity and context:** distinguish three studies: the original local-only depth sweep; corrected normalization/context diagnostics; and larger human-supervised/weak-learning architectures that already had context. Contextual 8-layer validation AP is 0.6291 versus local robust 0.0377. This context comparison does not isolate depth. Larger-model weak-learning CNN gains are promising point estimates; all reported date-bootstrap intervals include zero.
6. **External/heuristic labeling (Prince):** reserve a slide for coworker-supplied results. Separate API-produced labels from the pixel-intensity heuristic, including cost, speed, human evaluation, dataset size and exclusions. The team's report that this works well is pending artifact verification here.

## This week's study

7. **Injection-trained transfer (Lei):** corrected contextual depth comparison is complete. Two layers win injection validation (0.6548), but reach only 0.7460 injection-test / 0.2336 real AP. The eight-layer reference reaches 0.7598 / 0.4028. Weights are frozen within each comparison; the model was selected without test scores. Never select the depth on human AP.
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
