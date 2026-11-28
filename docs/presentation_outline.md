# Presentation structure

Figures and reported measurements are maintained in the team's presentation outline, outside Git. This file records only the experiment sequence.

## Original synthetic recap

- Compare Global CNN with SK and bandpass on the original v1 dataset. Keep train, validation and test separate; distinguish probability-score AP from flag-output AP.
- Compare runtime across GPU types and matched batch sizes. State input geometry, timing boundaries and actual memory failures.
- Evaluate the same frozen original-synthetic checkpoint on real frames. Preserve weights and feature meanings; disclose coarse human-box truth and antenna-context differences.

## Injection and real-data studies

- Introduce limited human annotations, CNN/U-Net consensus and matched human-only continuation. Show actual students separately from retained teachers.
- Distinguish local-only depth, controlled context diagnostics and larger weak-learning models.
- Keep external model labels separate from intensity-rule labels and document their provenance.
- Select injection models on validation data, then freeze same-weights transfer to real data.
- Reserve external human evaluation before choosing architecture settings for externally labelled data.
- Treat heterogeneous teachers as a controlled follow-up with held-out human dates, explicit uncertainty handling and matched training budgets.

Use concise context, setup and result figures for each experiment in the external outline. Keep test data out of training, calibration, stopping and hyperparameter selection. Training AP helps assess fitting but does not alone establish convergence.
