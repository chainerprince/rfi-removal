# Larger models for consensus pseudo-label learning

Open `weak_capacity_learning.ipynb` to review saved results. Reusable model and training code lives in `src/cs163_rfi/capacity_models.py`, `capacity_training.py` and `capacity_pseudo.py`. The previous experiment modules and outputs are preserved.

Both CNN and U-Net increase base width from 8 to 16 and convolutions per block from two to four. Encoder row/column global averaging, convex axial logit mixing, pooling and the U-Net skip structure remain unchanged. Inputs are local B/A plus all-96-antenna mean B/A; outputs are separate local-feed masks.

The original frozen human snapshot, 79/20/33 date-disjoint split, normalization and 300-candidate pool are reused. Do not regenerate data from live annotations. Cache and snapshot hashes must match the previous experiment. Each policy has separate pseudo masks, checkpoints and results; raw observations are shared read-only.

Two explicit teacher policies are compared with the same larger models and training setup:

- `best_teacher`: advance only when current stage-best validation AP exceeds the retained teacher's AP, matching the earlier protocol.
- `latest_student`: always advance to the current round's validation-best student, even after a worse round. The human-only control also advances to its current stage-best checkpoint.

The loss, Adam learning rate, confidence calibration, intersection consensus, pseudo weight, data order and budgets remain unchanged: supervised baseline maximum 100 epochs with the original plateau rule; ten epochs per continuation round; 100 additional candidate inputs each round; maximum three rounds; stop after two rounds without a 0.001 improvement over the historical best teacher-pair validation AP. This stopping rule still limits recovery from temporary declines. Test data are evaluated only after each run's entire selection is frozen. Report actual student curves alongside retained-teacher scores.

`slurm/run_capacity_learning.sh` supports `prepare`, `preflight`, `run`, and `finalize` through `RFI_CAPACITY_MODE`. Set paths using the existing environment settings plus `RFI_WORK_ROOT`, `RFI_WEAK_SOURCE_DIR`, `RFI_MODEL_REFERENCE`, `RFI_CAPACITY_RUN_NAME` and `RFI_TEACHER_POLICY`. The launch record under `results/weak_capacity_v1` records actual jobs and dependencies. GPU training requires the native-resolution preflight gate.

Scientific checks cover the original reference parity, exact original-model special case, unchanged stage-algorithm AST, separate-feed gradients, context modules, native voltage decoding, all-96-antenna means, ignored pixels, calibration and consensus, fixed data isolation, and both teacher-parent rules. Final verification checks every stage's histories, parent hashes, selected checkpoints, pseudo teachers, mask counts, calibration and independent AP. Cross-policy baselines must have identical model and optimizer tensors. One seed and coarse human bounding-box masks limit conclusions.

A reporting-only correction is registered in each run's `reporting_patch.json`: the completion-marker code referenced an undefined variable after all measurements had been saved. The corrected controller is applied after both scientific runs finish. AST comparison proves that training, inference, metrics and selection are unchanged; original source, fingerprints, selections and checkpoint hashes are preserved. Both controller versions are archived. The `finish` mode resumes reporting and independent verification without training.
