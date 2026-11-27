# Heterogeneous teachers: queued follow-up

**Priority:** after the corrected injection comparison and the AI-label grid. This is a proposed experiment, not a completed result. No new training has been launched.

## What has already been tested

The previous weak learner already used **two teachers, CNN and U-Net**. Both had row/column global context, all-96-antenna mean input, separate feed outputs and a shared frozen human-data protocol. It was not a single-model experiment. See [week 5](../notebooks/week_05/weak_pseudo_learning.ipynb) and [week 9](../notebooks/week_09/weak_capacity_learning.ipynb).

The original smaller-model protocol did not improve validation-selected performance over matched human-only continuation. Larger teachers produced positive CNN test point differences under both continuation rules, but not for U-Net; all four paired date-bootstrap intervals included zero. See [selected results](../results/weak_capacity_v1/selected_comparison.csv). Lack of new information, correlated errors, pseudo-label quality, optimization and limited validation dates are competing explanations; stagnation alone does not establish its cause.

Existing implementation:

- `weak_learning.calibration`: positive precision gates calibrated on validation labels (90%, with the predeclared 80% fallback); conservative low-score negative gates.
- `weak_learning.consensus`: intersection accepts pixels high in both teachers; negatives require both low. Disagreements and intermediate scores are **ignored**, not labeled clean. `union` already supports either teacher high, while retaining both-low negatives.
- `capacity_pseudo`: `best_teacher` retains a teacher unless validation AP improves; `latest_student` advances to each round's validation-best student, including after a decline. These are distinct from the actual student trajectories.

## Small controlled experiment

1. Freeze the final validated input/normalization recipe from the higher-priority work. Record local-feed versus antenna-mean channels, all-96 mean construction, per-image/feed normalization, native time/frequency orientation and separate B/A targets. A change from historical normalization creates a new experiment version; do not overwrite old runs.
2. Reuse the historical **79/20/33 human train/validation/test split**, grouped by date, for this human-supervised continuation study. Fit only on 79; use 20 for selection and gates; evaluate 33 after choices are frozen. Exclude all held-out dates/events and all reserved annotation pairs from pseudo candidates. The full 132 cannot be an independent test set for models trained on part of it. The separate injection/AI-label transfer study keeps all 132 external to training.
3. Reuse a validated CNN/U-Net pair as the reference. Add **one** independently trained, architecturally different teacher only after demonstrating complementary errors on validation data. A pretrained detector is optional, not assumed superior: its box outputs require an explicit conversion to aligned per-feed pixel masks and compatible confidence gates. Natural-image pretraining is a hypothesis to test.
4. Pilot the two-model reference against a heterogeneous pair using the **same frozen 100 pseudo candidates**, human-only controls, optimizer updates, pseudo weight and human data order. Use `latest_student` so each round can change its parent. Keep stage-best validation selection and a fixed maximum of three rounds; record every student, teacher parent and checkpoint hash. Do not switch teacher rules mid-run.
5. Start with intersection. Add union only as a predeclared validation comparison if intersection loses substantial recall or produces too few positives. Prefer a pairwise study to three-teacher policy expansion. Never combine probabilities from differently calibrated teachers with an arbitrary shared threshold.
6. Advance to 200 and 300 cumulative candidates only after the pilot passes integrity gates. Select the protocol using validation only; freeze choices before test inference. Do not tune to retrospective test curves. Repeat the promising protocol with another seed before claiming reliable benefit.

## Gates and reporting

Before a GPU run: verify source/date isolation and snapshot hashes; decode real arrays independently; check mean and normalization axes; align box/pixel coordinates and feed identity; confirm ignored pixels have zero loss gradient; compare model forward/gradient behavior; run a native-resolution forward/backward and short overfit check. Benchmark memory/time on the allocated GPU and cap the job accordingly.

Before pseudo training: reconstruct masks from frozen teacher checkpoints; independently count positive/negative/ignored pixels per feed; measure validation precision, recall and teacher error overlap. Disable a pseudo round if its confidence/support gates fail. Union and intersection must have explicit, tested uncertainty handling.

Report native valid-pixel AP against filled human boxes as a **coarse-label proxy**. Plot actual student, retained teacher and human-only control AP by round; show matched training/validation BCE, positive coverage and representative FP/FN changes. Human-only controls separate extra optimization from pseudo-data benefit. Bootstrap by held-out observing date and disclose the small number of dates and training seeds.

## Launch blockers

- The corrected architecture/normalization recipe and higher-priority model selection must be finalized first.
- No heterogeneous third-teacher checkpoint or validated output adapter has been supplied or validated.
- A pretrained box detector needs a verified dense-mask/confidence adapter before it can reuse the pixel consensus pipeline; the existing trainer is not a plug-in detector trainer.
- HPC access, free quota, GPU availability and the native-resolution preflight must pass at launch time.

The current code already implements two-model intersection/union and both continuation rules. No replacement consensus utility is needed until a third-model experiment is justified.
