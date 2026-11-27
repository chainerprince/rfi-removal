# Real-data weak-label and pseudo-label experiment

The run completed, and independent verification passed. **This protocol did not improve validation-selected performance over matched human-only continuation.** Both SSL pathways retained their original supervised baselines. Two nonimproving rounds triggered the predeclared stop; no third round ran.

Open [the review notebook](../../notebooks/week_05/weak_pseudo_learning.ipynb), [the summary figure](summary.png), or [all frozen test measurements](test_comparison.csv).

| Architecture | Selected SSL pathway test AP | Selected human-only test AP | Difference, paired date-bootstrap 95% interval |
| --- | ---: | ---: | --- |
| CNN | 0.186303 (baseline retained) | 0.398129 (round 2) | −0.211826 [−0.292595, −0.044250] |
| U-Net | 0.235526 (baseline retained) | 0.388258 (round 2) | −0.152732 [−0.204622, −0.033664] |

These are pooled native-pixel AP values against **filled human bounding boxes**, a coarse proxy for true RFI pixel masks. AP uses the project's 65,536 probability bins. The intervals resample the ten held-out observing dates, with 500 paired resamples; they do not measure variation across training seeds.

The U-Net's first pseudo-label round scored 0.342700 on test, above its baseline, but its lower validation AP meant it was not selected. That retrospective observation is included in the trajectory; it was not used to revise selection or stopping. The small validation set and coarse labels limit broader conclusions about self-training.

## Frozen protocol

- Human annotations: 134 completed; 51 RFI, 81 clean, 2 uncertain. Exclude uncertain frames, leaving 132 paired inputs. One feed is human-labelled per input; the other feed is ignored by supervised loss.
- Split: 79/20/33 train/validation/test inputs on 17/4/10 disjoint UTC dates. Seed 163; date-group stratification. All 200 originally selected annotation pairs and every held-out date are excluded from pseudo sampling.
- Input: local B/A power plus B/A mean power over all 96 aligned antennas, shape `4 × 4096 × 384`. Two local-feed output masks; no target averaging. Four normalization scales fit only on human training background pixels.
- Models: reference axial-context CNN and matching U-Net with skip connections, base 8, 30,757/33,637 parameters. Adam 0.0003, masked BCE, from scratch. Both supervised baselines selected epoch 13 and stopped after epoch 23 under the plateau rule.
- Pseudo data: frozen random pool; 100 inputs in round 1, 200 cumulatively in round 2. Both high → positive; both low → negative; disagreements/uncertainty ignored. Validation precision target 90%, predeclared 80% fallback. The actual baseline teachers met 90%. At least 128 consensus-positive pixels are required.
- Training: retain every human training input; human loss + 0.25 × class-balanced pseudo loss. Ten epochs per round. Human-only controls match available update budgets and human sample order. Teachers and controls retain their best validation checkpoints.
- Selection: validation only; test evaluation begins after `selection_frozen.json` fixes all choices. Stop after two rounds without a 0.001 increase in mean best-teacher validation AP, or at the maximum of three rounds.

## Verification and artifacts

[verification.json](verification.json) records the independent final audit. It checked ten stages, 749 cached-file hashes, frozen human snapshots, held-out isolation, checkpoint histories and parents, matched update budgets, mask counts and actual pseudo-mask reconstruction from frozen teachers. Pooled and per-feed AP were independently recomputed with sklearn's weighted `average_precision_score` from score-bin counts.

[preflight.json](preflight.json) records all 13 scientific checks, reference forward/gradient parity, independent real-byte decoding and 96-antenna means, full-resolution GPU gradients, learning checks and checkpoint integration checks. [runtime.json](runtime.json) records the H200/PyTorch 2.6.0+cu126/CUDA 12.6/cuDNN 90501 environment. [recipe.json](recipe.json) freezes implementation, reference and private protocol hashes. The chained training/evaluation/verification job was 7882951, completed with exit code 0 in 9 minutes 37 seconds.

The [clean notebook](../../notebooks/week_05/weak_pseudo_learning.ipynb) is executed separately without retraining; see [notebook_execution.json](notebook_execution.json). Raw observations, annotation geometry, pseudo masks, histogram arrays and weights remain on HPC. All 20 checkpoint files and the frozen human snapshot have hash-verified private home backups; see [checkpoint_backup.json](checkpoint_backup.json). Live annotation files were never modified.

## Learning curves

[Round-by-round validation/test AP](round_learning_curves.png), [CNN epoch curves](cnn_training_curves.png), and [U-Net epoch curves](unet_training_curves.png) show the unsmoothed recorded histories. [learning_history.csv](learning_history.csv) combines all ten stages with their parent checkpoint labels. Regenerate figures with `python scripts/weak_learning/plot_learning_curves.py`; this does not train or revise selection.

Both baselines reach their highest validation AP at epoch 13, then decline while training BCE continues falling. Pseudo BCE decreases sharply but does not recover baseline validation AP. These patterns suggest overfitting, optimization instability and/or a pseudo-target/generalization mismatch; they do not isolate the cause. Only four validation dates were available. All recorded values are finite.

Each stage reloads its validation-selected parent. Both SSL rounds therefore start from baseline epoch 13, whereas human-only round 2 starts from the best human-only round-1 checkpoint. Read the stage-local epoch axes accordingly. Validation BCE and training AP were not logged; no missing per-epoch curves have been inferred or fabricated.

## Trained-student degradation and qualitative errors

[Student AP bars](student_degradation_bars.png) compare actual trained students with their original parent and show both the best and last student checkpoints. [Exact AP changes](student_degradation.csv) are metric-specific: best validation AP falls by 0.0370/0.0045 for CNN rounds 1/2 and by 0.0665/0.0588 for U-Net rounds 1/2. These are not measurements of an unchanged retained teacher.

[FP/FN bars](student_fp_fn_bars.png) and [counts](student_fp_fn_counts.csv) use each architecture's frozen baseline F1 cutoff for both models. All four students produce more FP pixels but fewer FN pixels overall. CNN round 1 improves F1 slightly despite lower AP, so the result is not uniform degradation in every metric. Calibration changes can affect these thresholded counts. The validation AP comparison is threshold-free at the project's score-bin resolution.

Six private worst-case examples are available in `executed_notebooks/weak_pseudo_error_examples/index.html` locally or `RFI_WEAK_DATA_DIR/error_visualizations/index.html` on HPC. They are deliberately excluded from committed results because they contain observations and human labels. The clearest FP case shows a broad channel-edge detection on a frame marked clean. The CNN round-1 FN case shows mainly a missed box-boundary strip; it is not independent evidence of missing the bright RFI core. No newly introduced FN examples exist at this cutoff for the other three students.

The read-only diagnostic job 7940952 reproduced all saved baseline/student validation AP values within 1e-10 and examined all 20 validation inputs. The six figures select maximum newly introduced FP/FN counts and highest-density crops, not representative random samples. See [diagnostic verification](student_diagnostic_verification.json). These analyses do not replace the still-needed sequential latest-student continuation experiment requested by the user.
