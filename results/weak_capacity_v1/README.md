# Larger-model weak/pseudo-label comparison

Both three-round runs completed and passed verification: 28 trained stages, 56 checksum-verified checkpoint backups and five executed review-notebook code cells. Open the [executed notebook](../../executed_notebooks/weak_capacity_learning.ipynb), [round curves](round_comparison.png), [selected comparisons](selected_comparison.csv), or [all stage measurements](comparison.csv). The [protocol and implementation guide](../../notebooks/week_09/README.md) describes the fixed setup.

## Test pixel AP

| Teacher rule | Model | Pseudo-label pathway | Human-only control | Difference | Selected rounds, pseudo/control |
|---|---|---:|---:|---:|---|
| Best validation teacher | CNN | 0.448109 | 0.250473 | +0.197636 | 3 / 1 |
| Best validation teacher | U-Net | 0.409383 | 0.428495 | −0.019112 | 3 / 3 |
| Latest stage-best student | CNN | 0.392732 | 0.332477 | +0.060255 | 3 / 3 |
| Latest stage-best student | U-Net | 0.387242 | 0.395020 | −0.007778 | 3 / 3 |

The larger CNN is promising: pseudo learning improves its test point estimate under both rules. U-Net pseudo learning adds no benefit over its human-only control. All four paired date-bootstrap 95% intervals include zero, so this single-seed experiment does not establish a general improvement. AP is pooled over native valid pixels against filled human bounding boxes, a coarse proxy for actual RFI masks; ten test dates and four validation dates limit conclusions.

Selection follows each predeclared teacher rule, using validation only. The best-teacher CNN control is selected from round 1 because its validation AP exceeds round 3's. Comparing both round-3 checkpoints instead gives CNN AP 0.448109 versus 0.336338, still a positive point difference; this is a secondary, same-round comparison. Full intervals and selected rounds are retained in the CSV.

The CNN's early decline was temporary here. Its test AP moved from the common supervised baseline 0.360425 to 0.222834 after round 1, then 0.429587 / 0.448109 in rounds 2/3 under best-teacher continuation. Latest-student continuation also recovered, reaching 0.392732 in round 3. These retrospective test curves did not determine stopping or model selection. They do not prove that the previous smaller models would recover after additional rounds.

## Preserved setup and verification

Both models use width 16 and four convolutions per block: 242,053 CNN / 253,573 U-Net parameters. Encoder row/column global averages, axial logit mixing, 96-antenna power context, separate B/A output masks and the U-Net skip pattern are preserved. Both policies reuse the exact frozen 79/20/33 human train/validation/test inputs, normalization and pseudo candidates. Positive and negative consensus, ignored disagreements, calibration, loss, optimizer, data order, budgets and stopping rules are unchanged.

Independent checks cover all 749 cached files, frozen annotation hashes, mask populations, sklearn AP, calibration, checkpoint parents, actual pseudo teachers, optimizer budgets and both baseline/round stopping rules. Cross-policy baseline and first-round student/control model and optimizer tensors are identical, and all first-round pseudo masks match exactly. See [comparison verification](comparison_verification.json) and the per-policy reports in `../weak_capacity_best_v1` and `../weak_capacity_latest_v1`.

A metadata-only completion-marker error was corrected after scientific training and measurement finished. The exact original controller, pinned corrected controller and AST equivalence proof are preserved; training, inference, metrics, selection and checkpoint identities were unchanged. Reporting was resumed without retraining. Per-run `reporting_patch.json` records this correction. Full weights and private data remain on HPC, with durable checkpoint and source/results backups in private home storage.

The earlier smaller-model protocol stopped after two rounds; these runs reached three under the same stopping rule. Use [capacity_comparison.csv](capacity_comparison.csv) for matched-stage comparisons rather than attributing every final-score difference solely to capacity. More seeds and additional held-out human labels are the next checks before a broader claim.
