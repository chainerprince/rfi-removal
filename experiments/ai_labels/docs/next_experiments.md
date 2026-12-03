# Automated-label architecture grid

Compare depth, width and skip connections while keeping the data, optimization and global context fixed. Configuration is in [ai_label_grid.json](../configs/ai_label_grid.json); [ai_label_grid.py](../scripts/ai_label_grid.py) chains the Slurm jobs.

## Data and labels

The supplied labels are under `/resnick/groups/mlprojects/rfi-removal-project/cs163-rfi-dsa110-v2.0/data/unlabelled-200-v3/python-annotated`. They are deterministic vertical/horizontal box detections on rendered RGB images, not LLM predictions. Their integer box endpoints are inclusive; human boxes retain their separate exclusive-upper-bound convention.

The corrected v3 cohort contains 200 labelled frames with no exact-frame, source-block or source-event overlap with the 132 human evaluation frames. Use the frozen seeded observing-date split: 160 training and 40 validation frames. Two pairs have both feeds annotated, giving 198 distinct block/antenna inputs; their separate feed labels remain in the same split. Pixels outside automated boxes are weak negatives, not confirmed clean pixels.

## Fixed method

| Factor | Values |
|---|---|
| Skip connections | Off / on |
| Base channels | 8 / 16 |
| Convolutions per encoder/decoder block | 2 / 4 |

All eight candidates retain row/column feature pooling, axial logit mixing and the aligned mean over all 96 antennas. Input order is `[local B, local A, mean B, mean A]` at native `4096×384` resolution; outputs are two local-feed masks. Labels are never averaged. Unannotated feeds contribute neither loss nor metrics.

Normalize each feature independently using `(x − median) / max(IQR / 1.3489795003921634, 1)`. Use exact float percentiles for antenna means. Train from seeded random weights with masked unweighted BCE, Adam at 0.0003 and batch size one. All candidates receive the same training order and screening budget.

Screen all eight for ten epochs. Continue the two highest-validation-AP candidates from their last optimizer/RNG checkpoint, up to 60 total epochs: minimum 20, patience ten, AP improvement threshold 0.001. Save the highest actual validation AP checkpoint. For a final AP tie within 0.001, prefer lower latency from the common GPU pilot. This is a short-budget screen, not proof that discarded models converged.

Use pooled native Pixel AP with 65,536 score bins. Calibrate the frozen cutoff only on AI validation negatives, at FPR ≤0.001. Freeze the winner before opening human test scores; evaluate that winner on all 132 frames with separate B/A and pooled metrics. Human boxes and automated boxes are different label sources.

## Run on HPC

Configure the repository environment and its three required `RFI_*` path settings. Keep all caches, reports and weights on private scratch storage. Using the project's Python executable, run the data steps in a CPU allocation:

```bash
python -m cs163_rfi.ai_label_audit \
  --kit-root "$RFI_AI_KIT" --human-data "$RFI_AI_HUMAN" --output "$RFI_AI_ROOT/audit" \
  --frames-root "$RFI_AI_KIT/data/unlabelled-200-v3" \
  --annotation-root "$RFI_AI_KIT/data/unlabelled-200-v3/python-annotated"
python -m cs163_rfi.ai_label_prepare \
  --kit-root "$RFI_AI_KIT" --human-data "$RFI_AI_HUMAN" --output "$RFI_AI_ROOT/data" \
  --frames-root "$RFI_AI_KIT/data/unlabelled-200-v3" \
  --annotation-root "$RFI_AI_KIT/data/unlabelled-200-v3/python-annotated" --expected-retained 200
```

The auditor reproduces labels, renders and native decoding. Preparation checks complete source fingerprints, cross-cohort raw-byte aliases, mask alignment and the frozen split before writing `data/protocol.json`. It never modifies the supplied data.

Submit the GPU pilot, then start the resumable controller with the same arguments:

```bash
python scripts/ai_label_grid.py submit-pilot \
  --protocol "$RFI_AI_ROOT/data/protocol.json" --plan configs/ai_label_grid.json \
  --run "$RFI_AI_ROOT/reports" --checkpoints "$RFI_AI_ROOT/checkpoints" \
  --repo "$PWD" --python "$(command -v python)"
```

Replace `submit-pilot` with `monitor` for the second invocation; keep that process running independently of the SSH session. The controller waits for the pilot, runs at most two candidates concurrently, verifies authoritative Slurm completion and chains screening, finalists and frozen human evaluation. It records job IDs and refuses configuration/source drift or duplicate submissions. Resume `monitor` with identical paths after inspecting any terminal failure.

Each epoch records static train/validation AP, total and per-class BCE, prediction-positive fraction, updates and duration. The pilot verifies native forward/backward geometry, finite gradients and repeated-image loss decrease for every architecture. Package/GPU versions, histories and figures remain private; only verified figures go into the presentation outline. Nothing under `results/` or executed notebook outputs belongs in Git.
