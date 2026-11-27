# Next experiments

## AI-labelled training: small architecture grid

**Status: queued until the labelled dataset arrives.** The [grid plan](../configs/ai_label_grid.json) specifies eight candidates; it is not a training command or a claim that the new dataset adapter exists. The old capacity-training controller uses the historical normalization and must not be reused unchanged for this study.

The question is whether depth, width and encoder skip connections improve learning from the same AI labels. Use the existing `CapacitySegmentationModel`: CNN/U-Net × base width 8/16 × 2/4 convolutions per block. Every candidate retains the same row/column global feature pooling, axial logit mixture, and antenna-mean input. “Depth” here means convolutions per encoder/decoder block, not the earlier plain full-resolution 2/4/8-layer CNN study. Report total parameters and actual layer counts; changing width or depth changes capacity, not just one abstract measure of expressiveness.

### Fixed setup

- Input `[local B, local A, mean B, mean A]`, shape `[4,4096,384]`; output two independent local-feed logits. Mean power uses all 96 aligned antennas in each block, separately by feed, before normalization. Labels are never averaged across antennas or feeds.
- Normalize each of the four feature images independently: `(x − median(x)) / max(IQR(x)/1.3489795003921634, 1)`, in stored linear-power units. No labels or valid-mask pixels select normalization statistics. Float context needs exact float percentiles; do not apply the uint8-only percentile helper to it.
- Masked unweighted BCE with logits, Adam 0.0003, batch 1; identical training examples, order seeds and update budget across candidates. Unknown pixels and unannotated feeds contribute neither loss nor metrics. Keep weighting/crops/augmentation fixed rather than adding another search dimension.
- Select by pooled native-pixel validation AP, with 65,536 score bins. Freeze the cutoff using AI-validation valid-negative FPR ≤0.001; report achieved FPR, precision and recall. This calibration is against AI labels and may not have the same true human-label FPR.

### Efficient search and stopping

1. Audit and freeze the data/splits; time a short native-resolution pilot and record memory, step time and quota before requesting a GPU budget. Use the complete frozen training subset for every candidate; do not let larger models receive a different cohort.
2. Screen all eight configurations for ten epochs, seed 163. Save epoch curves, train and validation AP measured in evaluation mode, per-class BCE, prediction positive fraction and runtime. Screening ranks learning under a short budget; it does not prove that lower-ranked architectures converge worse.
3. Continue the top two screening checkpoints, including optimizer/RNG state, to a maximum of 60 total epochs. Require at least 20 total epochs, then patience ten for AP improvement ≥0.001; retain the maximum-AP checkpoint. Report epoch-cap terminations explicitly. If the slower model is still improving at the cap, do not claim convergence.
4. Freeze the winner on AI validation before opening human results. If resources permit, confirm the finalists at seeds 164/165 using identical rules. Report seed 163 as a single-seed pilot until then. If validation AP differs by at most 0.001, prefer lower median native-resolution forward latency measured on the same GPU and input; this tolerance is fixed before results.
5. Evaluate the selected frozen weights once on all 132 human-labelled frames, with B, A and pooled AP. Include class prevalence, valid-pixel counts and coarse-box-label caveats. Keep the current injection-trained frozen model as a separately declared reference. Do not tune the architecture, normalization, thresholds or rounds on the 132 results.

### Dataset handoff contract and launch gates

The coworker's handoff should contain a versioned frame manifest, label arrays or boxes, and generator provenance (model/prompt/version or intensity algorithm and settings). A useful row identifies `frame_id`, source `event`/observing date, `block`, physical `antenna`, native time/frequency shape, feed order, power paths, context/raw-block reference, label format, annotated feeds, valid/unknown pixels and content hashes. Native power and context must be available; a rendered PNG alone cannot reproduce the calibrated power input. Record whether every visible region was labelled: outside-box pixels are clean only if the labelling procedure explicitly covers the whole frame.

Use source-event-disjoint AI training/validation groups, approximately 80:20 by usable labelled frames, with feed/clean-positive coverage where possible. Keep all antennas and adjacent blocks from an event together; prefer date isolation when the number of observing dates supports it. Freeze the chosen manifest and report actual group/frame counts instead of forcing a pixel- or antenna-random 80:20 split. Reserve all 132 human frames and their exact source blocks before choosing AI examples. For a strict unseen-source claim, exclude their source events as well; if that leaves inadequate data, stop and revise the protocol explicitly rather than silently accepting overlap. Publish the overlap audit regardless.

Before training, verify unique IDs/hashes, disjoint source groups, `[4,T,F]` feature geometry and B/A ordering, all-96 context against raw power, robust statistics independently per feature, box/pixel orientation, unknown-mask exclusion, positive/negative label counts, finite native-resolution forward/backward gradients, output geometry and a tiny overfit check. Show a few overlays and compare the label generator itself with its frozen reference settings. A hard-coded intensity rule can be fast and useful, but its quality and cost must come from the coworker's measured evidence; this plan does not assume that it already generalizes to the human benchmark.

The proposed input manifest needs an adapter after the handoff; the existing `weak_data` private human protocol is not automatically an AI-label format. Run `python scripts/validate_ai_label_plan.py` now to check the planned model configurations and small-shape forward passes. Passing that check is **not** permission to launch training before the data gates above pass.
