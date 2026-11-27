# Frozen-model comparison

Review the executed [week 10 notebook](../../notebooks/week_10/synthetic_baselines_runtime_sim2real.ipynb). The tables and figures use one frozen checkpoint, SHA256 `67871ef79c446ec970521b56ce0dd6b5df771163d1b31fb5a07110b21be39f82`.

The CNN has eight convolution layers, row/column feature pooling, and a local-power plus antenna-mean input. It was trained on feed B. Applying the same weights independently to A is cross-polarization transfer. Primary context averages 10 antennas, including the target; normalization uses each image/channel's median and IQR without labels.

| Pooled valid-pixel AP | Synthetic test | Real external |
|---|---:|---:|
| B | 0.799915 | 0.513807 |
| A transfer | 0.720088 | 0.279340 |
| Both feeds pooled | 0.759833 | 0.409731 |

Synthetic test contains 20 recordings × 10 antennas × 2 feeds = 400 polarized images. Real evaluation uses all 132 labelled frames, 66 per feed; only annotated feeds contribute. These 132 are the external evaluation cohort, not the historical 33-frame test split. Human labels were not used to train or calibrate this checkpoint.

Interpret the gap with these limits:

- Real truth consists of filled human boxes; synthetic truth marks injected pixels. AP is sensitive to label definitions and positive prevalence.
- 86 real frames share source events with synthetic training, 46 do not; zero exact background blocks overlap. Seen-event/unseen-event real AP is 0.438746/0.382299. This is not a fully unseen-source experiment.
- Synthetic context antennas have quality flags. No exact real block has matching quality metadata, so real antenna quality is unknown. Deterministic selection matches context count, not guaranteed receiver quality.
- The prespecified all96 secondary condition lowers real pooled AP to 0.287791. Primary results remain matched10.

`baseline_comparison.json` compares identical valid pixels with the supplied SK and bandpass masks. Only the CNN provides continuous ranking AP; baseline binary-score AP is labelled separately. The CNN cutoff targets FPR ≤ 0.001 on B-feed synthetic validation background pixels and is frozen for both test feeds. Baseline settings retain their own operating points. Pooled test precision/recall/FPR are CNN 0.6668/0.7815/0.001371, SK 0.0143/0.0568/0.013717, and bandpass 0.3328/0.2676/0.001883. These are different FPRs, not a matched-FPR comparison.

Median forward latency per polarized image is H200 6.085 ms, L40S 9.698 ms, V100 13.171 ms, and P100 23.558 ms. Batch 1, 4096×384 pixels, FP32, TF32 disabled, 20 warmups, 100 synchronized CUDA-event measurements. Loading, normalization, antenna averaging and device transfer are excluded. Detection evaluation preserves its original recorded numerical settings; benchmark inference uses strict FP32.

## Rebuild the review

Install the project using the repository environment setup and configure `.env`; the saved-result notebook needs no dataset or checkpoints. From the repository root:

```bash
python scripts/publication_summary.py
```

This rebuilds three CSV tables and three PNG figures from aggregate JSON. Open the week 10 notebook to review them and its consistency assertions.

Full inference requires the external frozen checkpoint, resolved injection manifest, native dataset and supplied kit, frozen human protocol/cache, and original unlabelled voltage blocks. Set the configured data/checkpoint paths, then run:

```bash
python scripts/publication_transfer.py \
  --checkpoint "$CHECKPOINT" --checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --manifest "$MANIFEST" --real-data "$HUMAN_DATA" --raw-root "$UNLABELLED_DATA" \
  --output "$NEW_OUTPUT" --approve-all-human --include-real-all96
```

Use a new output directory; existing results are preserved. Add `--preflight-only` for CPU provenance checks. The full run verifies frozen validation B AP before interpreting transfer, checks raw/cached local power alignment, and saves compact histograms outside the repository. Baseline regeneration uses `scripts/publication_baselines.py`; GPU timing uses `src/cs163_rfi/inference_benchmark.py`. Their `--help` output lists required native-source inputs.

`transfer_summary.json` contains aggregate metrics and original completion fingerprints without private paths or frame identities. Runtime JSON retains environment, timing summaries and checkpoint/input fingerprints. Model weights, raw data and per-image score histograms remain external.
