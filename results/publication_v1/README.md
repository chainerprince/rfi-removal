> This study uses the newer injection dataset (4096×384, two feeds), not the original one-feed v1 synthetic recap. See [original recap](../week_01/synthetic_recap/README.md).

# Frozen-model comparison

This is the separate injection-model study. The [original synthetic transfer notebook](../../notebooks/week_10/synthetic_to_real.ipynb) uses a different checkpoint; do not mix their results. The tables and figures use one frozen checkpoint, SHA256 `67871ef79c446ec970521b56ce0dd6b5df771163d1b31fb5a07110b21be39f82`.

The CNN has eight convolution layers, row/column feature pooling, and a local-power plus antenna-mean input. It was trained on feed B. Applying the same weights independently to A is cross-polarization transfer. Primary context averages 10 antennas, including the target; normalization uses each image/channel's median and IQR without labels.

| Pooled valid-pixel AP | Synthetic test | Real external |
|---|---:|---:|
| B | 0.799915 | 0.515862 |
| A transfer | 0.720088 | 0.268615 |
| Both feeds pooled | 0.759833 | 0.402772 |

Synthetic test contains 20 recordings × 10 antennas × 2 feeds = 400 polarized images. Real evaluation uses all 132 labelled frames, 66 per feed; only annotated feeds contribute. These 132 are the external evaluation cohort, not the historical 33-frame test split. Human labels were not used to train or calibrate this checkpoint.

Interpret the gap with these limits:

- Real truth consists of filled human boxes; synthetic truth marks injected pixels. AP is sensitive to label definitions and positive prevalence.
- 86 real frames share source events with synthetic training, 46 do not; zero exact background blocks overlap. Seen-event/unseen-event real AP is 0.430412/0.379090. This is not a fully unseen-source experiment.
- Synthetic context antennas have quality flags. No exact real block has matching quality metadata, so real antenna quality is unknown. Deterministic selection matches context count, not guaranteed receiver quality.
- The prespecified all96 secondary condition lowers real pooled AP to 0.287791. Primary results remain matched10.

`baseline_comparison.json` compares identical valid pixels with the supplied SK and bandpass masks. All methods are labelled Pixel AP. CNN AP uses probability scores; statistical AP uses flag outputs. The CNN cutoff targets FPR ≤ 0.001 on B-feed synthetic validation background pixels and is frozen for both test feeds. Baseline settings retain their own operating points. Pooled test precision/recall/FPR are CNN 0.6668/0.7815/0.001371, SK 0.0143/0.0568/0.013717, and bandpass 0.3328/0.2676/0.001883. These are different FPRs, not a matched-FPR comparison.

Median forward latency per polarized image is H200 6.085 ms, L40S 9.698 ms, V100 13.171 ms, and P100 23.558 ms. Batch 1, 4096×384 pixels, FP32, TF32 disabled, 20 warmups, 100 synchronized CUDA-event measurements. Loading, normalization, antenna averaging and device transfer are excluded. Detection evaluation preserves its original recorded numerical settings; benchmark inference uses strict FP32.

The corrected real scores use the final packed axis for feed and preserve the two within-pack time samples. [Official-decoder verification](real_decoder_verification.json) checks both feeds and local/10/96-antenna power on first/last cohort frames; all raw files also match their frozen hashes. Weights and synthetic results are unchanged. Earlier matched10 real scores are superseded.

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

## Statistical runtime and related work

The [runtime protocol](../../docs/runtime_protocol.md) documents CPU and P100/V100/L40S/H200 measurements of the supplied SK/bandpass implementation. `baseline_runtime_table.csv` retains shared-moment computation, each rule on cached moments, each raw-to-mask path and both methods sharing moments. Raw recording 220 is regenerated exactly, then the stored uint8 representation must reproduce the frozen CNN benchmark input bit for bit. All devices must return the same baseline flags.

Statistical latency is per full 96-antenna/two-feed block; `/192` is explicitly amortized throughput, not batch-one latency. CNN timing starts from normalized GPU-resident features and produces dense logits; statistical raw-to-mask timing includes official transfers and produces compact channel flags. These boundaries and output detail differ, so no controlled end-to-end speedup is claimed. See [protocol](../../docs/runtime_protocol.md), [figure](baseline_runtime.png), and [literature references](../../docs/runtime_literature.md). Published U-Net/R-Net results remain separate qualitative context, not reproduced measurements on our dataset.

Rebuild these tables/figure using `python scripts/summarize_baseline_runtime.py` after the five verified reports are present under `baseline_runtime/`. Full reruns use `slurm/benchmark_baselines.sh` with the pinned recipe/backgrounds and CNN-input fingerprint described in the protocol.

## CNN batch scaling

The [figure](batch_runtime.png) and [table](batch_runtime_table.csv) compare batches 1/20/50/100/200/500 on the same four GPU families. Same frozen eight-layer weights, native resolution, FP32 and deterministic settings; each successful output is checked against batch one. The repeated frozen image is a compute microbenchmark, not additional test data. All four jobs completed: 12 configurations passed; 12 reached actual GPU memory limits. [Verification](batch_runtime_verification.json) binds the frozen inputs, source and measurement records.

| GPU | Batch 1 images/s | Best measured images/s | Best measured batch | Largest successful requested batch |
|---|---:|---:|---:|---:|
| P100 | 42.34 | 42.34 | 1 | 20 |
| V100 | 75.92 | 76.88 | 20 | 20 |
| L40S | 102.16 | 102.16 | 1 | 50 |
| H200 | 164.62 | 172.08 | 200 | 200 |

H200 gains about 4.5% throughput; batch 50 already reaches 171.97 images/s with 24.04 GiB peak allocated memory, versus 172.08 images/s and 96.15 GiB at batch 200. V100 gains about 1.3%; larger batches do not improve P100/L40S throughput here. All four GPUs run out of memory at batch 500. These are single-allocation timing measurements, not statistical evidence that tiny timing differences generalize. Larger successful sizes are requested values, not an exhaustive search for maximum capacity.

Timings exclude preprocessing, transfers and batching wait. Statistical results still use their own full-block pipeline and coarser flags; batching does not establish a controlled end-to-end speed advantage. Rebuild with `python scripts/summarize_batch_runtime.py`; run new GPU measurements with `slurm/benchmark_batch_inference.sh` and a fresh output folder.
