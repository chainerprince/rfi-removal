# Runtime measurement

## Original synthetic dataset

The presentation recap uses the original v1 dataset: native 4096×128 power images, ten antennas and one X feed. A Global CNN input has local power and aligned ten-antenna mean power, with the original fixed normalization. SK and bandpass receive unnormalized local power. The two input features are not two polarizations.

Compare Global CNN, SK and bandpass at batches 1, 20, 50, 100, 200 and 500 on each GPU. All three methods must use the same allocation, frozen image and batch definition. Repeat the image only to measure throughput; this does not create independent observations. Detector reductions must remain independent across images. Before interpreting timings, compare batched CNN logits with single-image logits and statistical masks with the supplied CPU implementation.

Measure resident GPU computation using synchronized CUDA events, after 20 warmups and over 100 repetitions. Record batch latency, latency divided by batch size, images per second, peak memory and software/hardware versions. Mark actual out-of-memory failures without changing precision or resolution. Use FP32 and disable TF32 for the CNN. Warm threshold caches before timing statistical methods. Their dense Boolean outputs retain native time/frequency coordinates.

Loading, normalization, antenna-mean construction, transfers and batching wait are outside these timers. Thus the comparison measures compute throughput, not complete pipeline latency or proof of real-time array processing. A parity-checked CUDA statistical adapter must be labelled as such; it is not the supplied CPU implementation.

![Global CNN, SK and bandpass batch-size runtime](../../../docs/figures/synthetic_runtime.png)

The figure shows median batch latency divided by batch size; crosses mark measured out-of-memory failures. All three methods share one GPU allocation per hardware type. The 72 configurations contain 68 successful measurements and four memory failures. An H200 recheck on 2 December 2026 at batches 1, 20 and 500 reproduced all nine timings within 1.9%, cross-checked CUDA events against fully synchronized host-wall timings, and passed output-parity checks. These measurements concern the original synthetic model, not the larger model trained on automated real-data labels.

## Separate injection dataset

The repository's `inference_benchmark.py`, `batch_inference_benchmark.py` and `baseline_runtime.py` implement the separate injection study at 4096×384 with two feeds. Their supplied voltage flagger operates on a full 96-antenna/two-feed block and returns compact channel masks. Dividing block latency by 192 is an amortized equivalent, not measured one-image latency. These inputs, output forms and boundaries differ from the original synthetic comparison above.

For that study, record moments, rules on cached moments, each raw-to-mask path and both detectors sharing moments separately. Verify exact source/input fingerprints and CPU-reference masks. Do not add independently measured medians to estimate a combined pipeline. See each command's `--help` for required external data and checkpoint arguments.

## Storage

Keep raw measurement reports and checkpoint provenance in private project storage. Generated local `results/` files and executed notebook outputs are excluded from Git. The reviewed runtime figure above is tracked in `docs/figures`; other presentation figures remain in the outline.
