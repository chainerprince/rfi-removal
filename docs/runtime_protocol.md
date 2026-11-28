# Statistical and neural runtime boundaries

The supplied v2 SK and bandpass functions process a native packed voltage block for **96 antennas and two feeds**. Their shared `autos` stage calculates moments over accumulation lengths 64/256/1024/4096. Each method returns a compact Boolean `(96,384,2)` mask, constant across all 4096 time bins. This differs from the CNN's dense `(1,1,4096,384)` logits.

`cs163_rfi.baseline_runtime` regenerates frozen test recording 220 using the original recipe, then verifies exact power, injected truth, ignored pixels and metadata against the saved recording. It must also reconstruct the exact normalized B-feed input used by the CNN benchmark, checking its SHA256 and retained/physical antenna identity. This alignment uses the verified stored uint8 power representation, as the CNN did; the equal-valued generator output is float32 and can round differently during normalization. Neither raw voltages nor the baseline computations are changed by this input-alignment check. Simulation, verification and hashing are outside timers.

For CPU and each requested GPU, measure these separately:

- `moments`: packed host voltages → shared moments;
- `sk_rules` / `bandpass_rules`: precomputed same-device moments → compact host masks;
- `raw_to_sk` / `raw_to_bandpass`: host voltages → each compact host mask, recomputing moments;
- `raw_to_both`: host voltages → both compact masks, computing moments once.

Use one torch CPU thread, five warmups and 20 synchronized host-wall measurements. Record median, p95, complete samples, CPU model, GPU/software versions, source/input hashes and actual output parity. Every warmup and timed mask must equal the CPU reference used for the accuracy study; a mismatch fails rather than silently substituting a numerically different detector. Disk I/O and compact-mask broadcast expansion are excluded. CUDA `autos` includes the official host-to-device transfer, and detector calls include their official host NumPy return. Shared moments do not imply adding independently measured medians gives the combined time; use `raw_to_both` directly.

Report full-block latency first. Dividing by **192 polarized antenna images** is an amortized throughput equivalent, **not batch-one per-image latency**. The API fixes the full-array dimensions, so slicing to one feed/antenna would change the implementation. The CNN's existing numbers are forward-only from a normalized GPU-resident input and exclude normalization, antenna averaging and transfers. Consequently these results characterize the supplied implementations; they are not a strictly controlled end-to-end speedup comparison. GPU-host CPU differences are recorded and must not be attributed solely to GPU type.

Per-image latency alone does not establish real-time operation for the whole array. That claim requires the complete pipeline's sustained throughput across all required antenna/feed images relative to the block arrival rate. CNN full-array batching and end-to-end throughput were not measured here.

Use `slurm/benchmark_baselines.sh` on a CPU allocation (`RFI_BASELINE_RUNTIME_DEVICE=cpu`) or requested GPU allocation (`cuda`), with the same frozen model-input artifact and recipe. Never use the older v1 vendored statistical implementation for this study. The required external v2 kit remains pinned by its source fingerprint; no raw voltage arrays are committed.

## CNN batch scaling

`slurm/benchmark_batch_inference.sh` runs batches 1, 20, 50, 100, 200 and 500 on each of the same four GPU families. Each size starts in a fresh process, with the identical frozen eight-layer checkpoint and normalized native-resolution input, FP32, TF32 disabled and deterministic settings. The input image is repeated into a contiguous batch before timing; this isolates hardware throughput rather than introducing new observations. Twenty warmups precede 100 synchronized CUDA-event forward measurements. All output images must match single-image logits within absolute/relative tolerance 0.0001. An actual CUDA out-of-memory error is reported without substituting a smaller batch, resolution or precision.

Report median/p95 batch latency, median batch time divided by batch size, images/second and peak allocated GPU memory. The per-image quotient is amortized compute time, not latency for a user waiting for a batch to fill. Disk, preprocessing, antenna averaging, device transfers and batching wait remain excluded. Compare batch gains against batch one measured in the same allocation; hardware load and board variants can differ from the earlier single-image run. Statistical throughput remains a separately measured pipeline and produces coarser flags. Larger CNN batches alone do not establish an end-to-end speed advantage or real-time array throughput.

Rebuild aggregate figures with `python scripts/summarize_batch_runtime.py` after all four hardware sweeps complete. The runtime notebook displays every requested size, including memory failures.
