# Real-data two-polarisation scaling

All five runs are complete and independently verified. See the [results table and checks](../../results/real_polarisation_scaling/README.md) or open `two_polarisation_scaling.ipynb` to review them.

The supplied new-dataset tutorial is [starter_real_data.ipynb](starter_real_data.ipynb). Open this tracked notebook locally and connect Jupyter or VS Code to an authenticated HPC Jupyter server so the dataset stays on HPC. Select the environment with the installed `cs163_rfi` and `dsa110_rfi` packages; configure paths in `.env` and run from the first cell. Executed outputs and connection credentials stay outside Git.


The historical grid winner is CNN/base 8, without skip connections, BCE and Adam learning rate 0.0003. `models.SegmentationModel` now accepts input/output channel counts; its defaults retain the original single-feed model and checkpoint keys. The paired model has 26,522 parameters (original: 26,441). It is trained from scratch, not loaded from a single-feed checkpoint.

One image is `(2, 4096, 384)`: two feeds from the same recording/antenna, with separate output masks (feed 0 is B, feed 1 is A). Each output uses an independent sigmoid/BCE; both feeds may be RFI at the same pixel. The provided DSA-110 v2 kit injects real RFI examples into real backgrounds. A canonical event assignment aligns background observations with the supplied RFI-template pools. The original background and template split maps differ, so checking each role separately is insufficient. The unlabelled and manually annotated data are not used here.

Generation requires the supplied `cs163-rfi-dsa110-v2.0` kit (`dsa110_rfi`), which is separate from `vendor/dsa110`. Keep that kit and its real background files outside this repository. The overnight run uses a private runtime with Python 3.12.9, PyTorch 2.6.0+cu126 and cuDNN 9.5.1 on H200 GPUs. This differs from the repository's default environment; per-allocation versions and package inventories are retained with the experiment. Reusing the frozen dataset reproduces the split; matching training numerically also depends on the runtime and GPU.

First create a private background index. It assigns each background event to its RFI-template pool (or retains the original pool if the event is absent from the template catalog), records the original assignments, and links the unchanged source files. Then generate the dataset:

```bash
python scripts/real_scaling/align_backgrounds.py --source /path/to/backgrounds-v1 --destination /path/to/private/backgrounds-joint
export DSA110_RFI_BACKGROUNDS=/path/to/private/backgrounds-joint
python -m dsa110_rfi.make_dataset --out "$RFI_INJECTION_DATA_DIR" --train 200 --val 20 --test 20 --antennas 10 --bad-antennas ignore --workers 4 --seed 163
python -m cs163_rfi.real_scaling prepare
```

This generates 200 training recordings and 20 per holdout pool, keeping 10 randomly chosen good antennas per recording. The generated directory is read from `RFI_INJECTION_DATA_DIR`; `RFI_DATA_DIR` remains the original starter path for earlier weeks. Background and template events are jointly disjoint across splits; source blocks and line-template identities are also disjoint. Randomly order the 2,000 training images once, then take nested prefixes of 100, 200, 500, 1,000 and 2,000 images. Sample exactly 100 validation and 100 test images without replacement from their respective 200-image pools. Seeds and image identities are frozen in `protocol.json`; there is no label-based rejection/resampling. These are correlated antenna observations, not 2,000 independent sky events.

Per-feed normalization uses valid negative pixels of each training subset only. Ignore masks are excluded from normalization, BCE and all metrics. The kit's good-antenna sampling excludes known bad antennas; this experiment does not measure performance on dead inputs.

Select each checkpoint by pooled validation pixel AP. Minimum 20 epochs; stop after 10 epochs without an AP improvement greater than 0.001; cap at 100. Runs that hit the cap remain explicitly unconverged and do not evaluate test. Checkpoints save model, optimizer, RNG and history for resumption. Epoch shuffling has its own deterministic seed. The same best-checkpoint validation AP must reproduce after reload before test is allowed.

Select one global probability cutoff by validation F1, freeze it and the checkpoint hash, then evaluate the fixed test set once. Report pooled and separate-feed AP, precision, recall, F1 and FPR. AP uses 65,536 quantized probability bins. This cutoff protocol differs from the historical grid's clean-FPR calibration, so thresholded values are not a direct historical comparison. One seed per size is an initial scaling experiment, not evidence of a statistically significant small difference.

```bash
python -m cs163_rfi.real_scaling train --size 100
# Or execute all five sizes sequentially:
python -m cs163_rfi.real_scaling all
```

Use `slurm/run_real_scaling.sh` with the private experiment runtime and `.env`/exported path settings. Results go under `results/real_polarisation_scaling`; model weights mirror this under the external checkpoint root. Generated arrays can live on private scratch storage; keep checkpoints/results and backups in persistent storage. Keep real data private. `tests/test_real_scaling.py` checks shape/parameter compatibility, feed alignment, zero ignored-pixel gradients, AP and cutoff counts, nested sampling and source-leakage rejection.

The injected test is a held-out development test. Generalization to naturally occurring RFI must later be measured on the separately hand-labelled real frames, with a definition that accounts for bounding-box rather than exact pixel truth.

The notebook defaults to reviewing saved results. If `RFI_INJECTION_DATA_DIR` is unset, it reads `protocol_summary.json` so raw observations are unnecessary for review. Set the data path to prepare or train; full image identities and source inventories remain with the private HPC experiment.

## Where to read the implementation

| Component | Purpose |
|---|---|
| `models.SegmentationModel` | Shared grid architecture; configurable feed counts, original defaults preserved. |
| `real_scaling.prepare` | Source-isolation checks, image identities, nested random order, data hashes. |
| `raw_image` / `PairedDataset` | Read both feeds, unpack separate truth masks, and retain the ignore mask. |
| `normalization` | Fit two means/stds from the selected training subset only. |
| `masked_bce` / `epoch` | Valid-pixel optimization and validation histograms. |
| `train` | Checkpoint by validation AP, stop/resume, freeze cutoff, then test. |
| `scripts/real_scaling/verify_results.py` | Independently audit counts, AP, cutoff and saved weights. |

Run the scientific checks with `python tests/test_real_scaling.py`. Audit all completed results with `python scripts/real_scaling/verify_results.py --require-all`; generate the final comparison with `python scripts/real_scaling/plot_results.py`.

For queue backfill, `slurm/run_real_scaling_size.sh` runs one size from `RFI_TRAIN_SIZE`. Submit distinct sizes as separate jobs; their checkpoint and result directories are independent. Aggregate and verify only after all five finish. Hardware/package metadata is stored per allocation so parallel runs do not overwrite provenance. The overnight controller uses an absolute 08:45 Pacific cutoff and scheduler deadlines; interrupted jobs retain checkpoints for resumption.
