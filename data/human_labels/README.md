# Human annotations

All **134 completed annotations** by Selina, Prince (`pmuteget`) and Lei are
included: 51 RFI, 81 clean and two uncertain frames. The frozen benchmark uses
only the 132 RFI/clean frames; uncertain labels are not treated as clean.

- `annotations/0001.json`, etc.: one sidecar per original image, preserving its
  basename, boxes, decision, annotator and source block/antenna/polarization.
- `boxes.json`: boxes indexed by exact original filenames, e.g. `0001.png`.
- `manifest.json`: all completed labels and matching source metadata.
- `benchmark.json`: frozen 132-frame cohort plus hashes of the original normalized
  inputs/masks, used to verify reconstruction from raw recordings.

These filenames refer to **unlabelled-200-v1/frames**, not the separately sampled
v3 automated-label frames. Use source block, antenna and polarization to match
a label to its raw recording. Raw recordings and PNG images are not included.
No service tokens, browser drafts, databases or machine-specific paths are exported.

Coordinates are floating-point `[x_min,y_min,x_max,y_max]` in the original
4096×384 image: x is time, y is frequency index from the top of the image.
Include pixel centres inside the box; right/bottom bounds are exclusive.
Human boxes can contain background gaps. The automated generator instead returns
inclusive integer box coordinates; the preparation script handles each rule.

Reconstruct the benchmark with `python scripts/prepare_model_data.py`, after
placing source `.raw.npy` blocks in `data/unlabelled-v1/`. Every reconstructed
frame must match its frozen array hash before evaluation is accepted.
