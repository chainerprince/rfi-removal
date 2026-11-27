# Published RFI runtime references

These are **qualitative external references**, separate from our measured CNN/SK/bandpass results. Different data, hardware, numerical settings and timing boundaries prevent a controlled speed ranking. Preserve the reported units; do not convert dataset throughput into per-image latency without a defined image size and representation.

## Akeret et al. (2017): U-Net

The authors report approximately **11.6 GB/hour/GPU** for their three-layer, 64-feature U-Net. The passage does not specify an exact GPU model. This supports the feasibility of neural RFI flagging but cannot establish a speed advantage over our 4096×384, batch-one measurements. See Section 3 of the [paper](https://arxiv.org/html/1609.09077v2). The authors provide [tf_unet](https://github.com/jakeret/tf_unet) under GPLv3.

## Vafaei Sadr et al. (2020): R-Net

Section 6.4 and Table 2 report execution times on a **3.3 GB test dataset**:

| Method | Published execution time | Published hardware |
|---|---:|---|
| SDP Flagger | 31 s | Six CPU cores |
| R-Net-5 | 18 s | Tesla P100, 12 GB, as reported |
| R-Net-6 | 24 s | Tesla P100, 12 GB, as reported |
| U-Net-3-16 | 49 s | Tesla P100, 12 GB, as reported |
| U-Net-3-32 | 53 s | Tesla P100, 12 GB, as reported |

These are whole-dataset timings, **not seconds per image**. The study illustrates that parameter count or FLOPs alone need not predict measured runtime. It does not establish how these methods rank on our input or hardware. Sources: [paper](https://arxiv.org/html/2005.08992v2), authors' [Ngene implementation](https://github.com/vafaei-ar/Ngene).

## Presentation use

First show our measured CNN latency and the separately identified SK/bandpass stages. Then use the published table as related-work context, clearly labeled “different data and hardware; not a controlled comparison.” No published AP, AUC or accuracy should be inserted into our common-test-set performance table.

For this iteration, use the published references rather than claiming a reproduction. Benchmarking external code on our task would require a pinned revision, compatible environment, verified input/output adapter and explicit preprocessing/timing boundaries. A later controlled comparison can add that work without delaying the native baseline measurements.
