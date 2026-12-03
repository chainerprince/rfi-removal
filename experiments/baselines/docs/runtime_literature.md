# Published RFI runtime references

External benchmarks provide qualitative context only. Different data, hardware, numerical settings and timing boundaries prevent a controlled speed ranking against this repository's methods.

- Akeret et al. describe a U-Net for RFI flagging and report GPU throughput. Read the timing units and image representation before comparing with per-image latency. See the [paper](https://arxiv.org/html/1609.09077v2) and the authors' [tf_unet](https://github.com/jakeret/tf_unet) implementation under GPLv3.
- Vafaei Sadr et al. compare R-Net, U-Net and a statistical flagger using whole-dataset timings. These are not per-image latencies. See Section 6.4 and Table 2 of the [paper](https://arxiv.org/html/2005.08992v2) and the authors' [Ngene implementation](https://github.com/vafaei-ar/Ngene).

Reproducing an external method requires a pinned revision, compatible environment, verified input/output adapter and explicit preprocessing/timing boundaries. Keep external published measurements separate from controlled common-input benchmarks. Figures and numerical comparisons belong in the team's presentation outline; generated measurements remain private.
