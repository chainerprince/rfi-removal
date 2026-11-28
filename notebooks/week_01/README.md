# Week 1 — supplied starter

`starter.ipynb` is the instructor-provided tutorial with environment/output paths adapted to this repo. The original notebook and rendered HTML remain in `../archive/`. It explains native power/masks, SK, bandpass, combined flagging, controls and simulation. The final pooled-validation section evaluates all 60 validation recordings with the original flaggers.

`baselines.ipynb` contains the corrected `Week1_code.ipynb` analysis: pooled validation totals, illustrative error masks and an optional FAR sweep. Its three methods' native confusion counts match fresh inference exactly. The combined method includes production channel expansion after the SK/bandpass union. Single-example scores are separate from pooled totals.

Generated figures and count tables stay in ignored local `results/`; supply the private historical artifacts for comparison.
