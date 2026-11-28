# Week 2 — grid search

`grid_search.ipynb` runs six independent loss/rate combinations for one architecture/width pair. Run all four pairs for the full 24 configurations. Shared code is in `cs163_rfi.experiment`: data checks → normalization → histogram metrics → models/losses → training/resume → calibration → evaluation → grid orchestration.

CNN/8 has 26,441 parameters; U-Net/8 has 29,321. Both use two pooling levels and transposed-convolution upsampling. Checkpoint selection uses highest validation AP; meaningful-improvement patience uses 0.001, minimum 20 epochs, patience 10. Unfinished runs must resume until plateau.

`results.ipynb` ranks saved validation settings and presents equal-weight marginal means. It requires the matching historical grid bundle under local `results/`; saved tables are not tracked. Thresholded recall must be distinguished from probability ranking.
