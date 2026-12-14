# Final real-data Global CNN

`final_cnn.pt` contains the trained weights of the automated-validation-selected
CNN 16/4. `final_cnn.json` records its checksum, architecture, normalization,
frozen cutoff and reference measurements. The compact checkpoint excludes
optimizer state and private sample metadata.

Run [the tutorial](../tutorials/README.md) for inference and benchmark figures.
The implementation reuses the existing context and capacity model classes.
This is a real-data model with four input channels and two polarization outputs;
it is separate from the original synthetic model used for runtime benchmarks.

Human-benchmark full-score Pixel AP is approximately 0.5077. The model was
selected on automated validation data, not on this human score. The direct
intensity labeller has higher F1 at the reported operating points; “selected
model” refers to the validation-selected neural network.
