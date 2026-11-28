# Notebook setup

Weekly folders follow the project sequence. `archive/` preserves the provided starter notebook/HTML and the original team Colab notebook; these are provenance references. `RFI_unet_team.ipynb` redirects to the current grid notebook.

All active notebooks import the installed package; none modifies `sys.path`. Configure `.env` before opening them. Outputs go through `cs163_rfi.paths`; checkpoints stay outside the repo. Tracked notebooks have outputs and execution counts cleared. Generated metrics, figures and executed notebooks are excluded from Git. Obtain the matching private experiment result bundle before running saved-result review cells, or generate the outputs with the experiment code. A fresh clone contains no saved results.

## Fresh Google Colab runtime

1. Clone the repository and install it, rather than uploading a notebook alone:

   ```python
   !git clone https://github.com/chainerprince/rfi-removal.git
   %cd /content/rfi-removal
   %pip install -e '.[notebook]'
   ```

2. Mount Drive if needed, then extract the original starter ZIP into `/content` or another folder outside the clone. Do not upload data to git. A failed or incomplete ZIP extraction must be fixed before training.
3. Write `.env` in the cloned repository, adapting these example paths:

   ```python
   from pathlib import Path
   Path('.env').write_text(
       'RFI_NAME=my-run\n'
       'RFI_DATA_DIR=/content/cs163-rfi-starter-v1.0/data/starter-v1.0\n'
       'RFI_CHECKPOINTS_ROOT=/content/drive/MyDrive/rfi_checkpoints\n'
   )
   ```

4. Open a weekly notebook from this checkout using Colab’s Files panel. Run top-to-bottom in a fresh kernel. For a new architecture/width, set the notebook’s configuration before running. Data checks enforce the original splits, shapes, labels and normalization.
5. Persist `results/` and external checkpoints before the runtime ends. Colab’s local files are temporary. Choose GPU for full training; exact cross-device floating-point agreement is not promised.

`week_02/results.ipynb`, `week_03/family_analysis.ipynb`, and the reference mode of `week_03/dataset_scaling.ipynb` analyze external saved artifacts. Restore those artifacts under local `results/` first. Reviewing artifacts verifies analysis, not fresh model inference.
