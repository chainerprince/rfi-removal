# Project directions

Use these folders to navigate by research question. Each direction contains copies of its Python implementation, launchers, protocol and notebooks, with a README identifying the entry points. Shared implementation stays in `src/cs163_rfi/`, configuration in `configs/`, and HPC launchers in `slurm/`. Run commands from the repository root after following [setup](../CONTRIBUTING.md).

| Direction | Training labels | Evaluation |
| --- | --- | --- |
| [Synthetic](synthetic/README.md) | Original v1 injected-pixel masks | Synthetic evaluation and separate frozen synthetic-to-real transfer |
| [Injection to human](injection_to_human/README.md) | RFI injected into measured backgrounds | Injection test and human-box-labelled real observations |
| [Pseudo labels](pseudo_labels/README.md) | Human boxes, optionally supplemented by teacher predictions | Held-out human observing dates; matched human-only controls |
| [AI labels](ai_labels/README.md) | Deterministic boxes detected in rendered images | Frozen external human-labelled cohort |
| [Baselines](baselines/README.md) | Statistical detectors need no learned training labels | Matched inputs, truth and valid-pixel masks |

## Copies and execution

The files directly inside each direction are copied Python implementation modules. Supporting files are grouped under `scripts/`, `notebooks/`, `configs/` and `slurm/` where applicable. These copies let you inspect each project direction together. Shared modules may appear in more than one direction.

The originals remain the maintained execution sources. Run established commands from the repository root with the installed `cs163_rfi` package. Copied package modules retain relative imports and source-provenance checks; they are not all standalone scripts, and these folders are not self-contained installations. Copied Slurm jobs also retain the original package/script paths. The levels runner is standalone-capable, but its documented data and GPU requirements still apply.

Copied notebooks and protocol documents have relative documentation links repaired for their new locations. Notebook code cells and execution paths remain unchanged. Do not run a copied notebook builder or edit only a copy expecting the package workflow to change.

[COPY_MANIFEST.json](COPY_MANIFEST.json) records the source commit, original location, copy location, source SHA-256 (`sha256`) and copy SHA-256 (`copy_sha256`). Python, shell and configuration files are byte-identical to their sources; documentation/notebook link adjustments are recorded separately. After a source change, refresh the corresponding copies and manifest together. Keep functional changes in the maintained originals so existing jobs and provenance checks stay consistent.

Before committing, run the standard-library [verification script](verify_copies.py) from the repository root:

```sh
python3 experiments/verify_copies.py
```

It checks source/copy hashes, Python and shell syntax, JSON format, unchanged notebook code, cleared outputs, unexpected experiment files and local documentation link targets. It does not execute training, validate external data/checkpoints or prove model performance.

## Results and selection

Select model settings, checkpoints and thresholds on validation data, then freeze selection before test evaluation. Keep synthetic/injection pixel truth separate from coarse human-box truth. There is no single ranking across these different targets.

For any claimed strongest configuration, retain the run ID, code commit, dataset/split fingerprints, feature/context settings, normalization, seed, validation selection metric, checkpoint hash, test metrics and external artifact location. Distinguish reported measurements from independently reproduced results.

Datasets, checkpoints and result bundles remain external as described in [CONTRIBUTING.md](../CONTRIBUTING.md). This index does not include those artifacts or designate an unverified winner. Weekly notebooks remain under [notebooks/](../notebooks/README.md).
