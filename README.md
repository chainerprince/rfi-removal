# RFI detection — CS163

Detect interference in native time × frequency power images. Start with the [project directions](experiments/README.md) to find the implementation, configuration and launchers for each line of work.

For the final real-data model, start with the [runnable tutorial](tutorials/README.md).
It includes the compact trained checkpoint, native-input inference, visualizations
and verification of the frozen 132-frame human benchmark.

| Direction | Scope |
| --- | --- |
| [Synthetic](experiments/synthetic/README.md) | Original synthetic Global CNN with axial pooling and antenna-mean context. |
| [Injection to human](experiments/injection_to_human/README.md) | Injection training/validation and frozen evaluation on human-labelled observations. |
| [Pseudo labels](experiments/pseudo_labels/README.md) | Human-only baselines and controls, CNN/U-Net teacher–student learning, and larger models. |
| [AI labels](experiments/ai_labels/README.md) | Training on automatically generated boxes; label provenance and architecture selection. |
| [Baselines](experiments/baselines/README.md) | Statistical detectors and matched performance/runtime comparisons. |

Experiment folders contain copies of the relevant Python files, notebooks, configurations and launchers. Shared implementations in `src/cs163_rfi/` remain the maintained execution sources; see the [copy and execution notes](experiments/README.md#copies-and-execution). The weekly notebooks below preserve the project history. Week 1 is supplied starter code; Weeks 2–3 contain the team's early experiments.

| Week | Notebook | Purpose |
| --- | --- | --- |
| 1 | [Starter and baselines](notebooks/week_01/starter.ipynb) | Load data; run SK, bandpass and combined flagging; inspect errors. |
| 1 | [Baseline comparison](notebooks/week_01/baselines.ipynb) | Corrected pooled validation totals, error examples and optional FAR sweep. |
| 2 | [Grid search](notebooks/week_02/grid_search.ipynb) | CNN/U-Net × widths 8/16 × BCE/MSE/L1 × rates 0.0003/0.001. |
| 2 | [Results](notebooks/week_02/results.ipynb) | Rank the 24 validation results and compare factor means. |
| 3 | [Duty-cycle evaluation](notebooks/week_03/duty_cycle_A_eval_sweep.ipynb) | Compare a fixed U-Net and statistical methods across duty cycles. |
| 3 | [Duty-group training](notebooks/week_03/duty_cycle_B_train_mix.ipynb) | Train with low, high or combined duty cycles. |
| 3 | [Family analysis](notebooks/week_03/family_analysis.ipynb) | Compare pooled error rates with recording-level bootstrap intervals. |
| 3 | [Source strength](notebooks/week_03/source_strength.ipynb) | Analyze the fixed full-data model by power band; optionally train balanced groups. |
| 3 | [Imbalance remedies](notebooks/week_03/imbalance_remedies.ipynb) | Compare foreground crops, focal loss and weighted BCE. |
| 3 | [Dataset scaling](notebooks/week_03/dataset_scaling.ipynb) | Train on nested subsets of 10–100 recordings. |
| 4 | [Real-data starter](notebooks/week_04/starter_real_data.ipynb) | Supplied real-data loading, injection and inspection examples. |
| 4 | [Two-polarisation scaling](notebooks/week_04/two_polarisation_scaling.ipynb) | Grid-selected CNN on 100–2,000 injected paired inputs. |
| 5 | [Human boxes and pseudo-label learning](notebooks/week_05/weak_pseudo_learning.ipynb) | Date-isolated CNN/U-Net self-training with all-96-antenna context and matched human-only controls. |
| 8 | [Injection model depth](notebooks/week_08/injection_model_depth.ipynb) | Supplied 2/4/8-layer full-resolution CNN comparison, width 16, three seeds, feed B; validation only. |
| 9 | [Larger models and pseudo-label continuation](notebooks/week_09/weak_capacity_learning.ipynb) | Wider/deeper axial CNN/U-Net with fixed data; best-teacher versus sequential-student learning and human-only controls. |
| 10 | [Original synthetic-to-real transfer](notebooks/week_10/synthetic_to_real.ipynb) | Original Global CNN on synthetic data and 132 real frames. |
| 10 | [Context-controlled depth and transfer](notebooks/week_10/context_depth_transfer.ipynb) | Validation-selected 2/4/8-layer comparison and frozen-weight transfer. |
| 10 | [Failure analysis: human-labelled, AI-labelled and injected test sets](notebooks/week_10/combined_failure_analysis.ipynb) | `best_weights` (the AI-label grid winner, trained with the mean of all 96 antennas, bad ones included) against `gcnn_inj96` (good antennas only) on human-labelled, AI-labelled and injected frames: pixel AP, the Shapley cost of each kind of error, positive/negative pixels per test set, and human vs script boxes on the same frames. Regenerate its results with `sbatch slurm/run_failure_analysis.sh` (the earlier `gcnn_inj96`-only version is kept in `experiments/injection_to_human/`). |


## Run

Run `bash setup.sh`, configure `.env` using [.env.example](.env.example), activate `conda activate ./.conda`, and open a weekly notebook with that kernel. See [notebook setup](notebooks/README.md) for Colab and [CONTRIBUTING.md](CONTRIBUTING.md) for HPC jobs.

The repository contains implementation and output-free notebooks. Datasets, training checkpoints, experiment outputs and executed notebooks are stored separately. The compact final inference checkpoint and manifest are included in `models/` for the tutorial. Generated metrics and figures go to the ignored local `results/` directory. Notebooks that review saved runs require the corresponding private result bundle; those bundles are not included in a fresh clone. Figures are presented in the team's presentation outline.

## Datasets and models

- **Original synthetic v1:** ten antennas, one X polarization, native power `[4096,10,128,1]`; split by recording. Weeks 1–3 use this dataset.
- **Injection v2:** generated RFI injections into measured backgrounds, two feeds, native images `[4096,384]`. The corrected export stores 96 antenna slots; flagged antennas are excluded from context. Keep the supplied v2 package and data outside Git.
- **Unlabelled real data:** human boxes provide coarse masks. Keep source dates/events separate between training and evaluation; filled boxes differ from exact injected-pixel truth.

The original [Global CNN](src/cs163_rfi/global_cnn.py) is a width-8 encoder/decoder without skips. It uses row/column pooling, axial logit context and two input features: local power and aligned ten-antenna mean power from the same polarization. These are not two polarization channels. Preserve its checkpoint and fixed training normalization for same-weights transfer.

Later injection and human-supervised experiments use separate configurations and checkpoints. The [transfer notebook](notebooks/week_10/synthetic_to_real.ipynb) and `synthetic_transfer.py` keep the original synthetic model separate from those studies. Transfer changes the loader and native spatial shape; it preserves feature meanings, learned weights and output coordinates.

For original-synthetic transfer to the corrected injection test split, run:

```bash
python -m cs163_rfi.synthetic_transfer --injection-test \
  --checkpoint ORIGINAL_WEIGHTS --metadata ORIGINAL_PROVENANCE \
  --data FULL96_INJECTION_ROOT --full-array-protocol TARGET_CONTEXT_PROTOCOL \
  --output NEW_RESULT_FOLDER
```

The verified protocol preserves the original ten physical target antennas in each of the 20 held-out recordings. Context averages all usable antennas from the 96-axis source, excluding flagged antennas. Both feeds are evaluated separately with unchanged weights, fixed synthetic normalization and native resolution. Exact Pixel AP includes every valid pixel; human boxes and injected-pixel labels define different targets. Omitting `--full-array-protocol` reproduces the historical ten-antenna-context evaluation.

For controlled injection training, use `controlled_injection_data.py` and `controlled_injection.py` as described in [the full-array procedure](docs/context_depth_followup.md#controlled-full-array-correction). The 96 stored antennas provide context; the original ten target antennas per recording remain fixed. Selecting every stored antenna as a training target would create a larger experiment. The older local-only scaling study keeps its original inputs.

## Human labels, automated labels and retraining

- [Human labels](data/human_labels/README.md): all 134 completed annotations,
  including two uncertain frames; `benchmark.json` identifies the frozen 132.
  Original names such as `0001.png` are preserved in `boxes.json` and the index.
- Generate the Claude-assisted deterministic labels with
  `python scripts/annotate_rfi-v1.py --input-dir data/unlabelled-200-v3/frames --output-dir data/automated_labels`.
  It runs locally and does not call a language-model API.
- Prepare training/validation data and the reserved human benchmark:

  ```bash
  python scripts/prepare_model_data.py --output data/training_cache \
    --automated-frames data/unlabelled-200-v3/manifest.json \
    --automated-boxes data/automated_labels/boxes.json
  python scripts/retrain_final_model.py --device cuda
  ```

The supplied raw blocks belong in `data/unlabelled-v1/`; no raw recordings or
PNG images are included in Git. The script checks source-event isolation,
uses date-grouped training/validation splits, and retains all-96-antenna context.
Retraining uses masked BCE and Adam at 0.0003, ten screening epochs followed by
validation-stopped continuation (20–60 total epochs; patience ten). It retrains
the selected architecture, not the eight-model search; human labels are never
used for training or selection. Weights and histories go to `results/retrain/`; `inference.pt` and its manifest
contain the new validation-selected model and cutoff. To run it:

```bash
python tutorials/final_model.py --checkpoint results/retrain/inference.pt \
  --retrained --output results/retrained_frame \
  predict --raw data/unlabelled-v1/BLOCK.raw.npy --antenna 20
```

Run training in a GPU compute allocation on HPC. Use a new `--output` for an independent run. Dataset provenance and hardware can
change a newly trained model's scores; the bundled weights reproduce the frozen
reported result. See [the tutorial](tutorials/README.md) for that verification.

Default paths are relative to this checkout. Larger external datasets can be
symlinked into `data/` or supplied through CLI arguments or `.env`; relative
`.env` paths resolve from the repository root.

## Implementation

| Module | Purpose |
|---|---|
| `data.py`, `voltage.py`, `simulation.py` | Original recording I/O, voltage representation and simulation. |
| `flagging.py` | SK, bandpass and combined statistical flagging. |
| `experiment.py` | Original grid models, losses, training, metrics and calibration. |
| `global_cnn.py`, `context_models.py` | Original Global CNN and axial context features. |
| `real_scaling.py`, `injection_depth.py`, `context_depth.py` | Paired-feed scaling and injection architecture experiments. |
| `controlled_injection_data.py`, `controlled_injection.py` | Verified physical-target mapping, full-array context, preflight checks and controlled depth reruns. |
| `weak_data.py`, `weak_learning.py`, `capacity_models.py`, `capacity_training.py`, `capacity_pseudo.py` | Human-data preparation and consensus pseudo-label continuation. |
| `synthetic_transfer.py`, `transfer_evaluation.py` | Separate original-synthetic and injection-model transfer evaluation. |
| `ai_label_data.py`, `ai_label_prepare.py`, `ai_label_training.py` | Native automated-label inputs, isolated split and validation-selected architecture grid. |
| `failure_common.py`, `failure_train.py`, `failure_event_recall.py`, `failure_injected_inr.py`, `failure_gallery.py`, `failure_human.py` | Global CNN failure analysis: training of `gcnn_inj96`, scores, exact re-simulated injection power, measured box excess, AP decompositions and example frames (needs `RFI_KIT_DIR` and `RFI_FULL96_INJECTION_DIR`). |

Choose checkpoints and thresholds on validation data, freeze those choices, then evaluate test. Pixel AP summarizes ranked scores; thresholded precision, recall and FPR depend on the selected cutoff. Statistical flag-output AP and CNN probability-score AP use different score representations. See weekly notebook introductions for each experiment's protocol.

## Further experiments

[Context-controlled depth](docs/context_depth_followup.md), the [AI-label grid](docs/next_experiments.md), and [heterogeneous teachers](docs/multimodel_followup.md) describe implementation and experiment design. Runtime boundaries and external references are documented in [runtime protocol](docs/runtime_protocol.md) and [related work](docs/runtime_literature.md).
