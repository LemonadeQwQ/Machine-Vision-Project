# Reproducing the final report

The report studies nine-class lesion classification using dermoscopic images,
clinical images and metadata. All 18 configurations and 90 CV folds completed.
The final delivered E14-GPM model is epoch 35: **58.68% Macro F1 and 75.12%
accuracy (779/1,037)**. It was selected in a later exploratory comparison on the
historically used holdout. The prespecified epoch-46 result remains **53.75%
Macro F1 and 68.66% accuracy (712/1,037)**.

## Recompute the numerical results from saved predictions

Run from the repository root. These commands do not load images or models and
do not train or run inference. They print results to stdout.

```bash
python -B tools/reproduce_report.py
python -B scripts/paired_stopping_comparison.py
```

The first command uses only the Python standard library. It recalculates all
90 fold scores, 18 means and sample SDs, pooled OOF scores, selected-epoch
training/validation errors, recorded costs, parameter counts and paired fold
win counts. OOF scores are recomputed from the saved predicted classes, rather
than averaged from the folds. Parameter counting uses the model matrix shapes
with metadata dimension 28; available E11–E14 run counts are also published.

The second command requires NumPy (the public evaluation environment pins
`numpy==2.4.3`). It recalculates the nine stopping-epoch points and all eight
paired intervals against epoch 46. It preserves the original label order,
uses `Generator(PCG64(42))`, draws 1,037 cases with replacement 10,000 times,
uses the same draw for all nine models, and takes linear 2.5/97.5 percentiles.
Macro F1 includes all nine classes with zero division set to zero. These are
exploratory intervals, not a correction for selecting an epoch on the holdout.

| Report evidence | Public input / result |
| --- | --- |
| 18 configurations, 90 folds and stopping epochs | [CV runs](../reports/reproducibility/cv_runs.csv) |
| Training errors, learning curves and epoch times | [3,733 epoch records](../reports/reproducibility/cv_history.csv) |
| Per-fold and pooled OOF scores | [3,968 OOF cases, with 18 prediction columns](../reports/reproducibility/oof_predictions.csv) |
| Total/trainable parameters | [Parameter counts](../reports/reproducibility/parameter_counts.csv) and `parameter_counts` in `tools/reproduce_report.py` |
| GPM complete OOF class metrics and confusion matrices | [OOF directory](../reports/experiments/20261115_e14_gpm/E14-GPM/summary/pooled_oof/) |
| Nine stopping-epoch predictions and labels | [Final experiment](../reports/experiments/20261122_e14_gpm_final/), `epoch-XX/predictions.csv` and `holdout_labels.csv` |
| Points, training losses, CV coverage and paired intervals | [Full comparison](../reports/experiments/20261122_e14_gpm_final/comparison.json) and [published table](../reports/experiments/20261122_e14_gpm_final/comparison_metrics.csv) |
| Final model identity and download | [Selected model](../reports/experiments/20261122_e14_gpm_final/selected_model.json) |
| Configurations and actual recorded environments | [Training configs](../reports/reproducibility/training_configs.json), [environments](../reports/reproducibility/environments.json) |
| GPM original executable source identity | [53 file hashes and frozen source archive](../reports/reproducibility/gpm_training_source.json) |

The OOF table retains public dataset lesion identifiers, fold membership, labels
and argmax classes. The holdout files retain the original nine probability
columns. Images, patient information, full input metadata, cluster credentials and
raw job logs are not included in this evidence package.

Training error is the online augmented-training accuracy at each fold's selected
epoch, including ISIC for configurations that use it. It is not a separate
unaugmented training-set evaluation. Epoch time is the mean of train-plus-val
seconds within each fold, then the equal-weight mean of the five folds. Run time
uses the saved start-to-finish interval. GPU slices differ across experiment
batches, so these times are not controlled throughput comparisons. Inference
latency was not measured.

## Regenerate vector result figures

With the existing analysis dependencies installed, choose an output directory:

```bash
python -B tools/plot_report_figures.py --output figures/reproduced
```

This produces PDF and SVG class-distribution, CV-comparison, GPM fold-0/five-fold
learning-curve and epoch-35 row-normalized confusion-matrix figures. It uses the
published numerical inputs; typesetting may differ from the report export.

## Restore and evaluate the released epoch-35 model

Download `epoch-35.pt` from the [model release](https://github.com/LemonadeQwQ/Machine-Vision-Project/releases/tag/gpm-epoch35-20261122).
Its SHA256 is `a50fff5e172a439bed57e608ee3bc646f08da1e53234f4196da056692e259a93`.
The checkpoint contains the trained ResNet, PanDerm, Gate, metadata and classifier
states, plus cached MONET text features. Frozen MONET vision/projection weights
are external. The original checkpoint is unchanged and retains its historical
training-path strings as provenance; supply your own paths to the replay command.
Acquire the eight official files at the fixed revision and create
the receipt expected by the existing model loader:

```bash
python -B scripts/prepare_monet_assets.py --directory pretrained_weights/monet --download
```

Omit `--download` to verify files acquired separately. Their expected hashes and
revision are in [configs/assets/monet.json](../configs/assets/monet.json).
Existing attribution and MONET licensing remain in
[stages/monet_stage/reference](../stages/monet_stage/reference/); PanDerm's source
and attribution are in [its vendor notice](../stages/panderm_stage/vendor/SOURCE.md).

Model execution uses PyTorch 2.7.1 / torchvision 0.22.1 and the exact adapter pins
in `requirements-foundation.txt`. The recorded GPU runs used Python 3.11.5,
CUDA 12.6 and H100 hardware; other packages/devices can affect numerical replay.
Restore official images and the full manifests using the next section, then run:

```bash
python -B scripts/evaluate_exploratory_checkpoint.py --checkpoint /path/to/epoch-35.pt --manifest DATA/manifests/milk_holdout.csv --data-root /path/to/DATASETS --monet-dir pretrained_weights/monet --output runs/epoch35_reproduction
```

This command performs inference and creates a new prediction/evaluation directory.
It checks the checkpoint hash and frozen manifest identity before loading the
model. It preserves `epoch=35`, `best_epoch=35`, `refit_complete=false` and the
46-epoch trajectory configuration. `src.infer` continues to require a completed
refit for its formal holdout path. `--epoch` and `--expected-sha256` allow an
explicitly identified different exploratory snapshot.

## Reconstruct training inputs from official sources

Acquire the seven official Training files listed with URLs, sizes and SHA256 in
[`configs/data/source_files.json`](../configs/data/source_files.json), preserving
its `MILK10k/` and `ISIC2019/` paths below a dataset root. The official Test data
are not part of this study. Use the existing evaluation/data dependencies and run:

```bash
python -B scripts/verify_source_files.py --data-root /path/to/DATASETS
python -B scripts/prepare_training_inventory.py --data-root /path/to/DATASETS
python -B -m src.data.deduplicate --data-root /path/to/DATASETS --output DATA/cache
python -B -m src.data.prepare --data-root /path/to/DATASETS --cache DATA/cache --output DATA/manifests
```

The inventory helper extracts the two Training ZIPs, verifies their published
hashes and image headers, and creates the two `_audit/*_Training_images.csv`
inputs previously missing from the public preparation workflow. ZIP ordering and
CSV bytes follow the original inventory implementation. The existing grouping,
label mapping, exclusions and fixed membership logic remain unchanged. The
recorded manifest hashes are in `DATA/manifests/version.json` and `cv_runs.csv`;
different reconstructed bytes must be investigated before model replay.

## Train new CV/refit runs

Training is separate from recomputing the archived report results. The 18 YAML
configurations are in `configs/experiments/`; use a new output directory per fold
and the fixed official initialization assets described in
[the model contract](e11_e13_implementation.md). For example:

```bash
python -B -m src.experiment --config configs/experiments/E14-GPM_pair_gate_panderm_monet.yaml --fold 0 --data-root /path/to/DATASETS --weights /path/to/resnet50-11ad3fa6.pth --panderm-weights /path/to/panderm.pth --monet-dir pretrained_weights/monet --output runs/E14-GPM/fold_0
```

Run folds 0–4 independently, then summarize and refit from that source version:

```bash
python -B scripts/summarize_cv.py --runs runs/E14-GPM --manifests DATA/manifests --output runs/E14-GPM/summary
python -B scripts/refit_stopgrid.py --cv-summary runs/E14-GPM/summary/cv_summary.json --output runs/GPM_stopgrid
```

The stop-grid helper follows the existing refit entry, retains epochs
1/5/10/15/20/25/30/35/46, and leaves the normal source/configuration/asset guards
in place. It requires the final epoch selected by the supplied CV summary to be
included; adjust `--epochs` explicitly for a new CV run whose median differs.

Published CV summaries identify the original training snapshots, not the current
public tree. Do not feed an archival summary into a changed source tree and
disable the fingerprint check. The release also includes the exact GPM executable
snapshot. For a run using that tree, invoke the public wrapper from outside it
with `--source-root /path/to/extracted/frozen/source` and use a CV summary produced
by that same source tree. New scripts must not be copied into the frozen tree,
because its source fingerprint includes Python files under `src/` and `scripts/`.

The released evidence reproduces the recorded numerical conclusions. New training
is a repeat of the protocol, with results depending on the stated data, software
and hardware. The publication update did not rerun training, image inference or
the test suites.
