# Multimodal Skin Lesion Classification

CSC490 Capstone · Machine Learning for Vision · Group 8  
University of Toronto Mississauga

We evaluate nine-class skin lesion classification using dermoscopic images,
clinical photographs, and patient metadata from MILK10k. Additional ISIC 2019
dermoscopic images are used for training in selected experiments. We compare
18 configurations on the same five group-aware folds.

All 90 CV folds, refits, stopping-epoch comparisons, holdout evaluation and final
model recovery are complete. The final E14-GPM epoch-35 delivery achieves
**58.68% Macro F1 and 75.12% accuracy** with the exploratory selection described
below. [Report reproduction guide](docs/reproducibility.md) ·
[Model and frozen source release](https://github.com/LemonadeQwQ/Machine-Vision-Project/releases/tag/gpm-epoch35-20261122)

## E14-GPM architecture

![E14-GPM routes dermoscopy through PanDerm and MONET and an optional clinical photograph through ResNet-50. A gate scales the image features before the classifier combines them with concept features, metadata, and availability masks.](docs/figures/e14-gpm-architecture.svg)

The gate learns a separate scale for each image view. When a clinical photograph
is missing, the model skips the clinical encoder, uses zero clinical features,
and fixes both scales to one. Frozen MONET scores four concepts on the same
dermoscopic image, and a trained projection maps those scores to 32 features.
[Model implementation](src/models/next_stage.py) ·
[E14-GPM configuration](configs/experiments/E14-GPM_pair_gate_panderm_monet.yaml) ·
[Experiment plan](docs/experiment_plan.md)

## Results

### Development cross-validation

Mean nine-class Macro F1 and sample standard deviation across five validation folds.

| Configuration | Setting | Mean Macro F1 (%) | SD (pp) |
| --- | --- | ---: | ---: |
| E00 | Dermoscopy only | 48.07 | 4.23 |
| E01 | Clinical photograph only | 38.35 | 3.81 |
| E02 | Two-view fusion | 49.63 | 2.39 |
| E04 | Dermoscopy + ISIC training images | 53.59 | 2.58 |
| E10 | Fusion + ISIC + class weighting + metadata | 57.00 | 2.07 |
| E11 | E10 + Gate | 57.45 | 2.45 |
| E12 | E10 with PanDerm for dermoscopy | 60.53 | 2.73 |
| E13 | E10 + MONET | 55.91 | 4.73 |
| E14-GPM | E10 + Gate, PanDerm, and MONET | 61.09 | 4.35 |

E14-GPM had the highest mean. Its lead over E12 was 0.57 percentage points
using unrounded scores, and it scored higher than E12 in two of the five folds.
[E00–E10 results](reports/experiments/20261031_e10/SUMMARY.md) ·
[E11–E14 results](reports/experiments/20261115_e11_e14_summary/SUMMARY.md) ·
[Component comparison plot](reports/experiments/20261115_e11_e14_summary/comparison_macro_f1.png) ·
[All 18 configurations / 90 folds and reproduction inputs](reports/reproducibility/README.md)

Sample SD is not a confidence interval. Validation folds selected epochs, so these
are development-selection estimates. The public OOF table supports recomputing
every fold score and pooled score; pooled OOF is not the average of fold scores.

### Fixed MILK10k holdout

| Model | Epoch | Evaluation | Macro F1 (%) | Accuracy (%) |
| --- | ---: | --- | ---: | ---: |
| E07 | 14 | Planned refit | 53.28 | 70.01 |
| E10 | 13 | Planned refit | 56.62 | 70.49 |
| E14-GPM | 46 | Planned refit | 53.75 | 68.66 |
| E14-GPM | 35 | Exploratory, holdout-selected | 58.68 | 75.12 |

The planned E14-GPM refit used 46 epochs, the median of its five best CV epochs.
The delivered checkpoint at epoch 35 correctly classified 779 of 1,037 lesions.
We selected it using scores from that same holdout, so its result is exploratory
and subject to selection bias. [Selection record](docs/model_selection.md) ·
[Stopping-epoch results](reports/experiments/20261122_e14_gpm_final/SUMMARY.md) ·
[Epoch-35 per-class metrics](reports/experiments/20261122_e14_gpm_final/epoch-35/per_class_metrics.csv) ·
[Epoch-35 confusion matrix](reports/experiments/20261122_e14_gpm_final/epoch-35/confusion_matrix.csv)

The epoch-35 difference against epoch 46 is +4.93 pp Macro F1, with a paired 95%
bootstrap interval of [-0.70, 10.70] pp. It includes zero and does not remove the
bias from selecting an epoch on the holdout.

## Data and protocol

| Split or pool | Size | Use |
| --- | ---: | --- |
| MILK10k development | 3,968 lesions | Five-fold CV and final refit |
| MILK10k fixed holdout | 1,037 lesions | Internal holdout evaluation |
| ISIC 2019 training pool | 20,279 images | Training in E04, E05, E07, E10, and E11–E14 |

The holdout is an internal split of the public MILK10k training release.
We use known lesion identifiers and exact and perceptual image hashes to group
potential overlaps. We excluded 182 development lesions grouped with holdout
images and reused the same five stratified, group-aware folds with seed 42.
Usable patient identifiers were unavailable. Where enabled, metadata encoding
and class weights are fitted on each training split.

The class order is `AKIEC, BCC, BKL, DF, INF, MEL, NV, SCCKA, VASC`.
[Data protocol and label mapping](docs/data_protocol.md) ·
[Cross-validation protocol](docs/cross_validation.md)

## Reproduce the report results

The December 7, 2026 delivery publishes 90 fold records, 3,733 recorded training
and validation epochs, compact OOF labels/classes for 3,968 development cases,
and the original nine probability files for the 1,037-case stopping-epoch
comparison. Timing, parameter, environment and source-identity records accompany
them. Recompute the numerical results from the repository root:

```bash
python -B tools/reproduce_report.py
python -B scripts/paired_stopping_comparison.py
```

The first command uses the Python standard library; the second requires NumPy.
Both read saved records, print to stdout, and require no model execution or images.
The [reproduction guide](docs/reproducibility.md) also gives vector-figure commands,
original-data preparation steps and a mapping from report conclusions to evidence.
Inference latency was not measured.

## Run the offline checks

Use Python 3.13 from the repository root. On macOS or Linux, create and
activate the environment with the following commands.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Use the following commands in Windows PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the CPU wheels from the PyTorch index on Linux or Windows.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

On macOS, install the [macOS wheels](https://pytorch.org/get-started/previous-versions/#v271)
from PyPI.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1
```

Install the remaining dependencies and run the seven offline test suites.

```sh
python -m pip install -r requirements-test.txt
python -B -m unittest discover -s tests -p test_resnet_protocol.py -v
python -B -m unittest discover -s tests -p test_evaluation_schemas.py -v
python -B -m unittest discover -s tests -p test_evaluate.py -v
python -B -m unittest discover -s tests -p test_e11_e13.py -v
python -B -m unittest discover -s tests -p test_e14_pairs.py -v
python -B -m unittest discover -s tests -p test_e14_gpm.py -v
python -B -m unittest discover -s tests -p test_e14_gpm_refit.py -v
```

The checks use synthetic inputs and preserved legacy labels. See the
[CI workflow](.github/workflows/tests.yml) for the same commands.

### Evaluate saved predictions

With a local validation manifest and nine named probability columns, run
the evaluation CLI for the nine-class protocol.

```sh
python src/evaluate.py --class-schema 9 --id-column sample_id \
  --labels path/to/validation_manifest.csv \
  --predictions path/to/predictions.csv \
  --output-dir path/to/evaluation_output
```

See the [evaluation guide](docs/evaluation.md) for the CSV schema and the
[synthetic demo](reports/evaluation_demo/README.md) for an example.

## Training and checkpoint recovery

The [model release](https://github.com/LemonadeQwQ/Machine-Vision-Project/releases/tag/gpm-epoch35-20261122)
provides the original epoch-35 checkpoint and frozen GPM training source snapshot.
Its [identity record](reports/experiments/20261122_e14_gpm_final/selected_model.json)
includes SHA256 checksums and the measured holdout result. Training and image
inference additionally require official dataset images, reconstructed full
manifests, and matching pretrained assets. The [reproduction guide](docs/reproducibility.md)
provides data-inventory and pinned MONET acquisition helpers, a refit snapshot
wrapper, and the explicit exploratory checkpoint-evaluation command.

The checkpoint's `epoch=35`, `best_epoch=35`, `refit_complete=false` and
46-epoch trajectory configuration are preserved. These describe its authentic
stopping point and do not mean the project is unfinished. The formal `src/infer.py`
entry retains its completed-refit requirement; use
[`scripts/evaluate_exploratory_checkpoint.py`](scripts/evaluate_exploratory_checkpoint.py)
for the released snapshot. The checkpoint retains historical training-path strings
as provenance; the replay command accepts your local paths.

Images, full input metadata, cluster credentials and raw job logs are not part of
the evidence package. The selected minimal OOF records and holdout probabilities
are listed in the reproduction guide.

| Task | Entry point |
| --- | --- |
| Prepare data and preserve split membership | [`src/data/`](src/data/) · [Data protocol](docs/data_protocol.md) |
| Train folds and run fixed-length refits | [`src/experiment.py`](src/experiment.py) · [`src/refit.py`](src/refit.py) |
| Evaluate saved nine-class probabilities | [`src/evaluate.py`](src/evaluate.py) · [Evaluation guide](docs/evaluation.md) |
| Inspect public aggregate exports | [Results format](docs/results_format.md) · [Experiments](reports/experiments/) |
| Recompute report tables and bootstrap intervals | [`tools/reproduce_report.py`](tools/reproduce_report.py) · [`scripts/paired_stopping_comparison.py`](scripts/paired_stopping_comparison.py) |
| Regenerate vector result figures | [`tools/plot_report_figures.py`](tools/plot_report_figures.py) |
| Recover and evaluate epoch 35 | [Reproduction guide](docs/reproducibility.md) · [Model release](https://github.com/LemonadeQwQ/Machine-Vision-Project/releases/tag/gpm-epoch35-20261122) |

## Contributors

Baijun Wang, Xurui Zhang, and Chenxi Yu. See the
[contribution record](docs/contributions.md) for individual responsibilities and
integration history.
