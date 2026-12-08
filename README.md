# Multimodal Skin Lesion Classification

CSC490 Capstone · Machine Learning for Vision · Group 8  
University of Toronto Mississauga

We evaluate nine-class skin lesion classification using dermoscopic images,
clinical photographs, and patient metadata from MILK10k. Additional ISIC 2019
dermoscopic images are used for training in selected experiments. We compare
18 configurations on the same five group-aware folds.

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
[Component comparison plot](reports/experiments/20261115_e11_e14_summary/comparison_macro_f1.png)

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

The public repository provides source, configuration files, tests, and aggregate
results. Training and exact holdout reproduction require the original dataset
images, case-level manifests, and matching pretrained assets. Restoring the
delivered epoch-35 checkpoint also requires its weights and the pinned MONET
assets from project storage. Follow the [epoch-35 recovery instructions](docs/training.md).
The generic `src/infer.py` holdout entry point checks for a completed refit
(`refit_complete=true`). Epoch 35 was saved before the end of its refit
trajectory. Reproducing its reported holdout scores requires the frozen source
and archived evaluation entry point described in the report's reproducibility appendix.

| Task | Entry point |
| --- | --- |
| Prepare data and preserve split membership | [`src/data/`](src/data/) · [Data protocol](docs/data_protocol.md) |
| Train folds and run fixed-length refits | [`src/experiment.py`](src/experiment.py) · [`src/refit.py`](src/refit.py) |
| Evaluate saved nine-class probabilities | [`src/evaluate.py`](src/evaluate.py) · [Evaluation guide](docs/evaluation.md) |
| Inspect public aggregate exports | [Results format](docs/results_format.md) · [Experiments](reports/experiments/) |

## Contributors

Baijun Wang, Xurui Zhang, and Chenxi Yu. See the
[contribution record](docs/contributions.md) for individual responsibilities and
integration history.
