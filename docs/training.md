# Nine-class ResNet training protocol

The [report reproduction guide](reproducibility.md) provides the complete public workflow, including original-data inventories, pinned MONET assets, stopping-epoch snapshots, and exploratory evaluation. The [model Release](https://github.com/LemonadeQwQ/Machine-Vision-Project/releases/tag/gpm-epoch35-20261122) contains the epoch-35 weights and original GPM training source; file identities are recorded in [selected_model.json](../reports/experiments/20261122_e14_gpm_final/selected_model.json).

## 2026-11-22: Final E14-GPM epoch-35 model

The final model comes from a 46-epoch refit trajectory independently initialized from official pretrained weights. It uses 24,247 training records, seed 42, batch size 32, 4 workers, and 224-pixel inputs, retaining the frozen augmentation, weighted CE, AdamW, BF16, TF32, and channels_last settings. Separate snapshots were saved at epochs 1, 5, 10, 15, 20, 25, 30, 35, and 46.

Epoch 35 was selected for final delivery, achieving 58.68% holdout Macro F1 and 75.12% accuracy; see [model selection](model_selection.md). The checkpoint retains epoch=35, best_epoch=35, refit_complete=false, and trajectory max_epochs=46. Its actual contents and independent acceptance summary jointly identify the model.

### Restore the model

The epoch-35 checkpoint contains trained ResNet, PanDerm, Gate, and classifier states. Frozen MONET visual-encoder and projection weights are loaded from pinned official assets at revision `1d1efd0b8d61bde82cde22d2e93c28d73441f29e`. Prepare dependencies matching the frozen experiment environment and supply your own asset paths.

```python
from pathlib import Path

from src.experiment import load_checkpoint
from src.metadata_features import MetadataEncoder
from src.models.factory import build_model, restore_model

checkpoint = load_checkpoint(Path("/path/to/model/epoch-35.pt"))
encoder = MetadataEncoder.from_dict(checkpoint["metadata"])
model = build_model(
    checkpoint["config"],
    encoder.output_dim,
    initialize=False,
    components=checkpoint["inputs"]["components"],
    monet_dir=Path("/path/to/pinned/monet/assets"),
)
restore_model(model, checkpoint["model"], checkpoint["config"])
model.eval()
```

Inference retains the frozen EXIF handling, RGB conversion, resizing/padding, normalization, metadata encoding, modality masks, and nine-class order. Specify the actual image root. Re-evaluation of epoch 35 on the fixed holdout uses the exploratory entry point that preserves its identity; the formal `src.infer` entry checks `refit_complete`. Complete aggregate results are in the [final summary](../reports/experiments/20261122_e14_gpm_final/SUMMARY.md).

All 55 E00–E10 folds are complete, with each OOF set covering the same 3,968 cases. E10 primary and E07 control completed 13/14-epoch refits and evaluation on the same fixed 1,037-case holdout. See the [CV summary](../reports/experiments/20261031_e10/SUMMARY.md), [refit record](../reports/refit/20261031_e10_e07_v1/README.md), and [final results](../reports/holdout/20261031_holdout_e10_e07_v1/SUMMARY.md). The following commands are reproduction entry points; completed experiments do not need to be rerun. Use new output directories when reproducing them.

## Models and experiments

| Configuration | Modality | Weighted CE | ISIC expansion | Metadata | Geometric augmentation |
|---|---|---|---|---|---|
| E00 | Dermoscopy | No | No | No | Yes |
| E01 | Clinical | No | No | No | Yes |
| E02 | Paired views | No | No | No | Yes |
| E03 | Dermoscopy | Yes | No | No | Yes |
| E04 | Dermoscopy | No | Yes | No | Yes |
| E05 | Dermoscopy | Yes | Yes | No | Yes |
| E06 | Paired views | Yes | No | No | Yes |
| E07 | Paired views | Yes | Yes | No | Yes |
| E08 | Paired views | No | No | Yes | Yes |
| E09 | Paired views | No | No | No | No |
| E10 | Paired views | Yes | Yes | Yes | Yes |

E00–E02 comprise 15 core folds, E03–E09 comprise 35 expansion folds, and E10 adds 5 later folds; all are complete. Each fold reloads the same ImageNet V2 initialization and creates an independent model, optimizer, training-fitted metadata, and class-weight statistics. The two branches do not share parameters. Their 2048-dimensional features are concatenated with availability masks and passed to a 512-unit classifier head, without a Gate, auxiliary head, or auxiliary loss. Single-view models use the same 512-unit head structure. Only layer4 and the new head are trainable; all backbone BN running statistics are fixed, while layer4 BN affine parameters remain trainable.

Images undergo EXIF correction and RGB conversion, then aspect-ratio-preserving resizing with black padding to 224×224. Training applies random horizontal/vertical flips and ±20° rotation, sharing random parameters across views; validation has no random augmentation. Rotation does not expand the canvas and may crop corner content. E09 disables these geometric augmentations. Normalization uses ImageNet RGB means and standard deviations.

AdamW uses backbone learning rate 1e-5, classifier learning rate 1e-4, weight decay 1e-4, and gradient-norm limit 5. Defaults are batch size 32, BF16, channels_last, TF32, 4 workers, and 2 prefetched batches per worker. Each fold runs for at most 100 epochs and stops after 15 epochs without improvement in validation Macro F1; ties retain the earlier epoch. Weighted experiments use training-fold `w=(1/n)/mean(1/n)` and reject zero class counts. Configurations are in `configs/experiments/`. The formal E00–E10 runs validated and froze batch size 32, 4 workers, BF16, channels_last, and TF32, using H100 MIG 1g.10gb, 4 CPUs, 24G host memory, and at most two concurrent folds. cuDNN uses `benchmark=False, deterministic=True`; prediction-reload tolerances remain `rtol=1e-4, atol=1e-5`.

E10 enables metadata on top of E07's data and loss settings without inheriting E07's checkpoint. Age, sex, site, and skin tone follow E08's encoding approach, but each fold fits age statistics and vocabularies on its own MILK training side plus ISIC; it does not copy E08's encoder. ISIC lacks clinical images and skin tone, so masks are retained. Validation always contains MILK only. See the [metadata documentation](metadata_inventory.md).

## Runtime environment and inputs

Training requires matching PyTorch/torchvision versions and `requirements-train.txt`. GPU allocation, environment deployment, and cluster scheduling are maintained in the internal execution environment. The repository provides general Python interfaces; the original E00–E10 delivery did not include images, weights, full case-level manifests, or deployment scripts. See the [data protocol](data_protocol.md) for official data preparation and version verification.

The following Bash variables are placeholders for your own paths:

```bash
PROJECT_ROOT=/path/to/Vision_Project
DATA_ROOT=/path/to/datasets
WEIGHTS="$PROJECT_ROOT/pretrained_weights/resnet50-11ad3fa6.pth"
MANIFESTS="$PROJECT_ROOT/DATA/manifests"
RUN_ROOT=/path/to/results/resnet9_new_run
cd "$PROJECT_ROOT"
```

Configurations default to `DATA/manifests` in the repository; specify the image root with `--data-root`. Pretrained weights must match `configs/schema/pretrained_weights.json`. Full case-level manifests and images must be prepared from official sources; public aggregate tables cannot replace them. Completed real-GPU smoke checks, resume checks, and checkpoint inference replays belong to the original run acceptance. Reproduction on different hardware or data requires checking those conditions; settings must not be mixed within one five-fold run.

## Independent folds and resume

Run in an environment with the required data and GPU:

```bash
python -m src.cross_validate --config configs/experiments/E10_pair_isic_weighted_metadata.yaml   --data-root "$DATA_ROOT" --weights "$WEIGHTS" --output "$RUN_ROOT/E10"
python -m src.cross_validate --config configs/experiments/E07_pair_isic_weighted.yaml   --data-root "$DATA_ROOT" --weights "$WEIGHTS" --output "$RUN_ROOT/E07"
```

Each command runs five folds sequentially. The single-fold entry is `src.experiment --config CONFIG --fold FOLD --output OUTPUT`. Add `--preflight-only` to inspect one fold's inputs. Existing results are not silently skipped; changed settings require a new run.

Resume uses the same fold, configuration, and output directory, with `--resume` continuing from the last complete epoch in `last.pt`. Mid-epoch batches cannot be resumed. Handle a stale `.running` marker only after confirming that the original job has exited. Resume validates configuration, data, and code fingerprints; loading model weights alone is not a training resume.

## Summarization, refit, and holdout

Each fold saves configuration, history, metadata, best/last checkpoints, and best validation probabilities locally. After all five folds complete:

```bash
python scripts/summarize_cv.py --runs "$RUN_ROOT/E10" --manifests "$MANIFESTS"   --output "$RUN_ROOT/E10/summary"
python scripts/summarize_cv.py --runs "$RUN_ROOT/E07" --manifests "$MANIFESTS"   --output "$RUN_ROOT/E07/summary"
python scripts/collect_results.py --runs "$RUN_ROOT" --output "$RUN_ROOT/experiment_status.csv"
```

Other missing experiments remain planned; the collector does not mark them as run simply because published scores exist. Summarization rejects missing folds, smoke runs, mixed provenance, and invalid OOF coverage, and reports the mean, sample SD, and pooled OOF separately.

A reproduced refit must use the complete `cv_summary.json` saved by that CV run, not the public `public_summary.json`:

```bash
python -m src.refit --cv-summary "$RUN_ROOT/E10/summary/cv_summary.json" --output "$RUN_ROOT/E10/refit"
python -m src.refit --cv-summary "$RUN_ROOT/E07/summary/cv_summary.json" --output "$RUN_ROOT/E07/refit"
```

Refit uses the median of the five best epochs, independently initializes model and optimizer, and recalculates class weights and metadata statistics on the complete training side, with no validation early stopping. The original E10/E07 refits completed at 13/14 epochs. At that stage, only those two configurations had actually been refitted; other medians were conditional epoch counts. GPM's later refit is documented above.

`src.refit` checks that the current source matches the CV source. Public adaptations change the fingerprint. Reusing a historical run summary requires its original frozen source and matching inputs; do not bypass checks or substitute a later delivery SHA for training provenance.

Evaluate the fixed holdout after refit completes. This example uses E10; E07 requires its own checkpoint:

```bash
python -m src.infer --checkpoint "$RUN_ROOT/E10/refit/best.pt"   --manifest "$MANIFESTS/milk_holdout.csv" --data-root "$DATA_ROOT"   --output "$RUN_ROOT/E10/refit/holdout_predictions.csv"
python -m src.evaluate --class-schema 9 --id-column sample_id   --labels "$MANIFESTS/milk_holdout.csv"   --predictions "$RUN_ROOT/E10/refit/holdout_predictions.csv"   --output-dir "$RUN_ROOT/E10/refit/holdout_evaluation"
```

Inference rejects ordinary fold checkpoints and incomplete refits, reuses training-fitted metadata, and verifies the frozen holdout hash. E10/E07 roles were fixed before holdout evaluation; scores were not used for tuning, stopping-epoch selection, or swapping primary/control roles. The [evaluation contract](evaluation.md) retains the public interface's explicit-label requirement. New case-level outputs were not part of that original aggregate delivery.


## E11–E13: Additional Model Experiments

E11, E12, and E13 are three independent extensions of E10. They use the same nine-class task, frozen data splits, ISIC training pool, metadata protocol, and class-weighted loss.

| Experiment | Configuration | Main change |
|---|---|---|
| E11 | `E11_pair_gate.yaml` | Learnable feature gate |
| E12 | `E12_pair_panderm.yaml` | PanDerm dermoscopic encoder |
| E13 | `E13_pair_monet.yaml` | Frozen MONET concept features |

E11 introduces a learnable gate with neutral initialization, preserving the original feature-fusion output at initialization.

E12 replaces the dermoscopic ResNet-50 encoder with PanDerm. The clinical ResNet-50 encoder is retained. Only the final two PanDerm blocks and final normalization are fine-tuned.

E13 retains both ResNet-50 encoders and adds four groups of MONET concept scores. The MONET model remains frozen, and its concept features are computed from the same augmented dermoscopic image used by the classifier.

These changes are evaluated independently. E14, the combined model, is not included in this delivery.

### Optional Dependencies and Weights

The optional dependencies for PanDerm and MONET are listed in `requirements-foundation.txt`.

PanDerm and MONET require separately acquired, pinned model weights. These weights are not included in the public repository.

The model adapters verify the expected third-party source and weight identities. Missing or mismatched model assets are rejected.

### Training Interface

The following commands illustrate the public training interface. Replace the data, weight, and output paths with paths from your own environment.

```bash
python -m src.cross_validate \
  --config configs/experiments/E11_pair_gate.yaml \
  --output OUTPUT_DIR/E11 \
  --data-root DATA_ROOT \
  --weights RESNET_WEIGHTS

python -m src.cross_validate \
  --config configs/experiments/E12_pair_panderm.yaml \
  --output OUTPUT_DIR/E12 \
  --data-root DATA_ROOT \
  --weights RESNET_WEIGHTS \
  --panderm-weights PANDERM_WEIGHTS

python -m src.cross_validate \
  --config configs/experiments/E13_pair_monet.yaml \
  --output OUTPUT_DIR/E13 \
  --data-root DATA_ROOT \
  --weights RESNET_WEIGHTS \
  --monet-dir MONET_MODEL_DIR
```

Each experiment uses the established five-fold protocol. Each fold starts from an independent model initialization, with no weights inherited from another fold or experiment.

### Checkpoint and Inference

The model factory supports the E11–E13 checkpoint format while retaining compatibility with existing E00–E10 checkpoints.

MONET model files may be relocated only when their identities match the checkpoint's recorded component information.

Fixed holdout inference continues to require a completed development-refit checkpoint.

### Current Status

E11–E13 implementations and configurations are integrated with the public data and evaluation interfaces. This integration does not claim GPU validation of the exact public source tree.

Aggregate E11–E14 five-fold results are included in the [result summary](../reports/experiments/20261115_e11_e14_summary/SUMMARY.md). The completed E00–E10 results and earlier refit and holdout evaluations remain unchanged.

## E14: Pairwise and Three-Component Experiments

E14 extends the existing E11-E13 model family by testing combinations of Gate, PanDerm, and MONET.

| Experiment | Gate | PanDerm | MONET |
|---|---|---|---|
| E14-GP | Yes | Yes | No |
| E14-GM | Yes | No | Yes |
| E14-PM | No | Yes | Yes |
| E14-GPM | Yes | Yes | Yes |

All four configurations use the frozen nine-class data protocol, paired-image setting, training-only ISIC extension, metadata inputs, and class-weighted loss.

The pairwise experiments and the three-component experiment have separate identities. The `singles`, `pairs`, and `triple` groups are defined in `src/experiment_registry.py`.

Each fold starts independently from the required pretrained components, without reusing weights trained by another experiment or fold.

### Model Initialization

The neutral Gate initialization preserves the corresponding ungated model's initial behaviour. The Gate is initialized after the MONET and concept-projection components when applicable.

The existing missing-clinical-image handling and frozen MONET encoder are retained.

### Cross-Validation Interface

The four configurations are located in `configs/experiments/`.

Training uses the existing `src.cross_validate` interface with the appropriate configuration, data root, and pretrained component paths.

The external PanDerm weights are provided through `--panderm-weights`, and MONET assets through `--monet-dir`. These files are not distributed in the public repository.

The frozen five-fold data splits and nine-class mean Macro-F1 evaluation protocol remain unchanged.

### General Refit Interface

After a configuration has completed formal five-fold cross-validation, the existing summarization command produces its verified `cv_summary.json`.

The general refit entry point is:

```bash
python -m src.refit \
  --cv-summary PATH_TO_COMPLETED_CV_SUMMARY.json \
  --output NEW_REFIT_OUTPUT_DIR
```

Refit requires a completed formal five-fold summary and uses the recorded configuration, source identity, pretrained components, and predetermined epoch count.

A new output directory must be used. Refit must not be started from an unrelated fold checkpoint or an earlier experiment's trained weights.

### Results and Reproducibility

Aggregate experiment results are integrated in the [result summary](../reports/experiments/20261115_e11_e14_summary/SUMMARY.md).

The public source and documentation describe the supported model configurations and interfaces. They do not claim that the public file tree is byte-for-byte identical to the historical GPU training snapshots.

Private case-level data, pretrained model weights, cluster scheduling scripts, and internal execution records are not included in this release.
