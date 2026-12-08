# Nine-class experiment plan

## 2026-11-22: Full refit and stopping-epoch comparison completed

The original formal 46-epoch E14-GPM refit completed with nine-class holdout Macro F1 of 53.75%. Later exploration first examined epochs 15, 28, and 46, then ran a new complete trajectory from official pretrained initialization with snapshots at epochs 1, 5, 10, 15, 20, 25, 30, 35, and 46. Every snapshot, evaluation on the same 1,037 cases, and independent verification of paired metrics passed.

The final delivery uses epoch 35, with 58.68% Macro F1, 75.12% accuracy, and 779 correct cases. Stopping-epoch selection used exploratory results on the fixed holdout. Training used 3,968 MILK development cases and 20,279 ISIC samples, with data order and all training settings aligned to the original formal refit. See the [final results](../reports/experiments/20261122_e14_gpm_final/SUMMARY.md) and [model selection](model_selection.md).

## 2026-11-16 integrated experimental plan

The A/B/C public implementation for E11–E14 was integrated, including the data protocol, models/configurations, checks/tests, and aggregate E11–E14 scores.

The following completion record concerns E00–E10: all 55 folds, audits of 110 checkpoints, and full validation-fold replays of 55 best models completed, with a maximum absolute probability difference of 0. E10 (primary) and E07 (control) completed 13- and 14-epoch refits and evaluation on the same 1,037-case holdout. See [eleven-configuration CV](../reports/experiments/20261031_e10/SUMMARY.md) and [final evaluation](../reports/holdout/20261031_holdout_e10_e07_v1/SUMMARY.md).

The November 9 public baseline integrated A's final data documentation, B's E10 configuration/registration and public refit summary, and C's results, summarization/plotting, protocol tests, and public documentation. Original commits and authors were preserved. This integration did not rerun completed training or final inference. Earlier PanDerm, MONET, and Gate pilot records are historical and are not entered as results for the new comparisons.

## Inputs and comparison population

- Classes are fixed as AKIEC, BCC, BKL, DF, INF, MEL, NV, SCCKA, VASC; mappings are in `configs/schema/label_mapping.csv`.
- MILK has 3,968 development cases and a fixed holdout of 1,037. Both sets have dermoscopic and clinical images; E00/E01/E02 compare modalities on identical cases.
- The ISIC expansion pool has 20,279 images and enters only the training side of designated experiments. ISIC lacks clinical images; paired-view experiments use availability masks and do not encode fabricated images for the missing branch.
- Development cases are divided into five lesion/similar-image group-aware folds. The 182 development cases associated with holdout similarity groups were conservatively excluded; related and conflicting ISIC groups were also isolated. Candidates are not manually confirmed duplicates, and original images were not deleted.
- Source tables lack patient IDs, so patient-level separation cannot be claimed. The fixed holdout inherits historical membership and is not an external blind test never used by the project.

## Experiment matrix

E00–E10 configurations and training entry points are integrated. This table describes the completed design; all five folds of each configuration are completed.

| ID | Configuration / question | Control and main change | Data and priority |
|---|---|---|---|
| E00 | `E00_derm.yaml`, dermoscopic ResNet-50 | Baseline: ordinary CE, no metadata, augmentation enabled | MILK; core, five folds |
| E01 | `E01_clinical.yaml`, clinical ResNet-50 | Changes only input modality relative to E00 | MILK; core, five folds |
| E02 | `E02_pair.yaml`, concatenated features from two independent ResNets | Compares paired fusion with single views; the second backbone also increases parameter count | MILK; core, five folds |
| E03 | `E03_derm_weighted.yaml` | Adds inverse-frequency weighted CE to E00 | MILK; five folds completed |
| E04 | `E04_derm_isic.yaml` | Adds only ISIC training samples to E00 | MILK + ISIC; five folds completed |
| E05 | `E05_derm_isic_weighted.yaml` | Adds ISIC to E03, or weighting to E04 | MILK + ISIC; five folds completed |
| E06 | `E06_pair_weighted.yaml` | Adds only weighted CE to E02 | MILK; five folds completed |
| E07 | `E07_pair_isic_weighted.yaml` | Adds only ISIC to E06; handles missing clinical images | MILK + ISIC; five folds completed |
| E08 | `E08_pair_metadata.yaml` | Adds only training-fold-fitted metadata to E02 | MILK; five folds completed |
| E09 | `E09_pair_aug_off.yaml` | Disables only geometric augmentation relative to E02 | MILK; five folds completed |
| E10 | `E10_pair_isic_weighted_metadata.yaml` | Adds only metadata to E07; adds both ISIC and weighting to E08 | MILK + ISIC; five folds completed |

E00–E02 account for the 15 core folds, E03–E09 for 35 expansion folds, and E10 for 5 later-added folds. E10 was added after inspecting the first ten configurations and was not preregistered. Historical directories are not stages that must be rerun sequentially.

## E11–E13: Three independent extensions, integrated publicly

Each uses E10's paired views, ISIC, weighted CE, training-fitted metadata, and augmentation as its common control, adding only the component below. The nine classes, 3,968 development cases, 1,037-case fixed holdout, 20,279 training-only ISIC images, and original five-fold membership are retained.

| ID | Configuration delivered by B | Only architectural addition relative to E10 | Public status at this delivery |
|---|---|---|---|
| E11 | `E11_pair_gate.yaml` | A neutrally initialized modality Gate on the two raw ResNet feature vectors | Implementation integrated; C's update publishes aggregate results |
| E12 | `E12_pair_panderm.yaml` | PanDerm_Base replaces the dermoscopic backbone; clinical ResNet retained | Implementation integrated; C's update publishes aggregate results |
| E13 | `E13_pair_monet.yaml` | Both ResNets retained; projected features from four frozen MONET concepts appended | Implementation integrated; C's update publishes aggregate results |

All 15 E11–E13 folds and 20 folds for the four E14 combinations completed. The E14 registry is integrated, giving the collector 18 configurations and 90 planned slots; a planned slot alone does not mean training completed. Earlier PanDerm/MONET/Gate numbers are not substitutes for these configurations. This delivery published [aggregate CV metrics](../reports/experiments/20261115_e11_e14_summary/SUMMARY.md), without case-level predictions. Full model definitions, dependencies, component fingerprints, and checks are in the [public implementation contract](e11_e13_implementation.md). E14-GP/GM/PM/GPM have separate configurations and registry identities; combinations must not reuse E11/E12/E13 identities.

Development comparisons use the unrounded mean nine-class Macro F1 across all five folds, with sample SD, pooled OOF, parameter counts, and compute cost also reported. Metadata vocabularies are fitted only on each fold's training side; dimensions may differ across folds. E10/E07's primary/control roles and completed holdout results remain historical facts. This stage did not provide E11–E13 refit/holdout results; its formal plan prohibited using holdout to tune architecture, hyperparameters, or stopping epochs.

## Fixed training and selection rules used for E00–E10

Each fold independently initializes its model from ImageNet V2 and creates a new optimizer, with seed 42. Layer4 and the new classifier head are trainable; remaining backbone parameters and all backbone BatchNorm running statistics are frozen. Inputs are 224×224 with aspect-ratio-preserving padding. Paired training views share geometric augmentation; validation has no random augmentation.

AdamW uses backbone learning rate 1e-5, head learning rate 1e-4, and weight decay 1e-4. Each fold runs for at most 100 epochs. Validation Macro F1 selects the best model, ties retain the earlier epoch, and 15 epochs without improvement trigger early stopping. Core experiments use ordinary CE. Weighted experiments calculate `(1/n_c) / mean(1/n_c)` using that fold's training samples only.

Actual training used batch size 32, 4 workers, BF16, channels_last, TF32, H100 MIG 1g.10gb, and at most two concurrent folds, with cuDNN benchmark=False and deterministic=True. These settings were checked on real Nibi inputs and frozen for the formal experiments; configurations must not be mixed midway through a five-fold run. Public settings, source/manifest/pretrained-weight hashes, and acceptance summaries are in [public_summary.json](../reports/experiments/20261031_e10/public_summary.json). B's cuDNN fix is integrated; this paragraph describes the actual training snapshot, whose provenance is not changed by public-specific adaptations.

## Metrics, CV, and formal final refit

The primary metric is fixed-nine-class Macro F1. Outputs also include Accuracy, per-class precision/recall/F1/support, and confusion matrices. Prediction CSVs align by `sample_id` and class names. Classes with zero support remain in the nine-class average.

Best epochs and metrics are reported per fold, followed by the five-fold mean, sample SD, and pooled OOF. The latter is calculated from exactly one out-of-fold prediction per development case. CV supports development selection, not independent final testing.

Under the formal protocol, refit uses the median of the five best epochs and trains on the complete development set, adding ISIC only for designated expansion experiments. The fixed holdout is evaluated after refit and is not used to tune parameters or choose epochs. Results are entered only after the relevant stage completes; synthetic smoke checks are always labeled separately. The later exploratory stopping-epoch selection is recorded at the top of this document.

## E10/E07 selection and subsequent delivery record

The group selected E10 as primary by five-fold mean nine-class Macro F1 and retained E07 as control; roles were fixed before final evaluation. Both independent refits used 24,247 training samples and recalculated class weights on the full training side. E10 also refitted its metadata encoder; holdout inference reused training-side statistics. Holdout Macro F1 was 56.62%/53.28% and Accuracy was 70.49%/70.01%. Both results were reported without further holdout tuning or role changes.

E00–E10 A/B/C code and aggregate results were integrated. At that stage, members' manual review, methods/report preparation, complete reproduction materials, release notes, and the final tag remained separate delivery responsibilities; experimental completion alone did not establish their completion. The [training guide](training.md) and [selection record](model_selection.md) were updated to reflect the recorded status.

## E14 combinations and A/B/C integration record

The four combinations enable Gate+PanDerm, Gate+MONET, PanDerm+MONET, or all three. They share the frozen data/training protocol and each completed five folds. Public dependencies and test scope are described in the [pairwise contract](e14_pairs_implementation.md) and [three-component contract](e14_gpm_implementation.md). GPM was selected from eight candidates by unrounded mean Macro F1, with a fixed 46-epoch refit. In the last saved observation for this integration stage, refit was still queued, its start was unconfirmed, and no new holdout evaluation was included. The later completion is recorded in the November 22 section above. E10/E07's roles and completed results remain historical facts.

The integration combined A's input protocol, B's models/configurations, and C's checks, tests, methods documentation, and aggregate results. Validation refers to the actual integrated candidate; automated checks do not replace team members' manual review. The abbreviated acceptance of the 35 new folds did not include reloading every formal checkpoint or replaying every validation fold; interpretation retains that limitation.
