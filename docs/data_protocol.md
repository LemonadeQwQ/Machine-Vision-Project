# Nine-class ResNet data protocol v1

## 2026-11-22 final model selection on the fixed holdout

The final delivery uses epoch 35 of the E14-GPM full-pool refit. The complete training pool contains 3,968 MILK development cases and 20,279 ISIC samples; the fixed holdout contains 1,037 MILK cases. The nine-class order and frozen membership follow the existing protocol.

After the original prespecified epoch-46 evaluation, the project first compared CV fold_3 and refit epochs 15, 28, and 46, then defined the exploratory grid of epochs 1, 5, 10, 15, 20, 25, 30, 35, and 46. Epoch 35 was selected using this holdout, so its 58.68% Macro F1 and 75.12% accuracy are reported as results after exploratory model selection. The original fixed epoch-46 formal baseline achieved 53.75% Macro F1.

Paired intervals use 10,000 case resamples with replacement, sharing the same indices across epochs in each replicate. The unit is a lesion; the source data do not provide complete identifiers suitable for patient-level grouping. See the [final results](../reports/experiments/20261122_e14_gpm_final/SUMMARY.md) for the full aggregate comparison. The initial preparation protocol and successive acceptance records are retained below.

## Sources and labels

Official sources: [downloads](https://challenge.isic-archive.com/data/), [MILK class definitions](https://challenge.isic-archive.com/landing/milk10k/), and [ISIC 2019 class definitions](https://challenge.isic-archive.com/landing/2019/).

The fixed class order is `AKIEC,BCC,BKL,DF,INF,MEL,NV,SCCKA,VASC`. MILK excludes BEN_OTH/MAL_OTH: this is the course's nine-class subtask, not the complete official eleven-class task. ISIC AK maps to the broader AKIEC category, SCC to SCCKA, and BKL/VASC to subsets of the corresponding broader target categories. Diagnostic subdivisions are not identical across sources; individual mappings, rationales, and citations are recorded in `configs/schema/label_mapping.csv`. UNK is excluded and never treated as INF. Unrecognized labels stop preparation.

The data unit is one row per MILK lesion linked to two real images, and one row per ISIC image. Known ISIC lesion IDs are used for grouping, allowing distinct photos of one lesion. Each sample_id has a source prefix, and image paths are relative to a common dataset root. The old L identifiers are not used, and mappings between original and old identifiers are not guessed.

Metadata consists only of age, sex, anatomical site, and skin tone. Diagnosis, pathological confirmation, thickness, source identity, and MONET concept scores are excluded from the metadata inputs at this stage. Age uses training-fold mean/standard-deviation encoding; categorical vocabularies are fitted on the training fold only. Unknown/missing values have separate encodings, and skin tone retains the official 0–5 coding. ISIC lacks clinical images and skin tone, so explicit masks are used rather than fabricated clinical images. The source tables lack patient IDs; grouping uses lesions and image similarity, not established patient-level separation.

## Splits and conservative duplicate handling

The original membership of `DATA/PROCESSED_DATA/train_split.csv` and `val_split.csv` is retained, first filtered to nine classes: 4,150 development cases and 1,037 holdout cases. Under the initial preparation protocol, fixed-holdout labels were not used for tuning; only image-similarity relationships were used for leakage isolation.

A 64-bit pHash (32×32 grayscale DCT) was computed for all 35,811 images in the two Training releases. Searching the minimum Hamming distance across 8 rotations/reflections at distance ≤4 produced 9,253 candidate pairs. Original-file SHA-256 hashes, MILK pairing, and known ISIC lesion IDs were combined into connected groups. These are conservative candidates, not manually confirmed duplicates. Cropping, viewpoint differences, and unknown patient relationships may remain undetected; similar but distinct cases may also be grouped together.

The protocol applies these conservative separation rules:

- The fixed holdout is unchanged. Excluding 182 development cases in its groups leaves 3,968 development cases.
- ISIC excludes 4,449 images grouped with any MILK image, then 566 images in label-conflicting groups. Among remaining byte-identical images, only the lexicographically first is retained, excluding 37. These steps are applied in this order with mutually exclusive exclusion reasons.
- The final ISIC pool contains 20,279 images. Two conflicting groups among the original 50 exact-duplicate groups are also isolated. The count of 566 includes similarity/lesion grouping and must not be described as entirely confirmed mislabeling.
- No original images are deleted. Complete exclusion tables, class counts, and input-source hashes are generated in `DATA/manifests/`; detailed similarity caches are in the ignored `DATA/cache/` directory.

Only the development set is split using `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, with fold IDs 0–4. Each fold's training and validation groups are disjoint, and OOF predictions cover every development case exactly once. All nine classes must appear in each fold, or preparation fails. ISIC does not enter validation or holdout; potential overlap with MILK is conservatively isolated globally.

## Reconstruction and versioning

Run in a CPU environment from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.data.deduplicate
.\.venv\Scripts\python.exe -m src.data.prepare
```

The first command decodes images and caches similarity information; the second generates new manifests. Inputs must match the official files in the download audit. `version.json` records file hashes. Reconstruction into an existing directory refuses to overwrite any differing result and requires a new output directory and review. Hashes must also be compared across operating systems; differences must not be silently replaced.

The public manifest exports are `class_counts.csv`, `summary.json`, and `version.json`. Full case-level input manifests, exclusion details, and `folds/` must be generated locally with the official data and audit inputs; those files are not published in the repository. Their hashes appearing in the version file is expected; do not substitute empty files. Offline CI uses synthetic inputs and does not require real images or full case-level manifests.

Official Test data are entirely separate from this training protocol. The fixed holdout inherits historical membership and is not an external blind test never used by the project. The metric is fixed-nine-class argmax Macro F1, which differs from the official MILK eleven-class task's per-class threshold scoring.

## October 29 five-fold acceptance record

The 15 folds of E00/E01/E02 completed. Frozen manifest hashes were unchanged, and each configuration's OOF predictions covered all 3,968 development cases exactly once. Lesion/similarity-group intersections were empty between training and validation and between development and holdout. ISIC entered neither core training nor fold validation. See [data_sources.md](data_sources.md) and the public aggregate [data acceptance record](../reports/data_audit/20261029_cv_acceptance.json). At that stage, the fixed holdout had not been evaluated.

## 2026-10-31 final data and experiment acceptance

The nine-class ResNet stage completed all 11 configurations E00–E10 and 55 CV folds. All experiments used the same frozen five-fold split; each configuration's OOF predictions covered all 3,968 MILK development cases exactly once.

Lesion and similarity-group intersections were empty between training and validation and between development and fixed holdout. ISIC2019 was used only on the training side of the corresponding experiments, never in fold validation or fixed holdout.

After CV, E10 was selected as the primary model and E07 as the control. Both were refitted on all 3,968 MILK development cases and 20,279 ISIC training images, giving 24,247 training records per model.

Both refit models completed evaluation on the same 1,037 fixed MILK holdout lesions. CV, refit, and holdout completion are separate stages; training metrics are not test metrics.

This records completion as of October 31, 2026. The October 29 acceptance section remains a historical record rather than the current status of all experiments.

## E11–E13 data inputs

E11 (Gate), E12 (PanDerm), and E13 (MONET) use the same frozen nine-class labels, 3,968 development cases, 1,037 fixed-holdout lesions, and five folds. They add no input manifests, rebuild no splits, and change neither the population nor completed E00–E10 results.

The 20,279 ISIC2019 images remain training-only. Missing ISIC clinical images are handled as a missing clinical branch. Metadata fitting uses training-side data only.

E13 computes concept scores at runtime with frozen MONET, using the same augmented 224×224 dermoscopic tensor as the dermoscopic branch. It does not read concept CSVs generated in earlier stages. Training, resume, and packaging share a source fingerprint covering Python files under `src/` and `scripts/`, plus PanDerm/MONET third-party source and license files.

This section defines data inputs. Aggregate results for the 15 formal E11–E13 folds and E14 combinations are in the [result summary](../reports/experiments/20261115_e11_e14_summary/SUMMARY.md). That aggregate delivery did not include case-level records.

## E14 combination-experiment data inputs

E14 includes `E14-GP` (Gate + PanDerm), `E14-GM` (Gate + MONET), `E14-PM` (PanDerm + MONET), and `E14-GPM` (all three). They share the frozen E11–E13 data without adding input manifests, rebuilding splits, or changing the populations of completed E00–E13 experiments.

- **Labels and splits:** The same nine-class order and five folds are retained (`StratifiedGroupKFold(5, shuffle=True, random_state=42)`, IDs 0–4). Each E14 configuration has five folds, validating each of the 3,968 MILK development cases out of fold exactly once.
- **Fixed holdout:** The 1,037 MILK lesions do not enter fold training, validation, tuning, or formal selection. Their lesion/similarity groups are disjoint from development groups.
- **Training-only ISIC:** The 20,279 ISIC2019 images enter training only, never fold validation or fixed holdout.
- **Refit inputs:** Refit uses all 3,968 development cases plus 20,279 ISIC training images, totaling 24,247 records. The general refit entry requires matching complete five-fold results; the fixed holdout does not enter refit training or the formal selection rule.
- **Training-fitted statistics:** Age mean/standard deviation, categorical vocabularies, and class weights use training-side data only. Each CV fold fits them on that fold's training set; refit fits them on its 24,247 training inputs. Validation and fixed holdout do not participate. Metadata dimensions may therefore differ across folds; this is expected and recorded separately.
- **Missing modalities:** ISIC lacks clinical images and skin tone. Explicit masks represent missing inputs without fabricating images. When the clinical branch is absent, its encoder is skipped and Gate scales are fixed at 1. Frozen MONET computes scores at runtime from the same augmented 224×224 tensor as the dermoscopic branch, without precomputed concept CSVs. Combining MONET with PanDerm does not introduce a separate crop or extra processor.
- **Publication scope:** Full case-level input manifests, exclusion details, original images, and `folds/` are not included. Users generate them locally from official data and audit inputs; their hashes in the version file are expected.

This section defines E14 data inputs, not experimental results. Patient IDs remain unavailable, so patient-level independence cannot be claimed; the fixed holdout is not an external blind test never previously used in the project.

## Research limitations

The source data lack usable patient IDs, preventing a claim of patient-level independence. Image-similarity candidates are not manually confirmed duplicates. The fixed holdout has historical project exposure and cannot be described as a previously unseen external blind test. Original images and full case-level input manifests are not uploaded in the public delivery.

The final aggregate data acceptance record is the [data acceptance report](../reports/data_audit/20261031_final_acceptance.json). Metadata fields and missingness rates are in the [Metadata Inventory](metadata_inventory.md).
