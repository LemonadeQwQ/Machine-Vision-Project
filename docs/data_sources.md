# Data sources for the nine-class ResNet protocol

This page records the inputs used for these experiments. Official URLs, sizes, and SHA-256 hashes are specified in [source_files.json](../configs/data/source_files.json); the nine-class mapping and rationale are in [label_mapping.csv](../configs/schema/label_mapping.csv).

| Source | Official files used | Role in these experiments |
|---|---|---|
| MILK10k Training | Input ZIP, GroundTruth, Metadata, Supplement | Nine-class lesions with paired dermoscopic/clinical images; development set and fixed holdout |
| ISIC 2019 Training | Input ZIP, GroundTruth, Metadata | Dermoscopic training images for the designated expansion experiments |

Filtering the original MILK development membership to nine classes leaves 4,150 cases. Excluding 182 cases connected to holdout similarity groups leaves **3,968** development cases. The fixed **1,037-case holdout** is unchanged. Label mapping, separation from MILK similarity groups, conflicting-group exclusion, and exact-duplicate handling leave **20,279** ISIC images. The exclusion order is documented in the [data protocol](data_protocol.md).

E00/E01/E02 use only MILK, with identical cases for the three modality comparisons. ISIC does not enter fold validation; E04/E05/E07/E10 use its training pool. Missing clinical images use masks; dermoscopic images are not copied into the clinical branch. Official Test data did not enter core training or metric calculations.

Groups are based on lesion IDs, image SHA-256 hashes, and connected components of conservative similarity candidates. Official tables lack patient IDs, so patient-level separation cannot be claimed. Candidates are not manually confirmed duplicates. Original images were not deleted. The fixed holdout inherits historical membership and is not an external blind test never used in the project.

October 29 acceptance: 50 configuration/fold input checks passed. Each of the three formal five-fold experiments produced OOF predictions for 3,968 cases, with each development case validated exactly once per experiment. Aggregate evidence is in the [data acceptance record](../reports/data_audit/20261029_cv_acceptance.json). Original images, new case-level manifests, and similarity details were not included in that delivery; users must prepare the official inputs and verify manifest hashes.

## 2026-10-31 update

All 11 configurations E00–E10 and their 55 CV folds are complete.

Every experiment validates on the frozen MILK development set of 3,968 lesions. ISIC2019 is used only on the training side of the corresponding configurations.

E10 and E07 were independently refitted on 3,968 MILK development cases plus 20,279 ISIC images, then evaluated on the same 1,037 MILK holdout lesions.

The aggregate acceptance record for this stage is [2026-10-31 data acceptance](../reports/data_audit/20261031_final_acceptance.json).
