# E10/E07 final fixed-holdout results

On 2026-10-31 (America/New_York), both final refit models completed evaluation on the same fixed 1,037-case MILK holdout using H100 MIG 1g.10gb, in 52 s total. Predictions use fixed-nine-class argmax. E10's primary role and E07's control role were assigned before evaluation.

| Model | Refit epochs | Macro F1 | Accuracy | Balanced accuracy (Macro Recall) | Correct cases |
|---|---:|---:|---:|---:|---:|
| E10 (primary) | 13 | 56.62% | 70.49% | 54.64% | 731/1037 |
| E07 (control) | 14 | 53.28% | 70.01% | 53.09% | 726/1037 |

E10 exceeds E07 by 3.33 percentage points in Macro F1 and 0.48 percentage points in Accuracy, with 5 more correct cases. These are descriptive differences on the same holdout, not statistical-significance conclusions. They did not prompt retraining, configuration changes, or swapping primary/control roles.

These holdout metrics are reported separately from the approximately 86% online training F1 in the refit logs. Original five-fold CV scores are development-selection estimates (E10 mean 57.00%, E07 mean 54.70%). This evaluation did not rerun CV or training.

## Per-class F1

| Class | Holdout support | E10 F1 | E07 F1 | Difference (pp) |
|---|---:|---:|---:|---:|
| AKIEC | 61 | 27.12% | 38.46% | -11.34 |
| BCC | 504 | 83.27% | 82.70% | +0.57 |
| BKL | 109 | 43.22% | 36.11% | +7.10 |
| DF | 10 | 48.00% | 38.71% | +9.29 |
| INF | 10 | 30.77% | 26.67% | +4.10 |
| MEL | 90 | 60.24% | 56.80% | +3.44 |
| NV | 149 | 76.92% | 77.55% | -0.63 |
| SCCKA | 95 | 60.00% | 61.00% | -1.00 |
| VASC | 9 | 80.00% | 61.54% | +18.46 |

E10 has higher F1 for 6 classes and lower F1 for AKIEC, NV, and SCCKA; it does not improve every class. DF and INF each have only 10 cases, and VASC has 9, making their scores sensitive to individual predictions. The fixed holdout has historical exposure and is not an external blind test never used by the project. Patient IDs are unavailable, so patient-level separation is not claimed.

## Refit and evaluation method

E10's best CV epochs are 9, 51, 21, 10, and 13, with median 13. E07's are 48, 14, 40, 9, and 14, with median 14. Both independently initialized from ImageNet V2 and trained for those fixed lengths on 3,968 MILK development cases plus 20,279 ISIC training images, without validation early stopping or continuation from a CV checkpoint. Class weights were recalculated on the full training side; E10 metadata was also refitted using only that training side.

Content and loading checks passed for all four refit checkpoints. Final evaluation ran each model once over the holdout using its fitted metadata, without TTA, probability calibration, ensembling, or threshold adjustment. Macro averages include all fixed classes, undefined precision/recall/F1 are set to 0, and tied probabilities select the first class in the fixed order.

## Public tables, figures, and provenance

- The [overall comparison](summary.csv) contains precise scores, roles, case counts, epoch counts, and actual checkpoint SHA-256 hashes.
- The [per-class comparison](per_class_comparison.csv) retains all nine classes, including those where E10 scores lower.
- E10: [metrics](E10/evaluation/metrics.json), [per-class table](E10/evaluation/per_class_metrics.csv), [count matrix](E10/evaluation/confusion_matrix.png), and [normalized matrix](E10/evaluation/confusion_matrix_normalized.png).
- E07: [metrics](E07/evaluation/metrics.json), [per-class table](E07/evaluation/per_class_metrics.csv), [count matrix](E07/evaluation/confusion_matrix.png), and [normalized matrix](E07/evaluation/confusion_matrix_normalized.png).
- Both matrix types are also available as same-named CSV files for each model; rows are true classes and columns are predicted classes.

All 20 recovered original artifacts matched their recorded sizes and SHA-256 hashes. Complete coverage of 1,037 unique cases per model, probabilities, and saved nine-class metrics was verified. Integer counts matched exactly. The largest floating-point difference across Python recomputations was `1.1102230246251565e-16`, within the existing absolute tolerance of `1e-12`. Publication did not rerun inference.

This directory contains aggregate results only. Source paths were removed from the two public metrics JSON files; numerical values match the originals, but file hashes differ. Their source SHA values still identify the unpublished original label/probability files. Images, weights, case-level probabilities, aligned labels, full logs, and internal run configurations were not published in this delivery.

B's [public refit summary](../../refit/20261031_e10_e07_v1/README.md) is included in the integrated version.
