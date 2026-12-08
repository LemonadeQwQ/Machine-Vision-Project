# Formal experiment results and publication scope

All 18 configurations and 90 formal folds are completed, with each configuration's OOF predictions covering exactly 3,968 cases. E10/E07 and E14-GPM refits, fixed-holdout evaluations, and the GPM stopping-epoch comparison are complete. The final delivery is GPM epoch 35, selected through exploratory holdout comparisons; the formal epoch-46 result is retained. Here, completed refers to accepted experiments. A/B/C integration checks and team members' manual reviews are tracked separately.

The 2026-12-07 reproduction delivery adds all 90 fold histories, minimal OOF labels/predicted classes, original probability CSVs for nine stopping epochs, and a model Release. The full inventory and commands are in the [report reproduction guide](reproducibility.md). The E00–E10 entries below retain their historical scope.

## Public result entry points

| Path | Contents |
|---|---|
| `reports/experiments/experiment_status.csv` | 55 formal run-status rows; the collector does not fabricate completed runs for missing outputs |
| `reports/experiments/20261031_e10/summary_metrics.csv` | Five-fold means, sample SDs, pooled OOF scores, and conditional refit epochs for all eleven configurations |
| `fold_metrics.csv` in the same directory | Actual epochs, stopping reasons, training/validation counts, and metrics for 55 folds |
| `public_summary.json`, `SUMMARY.md`, `cv_comparison.png` in the same directory | E00–E10 aggregate documentation, training-source fingerprints, and comparison plot |
| `e10_vs_e07_folds.csv`, `e10_vs_e07_per_class.csv` in the same directory | Fold-level and per-class pooled OOF comparisons |
| `reports/experiments/20261030_expansion/E03/summary/pooled_oof/` through `E09` | Per-class tables and raw/normalized confusion matrices in CSV/PNG for each configuration |
| `reports/experiments/20261031_e10/E10/summary/pooled_oof/` | Equivalent aggregate tables and figures for E10 |
| `reports/holdout/20261031_holdout_e10_e07_v1/` | Final overall/per-class metrics and confusion matrices for both models; aggregate content only |

The [October 29 core results](../reports/experiments/20261029_core/SUMMARY.md) preserve the original historical snapshot. The eleven-configuration table already includes E00–E09; appending the older ten-configuration table would duplicate entries. Statements that holdout evaluation had not yet occurred describe those earlier snapshots. Current status is documented in the [complete CV reproduction materials](../reports/reproducibility/README.md) and [final GPM evaluation](../reports/experiments/20261122_e14_gpm_final/SUMMARY.md).

## Metric interpretation

Scores are stored on a 0–1 scale and multiplied by 100 for percentage display. Macro F1 always averages all nine classes, including classes with zero support. Argmax ties select the first class in the fixed class order. Sample SD is not a confidence interval, and pooled OOF is not the average of fold scores. CV validation folds select epochs, so CV scores are development-selection estimates; online training diagnostics are not final-test scores. E10/E07/E14-GPM were actually refitted; the prescribed epoch counts for other configurations do not imply that they were trained in refit mode.

## Complete local run artifacts

| Artifact | Purpose and publication treatment |
|---|---|
| `run.json`, `config.json`, `history.json`, `metadata.json` | Complete configuration, input, environment, and training records are retained internally |
| `best.pt`, `last.pt` | Not published in bulk; the final epoch-35 checkpoint is a model Release attachment |
| `predictions.csv`, `predictions_aligned.csv`, `oof_predictions.csv` | Only the minimal OOF table, holdout labels, and nine original probability files listed in the guide are published; other run artifacts are not published in bulk |
| `summary/cv_summary.json` | The original complete five-fold summary remains internal; public exports extract the permitted aggregate fields |
| `evaluation/metrics.json` | Final-holdout aggregate exports remove source paths while retaining values, policies, and source hashes |
| `per_class_metrics.csv`, `confusion_matrix*.csv/png` | Aggregate results suitable for publication |

`public_summary.json` is an export of the recorded status, not an unmodified training-time snapshot. Metrics JSON with source paths removed has different bytes from the original JSON; its source hashes still identify the internally retained inputs. Source fingerprints belong to the actual training snapshots and cannot be replaced by a later public commit's fingerprint.

Collecting and summarizing real runs requires local manifests and case-level artifacts. Aggregate tables and plots alone cannot regenerate case-level probabilities or establish that an independent, complete reproduction has been performed. Manual review and candidate integration checks are tracked separately.
