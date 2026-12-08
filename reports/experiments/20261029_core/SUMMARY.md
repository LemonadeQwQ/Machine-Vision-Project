# 2026-10-29 core ResNet five-fold results

E00, E01, and E02 each completed five folds. All three use the same 3,968 MILK development cases, frozen folds, and ImageNet V2 initialization, with independent training per fold. At this stage, the fixed holdout had not been evaluated, and ISIC did not enter core training.

| Experiment | Input | Five-fold Macro F1 mean ± sample SD | Pooled OOF Macro F1 | Prescribed refit epochs |
|---|---|---:|---:|---:|
| E00 | Dermoscopy | 48.07% ± 4.23 pp | 48.81% | 39 |
| E01 | Clinical photographs | 38.35% ± 3.81 pp | 39.23% | 32 |
| E02 | Simple dermoscopic + clinical fusion | 49.63% ± 2.39 pp | 49.93% | 20 |

Full-precision values are in [summary_metrics.csv](summary_metrics.csv), fold epochs and metrics in [fold_metrics.csv](fold_metrics.csv), and settings/source hashes in [public_summary.json](public_summary.json).

![Five-fold means, sample SDs, and pooled OOF scores](summary_comparison.png)

E02's mean is approximately 1.56 percentage points above E00's; E01 is lower. This is a descriptive comparison under this protocol, without a significance test. Validation folds selected best epochs, so these are development-selection estimates, not final holdout results.

Each fold ran for at most 100 epochs, saving the best model on strict validation Macro F1 improvement, retaining the earlier epoch on ties, and using patience 15. E00 fold 0 reached 100 epochs; the other 14 folds stopped early. Each OOF set covers every development case exactly once.

Runs used H100 MIG 1g.10gb, batch size 32, 4 workers, and at most two concurrent folds. The interval from the first fold's start to completed summaries was **51 min 44 s**, including scheduling gaps and summarization. The 15 tasks consumed **1 h 29 min 35 s** of cumulative slice time. These are measured durations for this run, not guarantees for later runs.

Final acceptance checked 30 checkpoints and replayed the 15 best models over their validation folds. The maximum absolute probability difference was 0 under the unchanged `rtol=1e-4, atol=1e-5` check. Training used `c8796f8` plus the cuDNN adjustment; the JSON source fingerprint identifies the actual source, and later delivery commits do not replace it.

At this October 29 snapshot, E03–E09, refit, and holdout had not yet run. The table's refit epoch counts are the predefined medians of the five best epochs, not evidence of completed refit. Patient IDs are unavailable, so patient-level separation cannot be claimed. The fixed holdout is not an external blind test never used in the project's history.
