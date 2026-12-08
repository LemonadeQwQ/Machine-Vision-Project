# Final refits for E10 primary and E07 control

Both models completed training on 2026-10-31 and passed CPU content checks and strict loading of all four final checkpoints. They subsequently completed evaluation on the same fixed 1,037-case holdout; see the [final report](../../holdout/20261031_holdout_e10_e07_v1/SUMMARY.md).

| Model | Role | Five best CV epochs | Fixed refit epochs | Training records | Validation records | Job duration |
|---|---|---|---:|---:|---:|---|
| E10 | Primary | 9, 51, 21, 10, 13 | 13 | 24,247 | 0 | 16 min 29 s |
| E07 | Control | 48, 14, 40, 9, 14 | 14 | 24,247 | 0 | 17 min 35 s |

Each epoch count is the median of that model's five best CV epochs. Both independently initialized their models and optimizers from ImageNet V2 rather than continuing a CV checkpoint, and used all 3,968 MILK development cases plus 20,279 ISIC training images. Class weights were recalculated on the full training side. E10 also refitted its 28-dimensional metadata encoding on that side; E07 does not use metadata. Neither used validation early stopping or holdout-based epoch selection. Primary/control roles were fixed before final evaluation.

Each job used H100 MIG 1g.10gb, 4 CPUs, 24G host memory, batch size 32, 4 workers, BF16, channels_last, and TF32, with cuDNN benchmark=False and deterministic=True. Durations include data staging and saving overhead.

## Completed checkpoint checks

All four best/last files passed safe reading and strict loading, with `refit_complete=true` and epoch 13/14. Each model's best/last final parameters are identical. Frozen parameters match ImageNet initialization, layer4 has changed, and model/optimizer states are finite. Full-training-side class weights, E10 metadata, epoch records, and sampling/optimization step counts were verified. These CPU checks are recorded separately from the subsequent actual holdout inference and did not retrain the models.

E10's actual source fingerprint is `a8a74758b6f29c9c78ab838c7b3f8d7d565fdaf4674f9f90830463a8888d1e9d`; E07's is `72fd7a2d357c352eb45ca889dabed4d8cf86057112308693a19399d7bc24d19a`. These identify the original training snapshots and cannot be replaced by a later public commit's source fingerprint.

## Aggregate training diagnostics and final results

[summary.csv](summary.csv) retains completion status, epoch counts, populations, and final-epoch online training diagnostics for both models. `online_train_*` scores accumulate during training updates and are not independent test scores. This public summary records the final status as `holdout_evaluated=True`; it is not an unmodified training-time receipt.

| Model | Online training Macro F1 | Online training Accuracy | Holdout Macro F1 | Holdout Accuracy |
|---|---:|---:|---:|---:|
| E10 | 86.61% | 85.96% | 56.62% | 70.49% |
| E07 | 85.77% | 85.08% | 53.28% | 70.01% |

The public directory contains aggregate summaries only, without complete weights, internal deployment paths, case-level inputs/outputs, or full logs. The fixed holdout has historical exposure and is not an unseen external blind test. Descriptive differences do not establish statistical significance. See the [training guide](../../../docs/training.md) for reproduction interfaces and the [data protocol](../../../docs/data_protocol.md) for data limitations.
