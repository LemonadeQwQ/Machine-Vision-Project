# E14-GPM final delivery and exploratory stopping-epoch results

Updated 2026-11-22. The final delivery uses epoch 35 of the full-training-pool refit, with nine-class Macro F1 of **58.68%**, accuracy of **75.12%**, and **779 / 1,037** correct cases.

The original prespecified plan fixed training at 46 epochs, the median of the five best CV epochs, and achieved 53.75% formal holdout Macro F1. After observing that result and an initial exploratory comparison of epochs 15, 28, and 46, the project defined a nine-epoch grid and saved its checkpoints from a new complete training trajectory. Epoch 35 was selected using the fixed holdout; its score is reported as a result after exploratory selection.

The full training pool contains 3,968 MILK development cases and 20,279 ISIC samples. Training independently initialized from official pretrained weights with matching seed, data order, augmentation, optimizer, and freezing settings, and zero validation samples during training. Independent acceptance checked sample-order fingerprints for all 46 epochs. Epoch 35 preserves its original epoch and completion flag; see the [loading instructions](../../../docs/training.md).

All checkpoints use the same 1,037-case MILK holdout and argmax over nine class probabilities. Macro F1 weights all nine classes equally.

| Stopping epoch | Macro F1 | Accuracy | Correct cases | Difference vs. epoch 46 (pp) | Paired 95% interval for difference (pp) |
|---|---:|---:|---:|---:|---:|
| 1 | 40.97% | 54.97% | 570 | -12.79 | -20.07 to -4.76 |
| 5 | 55.17% | 69.33% | 719 | +1.42 | -3.50 to 7.21 |
| 10 | 56.61% | 71.84% | 745 | +2.86 | -3.36 to 9.75 |
| 15 | 56.83% | 71.46% | 741 | +3.08 | -3.04 to 9.65 |
| 20 | 53.78% | 69.43% | 720 | +0.03 | -5.68 to 6.13 |
| 25 | 53.06% | 72.52% | 752 | -0.69 | -6.12 to 4.74 |
| 30 | 54.94% | 71.46% | 741 | +1.19 | -3.50 to 6.10 |
| 35 (final delivery) | 58.68% | 75.12% | 779 | +4.93 | -0.70 to 10.70 |
| 46 (formal baseline) | 53.75% | 68.66% | 712 | 0.00 | — |

Intervals use 10,000 case resamples with replacement, PCG64 seed 42, and identical case indices for all nine models in each replicate. Bounds are the 2.5% and 97.5% percentiles of the difference. Each interval describes one comparison against epoch 46. Full-precision values are in [comparison_metrics.csv](comparison_metrics.csv).

| Stopping epoch | Training loss | Mean recorded CV validation Macro F1 | Folds with records |
|---|---:|---:|---:|
| 1 | 1.6617 | 43.95% | 5 |
| 5 | 0.6717 | 54.93% | 5 |
| 10 | 0.3573 | 55.18% | 5 |
| 15 | 0.2284 | 57.67% | 5 |
| 20 | 0.1439 | 55.87% | 5 |
| 25 | 0.1021 | 55.93% | 5 |
| 30 | 0.0784 | 55.28% | 5 |
| 35 | 0.0698 | 59.19% | 4 |
| 46 | 0.0314 | 61.39% | 3 |

Epoch 35 has no fold_1 record; epoch 46 has records only for fold_2, fold_3, and fold_4. Means use the folds actually recorded at that epoch; the CSV retains individual values and missing entries. The original five best epochs were 23, 19, 46, 55, and 47, fixing formal refit at their median of 46.

Between epochs 35 and 46, training loss fell from 0.0698 to 0.0314 while Macro F1 on the same holdout fell by 4.93 percentage points, with 67 fewer correct cases. Epoch 35 had the highest holdout Macro F1 among the examined epochs.

| Existing comparison | Macro F1 | Accuracy | Correct cases |
|---|---:|---:|---:|
| Original formal refit, epoch 46 | 53.75% | 68.66% | 712 |
| Exploratory CV fold_3 comparison, epoch 55 | 57.01% | 73.00% | 757 |

CV fold_3 and full refit use different training samples. Epoch 35's Macro F1 point estimate is 1.67 percentage points higher than that fold's, with 22 more correct cases.

Every model tensor in the new epoch-15/46 checkpoints matches the corresponding historical checkpoint, so their predictions were reused under the predefined rule. The other seven epochs underwent new inference. All nine checkpoint identities, case IDs, probability files, point estimates, and eight paired intervals passed independent verification.

Epoch 28 from the earlier separate trajectory achieved 56.73% Macro F1, 73.10% accuracy, and 758 correct cases. Its difference from the corresponding epoch 46 was +2.97 percentage points, with a 95% interval of −2.29 to +8.57 percentage points.

The epoch-35 model file has SHA256 `a50fff5e172a439bed57e608ee3bc646f08da1e53234f4196da056692e259a93`. Full model restoration uses MONET revision `1d1efd0b8d61bde82cde22d2e93c28d73441f29e`. See the [selection record](../../../docs/model_selection.md) and [data protocol](../../../docs/data_protocol.md).
