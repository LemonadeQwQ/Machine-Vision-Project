# Model selection and the fixed-holdout boundary

## 2026-11-22: Final delivery uses GPM refit epoch 35

The original formal plan fixed refit at 46 epochs, the median of the five best CV epochs: 23, 19, 46, 55, and 47. Evaluation on the same 1,037-case holdout completed with 53.75% Macro F1 and 68.66% accuracy.

Exploration then proceeded in two stages. The first compared epochs 15, 28, and 46. After those results were observed, a later grid of epochs 1, 5, 10, 15, 20, 25, 30, 35, and 46 was defined. This grid used a new complete refit trajectory retaining the actual checkpoint at each requested epoch. On November 22, the project selected epoch 35 for final delivery: 58.68% Macro F1, 75.12% accuracy, and 779 / 1,037 correct cases.

The final choice used the historically exposed fixed holdout, so these are results after exploratory selection. The original prespecified epoch-46 score of 53.75% remains the formal baseline. Epoch 35 improves the point estimate by +4.93 percentage points; 10,000 paired case resamples give a comparison-specific 95% percentile interval of −0.70 to +10.70 percentage points.

Epoch 35 retains epoch=35 and refit_complete=false, with trajectory configuration max_epochs=46. The new epoch-15 and epoch-46 model tensors exactly match their historical counterparts, and their accepted predictions are reused. Per-epoch results, training losses, and CV fold coverage are in the [final aggregate results](../reports/experiments/20261122_e14_gpm_final/SUMMARY.md).

## 2026-11-15: Historical selection and refit status at that time

The eight candidates were E10, E11, E12, E13, E14-GP, E14-GM, E14-PM, and E14-GPM. The primary ranking used unrounded five-fold mean nine-class Macro F1. Only differences no greater than 1e-12 invoked the tie breakers, in order: fewer added modules, fewer trainable parameters, then lexicographic order of stable configuration IDs. There were no numerical ties. Complete aggregate tables and fold scores are in the [result summary](../reports/experiments/20261115_e11_e14_summary/SUMMARY.md).

GPM's mean was 0.6109335454042119 versus E12's 0.605254719272335, a difference of 0.5678826 percentage points. GPM won only 2/5 paired folds, so its advantage remains uncertain. CV selected both epochs and configurations, and combination search adds selection bias; statistical significance or stable superiority is not claimed. The 35 new folds underwent the user-approved abbreviated acceptance: recomputing saved predictions, checking histories, and verifying SHA256 hashes of recovered files. This did not include reloading every formal checkpoint or rerunning all validation-fold inference.

GPM's best epochs were 23, 19, 46, 55, and 47, fixing refit at their median of 46. The full training side contained 3,968 development cases plus 20,279 ISIC samples. The model was to initialize independently from official pretrained weights, refit metadata and class weights on the complete training side, and use neither a CV checkpoint nor validation/holdout early stopping. The last saved observation on 2026-11-15 was queued, with startup unconfirmed; that public delivery included no completed GPM refit or new holdout result. The previously used holdout was not a new blind test.

Public code and historical training snapshots have different source digests. Refit must use the source corresponding to its CV results; source, data, configuration, and asset checks must remain enabled. E14's A/B/C public implementation is integrated; see the [implementation contract](e14_gpm_implementation.md). The remaining sections retain the earlier E10/E07 selection and completion record.

## Earlier E10/E07 selection and completion record

The per-fold epoch-selection, early-stopping, and refit-length rules below were fixed before formal training. On 2026-10-31, the group decided to refit the best configuration. Under the project's existing primary metric, five-fold mean nine-class Macro F1, E10 was uniquely highest among eleven configurations at 57.00%, and also had the highest pooled OOF Macro F1 at 56.92%. The user then explicitly authorized **E10 as primary and E07 as control**. Both refits completed at 13/14 epochs; four final checkpoints passed local CPU content and strict-loading checks, and fixed-holdout evaluation completed and was verified. E10/E07 achieved 56.62%/53.28% Macro F1; see the [holdout summary](../reports/holdout/20261031_holdout_e10_e07_v1/SUMMARY.md). The cross-configuration choice was made after CV and was not preregistered. Training records are summarized in the [public refit record](../reports/refit/20261031_e10_e07_v1/README.md).

- Each fold independently creates a model from the same ResNet-50 ImageNet V2 weights and a new AdamW optimizer, without another fold's weights; seed is 42.
- Each fold runs for at most 100 epochs. Only a strict increase in nine-class validation Macro F1 updates `best.pt`; ties retain the earlier epoch.
- Training stops after 15 epochs without improvement; `last.pt` is saved every epoch. Resume requires the same fold, configuration, data, and source fingerprints and starts from the last complete epoch.
- Probabilities from the best epoch are used for the five-fold mean, sample SD, and pooled OOF. Since validation folds select epochs, CV estimates development-selection performance.

| Experiment | Best epochs for folds 0–4 | Refit epochs if selected |
|---|---|---:|
| E00 | 92, 10, 20, 39, 39 | 39 |
| E01 | 43, 32, 24, 49, 11 | 32 |
| E02 | 38, 27, 18, 16, 20 | 20 |
| E03 | 58, 31, 31, 17, 36 | 31 |
| E04 | 23, 34, 12, 14, 33 | 23 |
| E05 | 16, 34, 24, 42, 14 | 24 |
| E06 | 15, 13, 7, 14, 21 | 14 |
| E07 (control, refit completed) | 48, 14, 40, 9, 14 | 14 |
| E08 | 27, 16, 32, 16, 10 | 16 |
| E09 | 12, 11, 33, 15, 53 | 15 |
| E10 (primary, refit completed) | 9, 51, 21, 10, 13 | 13 |

All 15 core folds completed on October 29. E00 fold 0 reached 100 epochs; the other 14 stopped early. Checkpoints, histories, and stopping boundaries were verified. Replaying all 15 best models on their original validation folds reproduced the saved probabilities.

Under the formal rule, refit independently initializes and trains on the complete development set for the median of the five best epochs, adding ISIC only for designated expansion experiments. Fixed-holdout inference is allowed only after refit completes; holdout is not used to tune parameters or choose epochs.

The table lists epoch counts calculated under that rule. E10 primary and E07 control refits are complete, and **fixed-holdout evaluation is complete with both results fully reported**. Both used 3,968 MILK development cases plus 20,279 ISIC training samples, initialized from ImageNet V2 and recomputed class weights on the full training side; E10 also refitted metadata statistics. `src/infer.py` rejects ordinary fold checkpoints and incomplete refit checkpoints for fixed-holdout prediction. For these two models, holdout was not used for early stopping, epoch selection, hyperparameter tuning, or swapping the recorded primary/control roles.

All 35 E03–E09 folds completed with early stopping on October 30. All 70 checkpoints and 35 full validation-fold inference replays passed, with maximum absolute probability difference 0. See the [eleven-configuration summary](../reports/experiments/20261031_e10/SUMMARY.md) and [data protocol](data_protocol.md).

All five E10 folds also stopped early on October 31. Ten checkpoints and five full validation-fold replays passed, with maximum absolute probability difference 0. Each refit used frozen source matching its CV provenance; the complete public-tree fingerprint cannot replace the historical training fingerprint. A CV advantage neither establishes statistical significance nor guarantees better holdout performance. The fixed holdout has historical exposure and is not an external blind test never previously used by the project.
