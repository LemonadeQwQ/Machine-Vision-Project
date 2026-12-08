# Five-fold development protocol for nine-class ResNet experiments

The entry points are `src/experiment.py`, `src/cross_validate.py`, `src/infer.py`, and `scripts/summarize_cv.py`. Only the **3,968 MILK development cases** enter the five folds; the fixed **1,037-case holdout** does not participate in fold construction or formal model selection. The older protocol that merged train and validation sets and selected the last epoch is historical and is not used here; its documentation is retained internally.

## Inputs and independent training

`DATA/manifests/folds/fold_0/` through `fold_4/` contain frozen manifests generated with `StratifiedGroupKFold(5, shuffle=True, random_state=42)`. Lesion/similar-image groups do not cross training and validation boundaries, and each development case is validated exactly once per experiment. Patient IDs are unavailable, so patient-level separation cannot be claimed.

E00/E01/E02 use the same MILK cases. ISIC enters only the training side of the relevant comparisons. Each fold creates its own model, optimizer, and training-fitted statistics without inheriting another fold's checkpoint.

`src.experiment` runs one fold; `src.cross_validate` runs all five sequentially. Commands are in the [training guide](training.md). Cluster resource requests and parallel scheduling are maintained in the integrator's internal scripts. Formal training was performed on allocated Nibi GPUs; see the [compute plan](compute_plan.md).

## Selection and summarization

Each fold runs for at most 100 epochs. Strict improvement in validation Macro F1 saves the best model; ties retain the earlier epoch, and 15 epochs without improvement trigger early stopping. See [model selection](model_selection.md). Each fold saves provenance, history, best/last checkpoints, best predictions, and unified evaluation outputs. Source and manifest hashes identify the actual training inputs; later delivery commits do not replace them.

After all five folds complete, summarize from the repository root:

```bash
python scripts/summarize_cv.py --runs RESULTS_ROOT/E00 --output RESULTS_ROOT/E00/summary
```

The summarizer rejects smoke runs, missing folds, non-completed runs, mixed configurations/source/manifests, and missing or duplicate OOF predictions. It aligns IDs and the nine named class columns, recalculates fold metrics, and reports their mean and sample SD. Pooled OOF metrics are calculated separately from the combined out-of-fold probabilities. Since validation folds select epochs, these scores are development-selection estimates, not independent final-test scores.

## Completed CV and final evaluation for E00–E10

All 55 folds completed, and each configuration's OOF predictions cover the same 3,968 cases. All 110 CV checkpoints were audited. Replaying the 55 best checkpoints over their full validation folds produced a maximum absolute probability difference of 0. See the [eleven-configuration results](../reports/experiments/20261031_e10/SUMMARY.md) and [result format](results_format.md).

After CV, the group selected E10 as the primary model by five-fold mean nine-class Macro F1 and fixed E07 as the control. E10 was added after inspecting the original ten configurations, so the cross-configuration choice was not registered before training. Their median best epochs were 13 and 14. Both were independently refitted on all 3,968 MILK development cases plus 20,279 ISIC training images, with training-side statistics refitted and no validation early stopping. Both subsequently completed evaluation on the same fixed 1,037-case holdout; see the [final results](../reports/holdout/20261031_holdout_e10_e07_v1/SUMMARY.md).

E10 differs from E07 only in enabling metadata. Metadata statistics and vocabularies are fitted only on each fold's training side, then refitted on the full training side for refit; holdout inference reuses the saved encoder. Original images and case-level records were not included in that delivery.

A's final data documentation, B's E10 configuration and registration, and C's aggregate results are integrated. Candidate integration checks and manual reviews are tracked separately.
