# Final-report evidence

Start with [the reproduction guide](../../docs/reproducibility.md).

`cv_runs.csv` records all 90 completed formal folds, best epochs, elapsed run
times, GPUs, available recorded parameter counts and original run/history/source
hashes. `cv_history.csv` contains the 3,733 recorded epochs and the train/validation
loss, accuracy, Macro F1, macro precision/recall and elapsed seconds for each.
Values are copied at full precision from the existing run records.

`oof_predictions.csv` contains 3,968 development lesions, their fixed fold and
label, and the argmax prediction from the selected checkpoint of each of the
18 configurations. Argmax ties use the first class in the documented class order.
The compact table is sufficient to recompute every fold/pooled OOF classification
metric; it does not retain all per-fold probability vectors.

`parameter_counts.csv` uses metadata dimension 28 where relevant. E11–E14 also
have matching parameter counts in the original run records. The counting formulas
are in `tools/reproduce_report.py` and include frozen MONET vision/projection
parameters but exclude cached text-feature buffers.

`gpm_refit_history.csv` is the single 46-epoch full-pool trajectory's online
training history. `training_configs.json` preserves numerical/architectural
configuration values while omitting machine-specific resource paths.
`environments.json` preserves recorded software, CUDA and GPU information.

`gpm_training_source.json` identifies the exact 53 executable/attribution files
used by GPM, their combined fingerprint and the downloadable frozen source
archive. The archive is an original snapshot; the portable reproduction helpers
in the current repository are documented separately.

Nine stopping-epoch probability CSVs, their minimal labels, hashes and the
selected-model index are in the [final experiment directory](../experiments/20261122_e14_gpm_final/).
