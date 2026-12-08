# Compute resources and completion records for the formal experiments

The 55 CV folds for E00–E10, the E10/E07 refits, and their fixed-holdout evaluations are complete. The formal setup used H100 MIG 1g.10gb, 4 CPUs, 24G host memory, batch size 32, 4 workers, BF16, channels_last, TF32, and cuDNN `benchmark=False, deterministic=True`, with at most two CV folds running concurrently. These resources are GPU slices, not full H100 GPUs; this setup is not claimed to be optimal under all conditions.

| Stage | Completed scope | Recorded time / resources |
|---|---|---|
| Core E00–E02 | 15 folds and three summaries | October 29: approximately 51 min 44 s of wall-clock time; 2-hour limit per fold |
| Expansion E03–E09 | 35 folds, seven summaries and audits | October 30, 00:07:00–07:37:05; 4-hour limit per fold |
| E10 | 5 folds, 10 checkpoints, and 5 full validation-fold inference replays | Accepted on October 31; still at most two concurrent folds |
| E10 refit | Fixed 13 epochs, 24,247 training records | 16 min 29 s; 2-hour limit |
| E07 refit | Fixed 14 epochs, 24,247 training records | 17 min 35 s; 2-hour limit |
| Two-model holdout | One inference pass per model on the same 1,037 cases | Sequential execution in one GPU job; 52 s total |

Dates and times use America/New_York. Wall-clock intervals and job durations include data staging, checkpoint saving, and other output writes; they are not pure GPU compute time. The expansion retained the frozen core settings without repeating the 10/20 GB comparison. Formal results: [CV](../reports/experiments/20261031_e10/SUMMARY.md), [refit](../reports/refit/20261031_e10_e07_v1/README.md), and [holdout](../reports/holdout/20261031_holdout_e10_e07_v1/SUMMARY.md).

## October 29 core compute record (historical)

All 15 core folds completed on October 29 using resources fixed from measurements before training. The first fold started at 12:31:28, the last training run ended at 13:22:38, and the three summaries finished at 13:23:12 (America/New_York): 51 min 44 s overall and 1 h 29 min 35 s of cumulative training-slice time. The measurements and budget below are retained as historical records; throughput measurements are not CV scores.

### Measurements and resource selection

Five real-data smoke configurations passed on H100 MIG 1g.10gb, including stop/resume, strict prediction reload checks, and inference over all 795 validation cases for each configuration. The three core configurations were then measured for two full epochs each. An H100 MIG 2g.20gb comparison used the same settings; both checks completed successfully.

Measurements used fold 0: 3,173 training cases and 795 validation cases, batch size 32, 4 workers, 4 CPU threads, BF16, TF32, and channels_last. The table reports training-plus-validation time for the second epoch; the first includes initialization effects. Times exclude checkpoints, plots, final output writes, queueing, and startup.

| Experiment | 10 GB: s/epoch | 20 GB: s/epoch | 10 GB: training cases/s | 10 GB: peak allocated / reserved GiB |
|---|---:|---:|---:|---:|
| E00 dermoscopy | 5.50 | 5.01 | 704 | 0.534 / 0.625 |
| E01 clinical | 5.29 | 4.86 | 728 | 0.536 / 0.605 |
| E02 paired views | 9.22 | 8.15 | 422 | 0.844 / 1.025 |

Memory figures are PyTorch statistics and do not include all CUDA context overhead. The 10 GB slice exposed 9.75 GiB; no smoke check or full-fold measurement ran out of memory. The 20 GB slice reduced second-epoch time by only about 8%–12%, so this stage used the smaller, fully validated **H100 MIG 1g.10gb**. A full H100 was neither measured nor claimed to be faster.

### Formal resources and frozen settings

- Each fold requested one 10 GB H100 MIG slice, 4 CPUs, 24G host memory, and a 2-hour time limit; at most two folds ran concurrently.
- Batch size 32, 4 workers, prefetch 2, 4 CPU threads, BF16, TF32, and channels_last retained their original settings.
- `cuDNN benchmark=False, deterministic=True`. The initial E08 smoke check exceeded the original cross-process probability tolerance. After convolution algorithm selection was adjusted, 107 CPU tests, 3 initialization checks, and all five GPU smoke configurations passed. The tolerance remained `rtol=1e-4, atol=1e-5`; this does not establish bitwise equality across devices or all GPU operations.
- Base commit: `c8796f8146b17355fa58e6ee03d6892eff9bb547`; actual src/scripts fingerprint: `72fd7a2d357c352eb45ca889dabed4d8cf86057112308693a19399d7bc24d19a`. The cuDNN change was uncommitted when training began and was preserved in the later delivery. B's `ccc10bd` integrated the fix into the public repository. The training fingerprint identifies the original execution snapshot and cannot be replaced by a later public commit or the complete public-tree fingerprint.
- Manifest-version SHA-256: `0ee819e4fcc825834f2c99b906ac3c3f4effe7211280d544fd85ed72382a141c`. ImageNet V2 weight SHA-256: `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`.

The authoritative weight hashes are in `configs/schema/pretrained_weights.json` and the recorded run inputs.

Each fold starts independently from ImageNet initialization and runs for at most 100 epochs. A strict improvement in validation Macro F1 saves the best model; ties retain the earlier epoch, and training stops after 15 epochs without improvement. The five-fold mean, sample SD, and pooled OOF score are reported separately. Final refit uses the median of the five best epochs. The October 29 core queue did not include refit or holdout; their later completion is recorded above.

### Queue and time budget

E00 ran first with at most two concurrent folds. After all E00 folds succeeded, E01/E02 also ran with at most two concurrent folds; this did not create four-way concurrency. CPU summarization depended on successful completion of all training and accepted only complete formal five-fold results. Cluster deployment and submission scripts are maintained internally by the integrator; public Python entry points are in the [training guide](training.md).

At the measured second-epoch rate, 100 epochs per fold would require about 9–16 min of training plus validation per fold, or approximately 2.8 slice-hours across 15 folds. Allowing for two-fold concurrency, E00 priority, and checkpoint overhead, the pre-training budget was roughly 2–4 hours after startup, excluding queue time. Actual first-epoch duration was to refine that estimate; it was not a completion guarantee. The 2-hour limit per fold provided additional margin.

Slurm jobs run independently of PuTTY. The program saves `last.pt` every epoch and `best.pt` on strict improvement, and handles early stopping itself. Node failure or timeout does not automatically resubmit a job. After checking its state, resume from the last complete epoch using the same code, manifests, and configuration. Failed prerequisite arrays block dependent tasks; that waiting state is not completion.

Raw measurements, job records, and patches remain in the internal project. Public settings, source hashes, and acceptance results are in [public_summary.json](../reports/experiments/20261029_core/public_summary.json); formal results are in the [core summary](../reports/experiments/20261029_core/SUMMARY.md).

In the actual runs, 14 folds stopped early and one reached 100 epochs. Internal scheduler defaults were subsequently aligned with the measured 4 CPUs / 24G / 2-hour allocation; the original formal runs used the same resources through submission arguments.
