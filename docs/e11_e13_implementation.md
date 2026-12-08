# E11–E13 public implementation contract and C delivery

Updated: 2026-11-15. This document records the integrated A/B/C public implementation contract. A's provenance helper, B's models and training interfaces, and C's checks and documentation were combined in one candidate while preserving their original commits and authors. That delivery did not include formal E11–E13 CV scores; this was not a statement that the entire project was untrained, and historical Gate/PanDerm/MONET results were not substituted for new results. Manual review was tracked separately. Historical results are described in the [experiment plan](experiment_plan.md).

## Integrated dependencies

| Owner | File / interface | Public delivery |
|---|---|---|
| A | `training_source_files()` in `src/data/common.py`; `docs/data_protocol.md` | Source fingerprinting and data documentation supplied by A, not overwritten by C |
| B | `src/experiment_registry.py` | E00–E13 registry, single-component identities, and run-contract validation |
| B | `src/models/factory.py`, `src/models/foundation.py`, `src/models/next_stage.py` | Factory, v2 checkpoints, and Gate/PanDerm/MONET integration |
| B | `configs/experiments/E11_pair_gate.yaml`, `E12_pair_panderm.yaml`, `E13_pair_monet.yaml` in the same directory | Three independent configurations |
| B | `src/experiment.py`, `src/infer.py`, `src/cross_validate.py` | Factory integration, provenance, resume, and inference in the existing interfaces |
| B | `requirements-foundation.txt`, `docs/training.md` | Pinned foundation-model dependencies and public training documentation |
| B | `stages/panderm_stage/vendor/modeling_finetune.py`, `stages/panderm_stage/vendor/SOURCE.md` | Vendored PanDerm implementation and source record |
| B | `stages/monet_stage/reference/ATTRIBUTION.md`, `stages/monet_stage/reference/MONET_LICENSE.txt` | MONET attribution and license |

Before installing dependencies, CI checks that these new files and A's helper exist, then runs the public tests. File presence alone does not establish correct integration; the integrated candidate's test results are authoritative. Missing dependencies cause an explicit failure rather than skipping the new tests. The public evaluation interfaces still require explicit labels; `src/evaluate.py`, `src/metrics.py`, and the existing CLI regressions are preserved.

## Fixed comparisons and model definitions

The class order is `AKIEC,BCC,BKL,DF,INF,MEL,NV,SCCKA,VASC`. These experiments retain the 3,968 MILK development cases, 1,037-case fixed holdout, 20,279 training-only ISIC images, and original five-fold membership. Each starts from E10's paired images, weighted CE, ISIC, training-fitted metadata, and augmentation, enabling only one additional component:

- **E11 Gate:** Takes two raw 2,048-dimensional feature vectors and two availability masks through a 128-unit hidden layer, ReLU, and two outputs. Scales are `2 * sigmoid`. The final weights and biases are zero, giving initial scales of exactly 1. When the clinical image is missing, its encoder is skipped, its features are zero, and the dermoscopic scale is fixed at 1.
- **E12 PanDerm:** Replaces only the dermoscopic backbone with PanDerm_Base (ViT-B/16), retaining its native 768-dimensional output and the clinical ResNet's 2,048 dimensions. Only the final two transformer blocks and final norm are trainable; drop path is 0. No auxiliary classifier or projection to force equal feature dimensions is added.
- **E13 MONET:** Retains both ResNets and appends four frozen concept scores: `ulceration_crust`, `vasculature_vessels`, `erythema`, and `pigmented`. Scores pass through `Linear(4,32) → LayerNorm → GELU` before concatenation. MONET reads the same augmented 224×224 ImageNet-normalized tensor as the dermoscopic backbone, without an additional processor crop. Its visual encoder uses FP16 on CUDA and FP32 on CPU; concept scoring uses FP32, and text is encoded once. Each concept independently compares target/reference embeddings using sigmoid scores with inverse temperature `exp(4.5944)`, averaged across templates. Synonym text embeddings are averaged first; the four concepts are not softmax-normalized against each other.

Inputs preserve aspect ratio with padding, and paired views share geometric augmentation. ResNet trains layer4 while freezing the remaining backbone and BatchNorm statistics; PanDerm freezing follows the definition above. AdamW uses backbone learning rate `1e-5`, head learning rate `1e-4`, and weight decay `1e-4`, with batch size 32, 4 workers, BF16, channels_last, TF32, and seed 42. Each fold runs for at most 100 epochs and stops after 15 epochs without improvement in nine-class validation Macro F1; ties retain the earlier epoch. Weighted CE and metadata are fitted only on the training side. These are the fixed comparison settings, not evidence that this public candidate completed GPU feasibility checks or full CV.

At the time of this delivery, E14 had not yet been registered. Combinations required separate explicit configurations and identities rather than reusing E11–E13. Holdout results were not to select new architectures or tune hyperparameters; this delivery included no new refit/holdout results.

## Local assets and provenance contract

The adapters require the following asset identities; the pretrained weight files are not stored in the repository:

| Component | Fixed identity |
|---|---|
| ResNet-50 ImageNet V2 | SHA256 `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca` |
| PanDerm_Base | SHA256 `be1e0fb108b3bc58721cb5195f136c948160799438f222acf1fd142230ac1ff1` |
| MONET `chanwkim/monet` | Revision `1d1efd0b8d61bde82cde22d2e93c28d73441f29e`; model SHA256 `f5b874fff0aa8119484a75a497c997da8b4ff300a8c81c838aab893f301390af` |

The MONET directory must contain `config.json`, `merges.txt`, `model.safetensors`, `preprocessor_config.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`, and `vocab.json`. Its `download_manifest.json` records the repository, revision, and SHA256 mapping for all eight files. The adapter rejects mismatched hashes or unexpected extra files; do not rewrite an old receipt to conceal asset changes. Remote model code is not executed. Pinned dependencies include timm 0.9.16, transformers 4.46.3, tokenizers 0.20.3, huggingface-hub 0.26.2, safetensors 0.4.5, and regex 2024.11.6, as specified in B's dependency file.

The factory uses v2 checkpoints that record configuration identity, model contract, input components, and source fingerprints. E13 omits the frozen MONET visual/projection weights, so restoration still requires those external assets; saved text buffers have a separate digest check. E12 checkpoints contain the model parameters, and inference does not require the PanDerm `.pth` used for initialization. The legacy v1 model path remains available. A's provenance helper also covers the four third-party source/attribution/license files listed above. `.gitattributes` preserves their bytes and the training source bytes across platforms. Public integration may change the source fingerprint; historical summaries must not be used to bypass restore or provenance checks.

## C's checks and summarization interfaces

These commands require the data and pinned assets to be prepared in the user's environment. Paths are examples. Checks and summaries write to new output paths and must not overwrite historical records.

```bash
python scripts/check_training_ready.py --experiments E11 E12 E13 --data-root path/to/images --weights path/to/resnet50-11ad3fa6.pth --panderm-weights path/to/panderm.pth --monet-dir path/to/monet --output path/to/new_readiness.json
python scripts/collect_results.py --runs path/to/runs --output path/to/new_status.csv
python scripts/summarize_cv.py --runs path/to/runs/E11 --manifests DATA/manifests --output path/to/E11_summary
```

Without an explicit experiment selection, the readiness check still covers only E00–E10; checks for new experiments need a new report path. Static readiness does not replace forward/backward validation on the actual device. At this stage, the collector produced 70 planned E00–E13 fold slots, marked missing folds as planned, and rejected smoke runs, refits, incorrect fold paths, missing provenance, and invalid new-experiment identities. E12 and E13 must be summarized into separate directories, not combined into one five-fold set.

CV summarization requires all five folds, consistent source/configuration/component identities, and exactly one OOF prediction for each development case. Only training-fitted metadata dimensions may differ; comparison contracts are normalized while preserving each fold's actual dimension. Outputs report mean fold metrics, sample SD, pooled OOF, and the median of the five best epochs. Individual predictions, labels, weights, and complete run records were not part of this delivery.

## Offline validation and limitations at delivery

`tests/test_e11_e13.py` contains 17 synthetic-input tests covering identity rejection, E10 compatibility, Gate initialization/gradients/missing modalities, PanDerm freezing/native dimensions, MONET independent scoring/shared views/freezing, component and text tampering rejection, v2 save/load, the training-to-inference interfaces for all three configurations, E13 interruption/resume consistency, collection, and source files. Tests include randomly initialized vendored PanDerm without downloading official weights or using real cases. Private cluster launch guards are outside the public tests; no permanent skip placeholders were added.

The four integrated offline suites passed 53 tests: protocol 20, schema 4, original evaluation 12, and E11–E13 17. These check synthetic-input behavior of the public code, not GPU validation of that exact source tree. Remote CI results refer to the actual integration PR commit; team members' manual review was still pending at this delivery.
