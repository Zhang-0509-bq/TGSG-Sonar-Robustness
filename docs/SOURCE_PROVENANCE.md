# TGSG source provenance

The repository retains the experiment package layout to preserve implementation and provenance references. Paths in this document are relative to the repository root. Wrapper scripts call the original training and evaluation implementations.

| Item | Original source / object / lines | Formal call | Migrated location | Paper consistency |
| --- | --- | --- | --- | --- |
| Training entry | phase3/train.py :: train, 49-127 | python -m phase3.train | scripts/run_training.py | Consistent; unchanged research implementation |
| Evaluation entry | phase3/evaluate.py :: evaluate, 65-114 | python -m phase3.evaluate | scripts/run_evaluation.py | Consistent; unchanged research implementation |
| Data reader | phase2/data.py :: source_data, 10-50 | train.load_source | phase2/data.py | Consistent; unchanged research implementation |
| Five-class mapping | phase2/data.py :: source_data, 10-50 | source_data / benchmark.load_test | phase2/data.py | Consistent; unchanged research implementation |
| Split and seed | phase2/data.py :: source_data, 10-50 | train.load_source; TT RNG42 | phase2/data.py | Consistent; unchanged research implementation |
| 96x96 preprocessing | phase3/inputs.py :: Preprocessor, 71-91 | train/evaluate | phase3/inputs.py | Consistent; unchanged research implementation |
| Single-level Sym4 DWT | phase2/data.py :: representation, 52-61 | inputs.Preprocessor | phase2/data.py | Consistent; unchanged research implementation |
| LL/LH/HL/HH order | phase2/data.py :: representation, 52-61 | inputs.Preprocessor | phase2/data.py | Consistent; unchanged research implementation |
| Raw descriptor | phase3/inputs.py :: descriptors, 29-37 | inputs.Preprocessor | phase3/inputs.py | Consistent; unchanged research implementation |
| 16-16-4 gate / init | phase3/nets.py :: gate_mlp, 10-14 | Classifier(M1) | phase3/nets.py | Consistent; unchanged research implementation |
| Source-only moments | phase3/inputs.py :: fit_statistics, 40-59 | train.train | phase3/inputs.py | Consistent; unchanged research implementation |
| Six models | phase3/nets.py :: Classifier, 17-43 | train/evaluate | phase3/nets.py | Consistent; unchanged research implementation |
| Five augmentation types | phase3/augmentation.py :: draw, 40-46 | SourceTrainingEpoch / epoch_plan | phase3/augmentation.py | Consistent; unchanged research implementation |
| Frozen 15 conditions | phase3/evaluate.py :: conditions, 41-46 | evaluate / legacy.benchmark.SPEC | phase3/evaluate.py | Consistent; unchanged research implementation |
| Optimizer and selection | phase3/train.py :: train, 49-127 | train.train | phase3/train.py | Consistent; unchanged research implementation |
| Macro-F1 / MC / WC | phase3/evaluate.py :: evaluation_summary, 49-62 | benchmark.metrics in phase2/evaluate_baselines.py:82-96 | phase3/evaluate.py | Consistent; unchanged research implementation |
| Params / MACs / latency | phase3e/latency.py :: benchmark_latency, 60-128 | phase3/nets.py:profile; python -m phase3e.latency | phase3e/latency.py | Consistent; unchanged research implementation |

Additional exact interfaces: phase3/inputs.py:10-14 fixes band/descriptor order and shapes; phase2/models.py:5-9 constructs weights=None ResNet18 with adapted input and five outputs; phase1b/corruptions.py:9-53 supplies clipping and independent PCG64 realizations; phase2/evaluate_baselines.py:22-24 freezes v2 and :99-101 applies raw-image corruptions.

## Source identity

Eighteen files are copied verbatim. The 36 configs were checked directly: the nine unchanged core/helper files among the twelve recorded code files match all 36; current train/runtime/evaluate match the 24 seed-22/33 runs but differ in the 12 seed-11 runs. The formal ZIPs and seed-11 review ZIP contain no Python source snapshots. Current entry code is the already-audited multi-seed extension, not a recovered historical snapshot. Models, preprocessing, augmentations and corruptions are not rewritten. Historical hashes are retained per run in formal_run_index.json without private paths.

The six Phase3E files also match the local Phase3E SHA256SUMS source entries. That is a local release fingerprint check, not independent proof of an unrecorded runtime source identity. Formal archives contain no Phase3E source snapshots.

## Configuration evidence

All 36 configs agree on batch32, AdamW lr0.001/wd0.0001, cosine T_max100, max100 epochs, patience15 and clean source-validation Macro-F1 selection. Source clean statistics are fitted before augmentation. The config subset is extracted from these records; source normalization is computed at runtime by the original function. Every formal train/val index set is checked against the public minimal index extracts.

The five shared classes are bottle, can, propeller, tire, valve. WT official train/val and TT within-train split_seed42 remain independent of training seed. Sym4/symmetric returns cA,(cH,cV,cD), stacked cA,cV,cH,cD. Raw mean/mean-abs/population std/RMS feed independent source-trained descriptor moments, then Linear16-16-4/ReLU/2sigmoid with zero final layer; scales multiply standardized coefficients.

## Minimal new orchestration

_common.py pins config fingerprints and confines outputs to new runs/ directories. run_training.py and run_evaluation.py default to planning; --execute is mandatory for their actual work. They precheck data and selectors, then delegate to unchanged phase3 functions. Original direct module CLIs remain available and do not have the wrapper's confirmation switch.

verify_dataset.py adds read-only checksum/schema/index validation; it does not replace training data loading. reproduce_tables.py is an independent read-only numerical checker with 1e-12 absolute confusion-matrix F1 tolerance and 1e-9 pp table tolerance. It recomputes summaries from existing records only. It is not a replacement model/evaluator and produces no new formal results.

Strict Phase3 checkpoint loading is retained, including original config/manifest sidecars and strict state_dict. Sanitized index/config extracts are not substitutes for original checkpoint sidecars. The historical Phase2 load_model/main interfaces are copied dependencies, not the supported Phase3 evaluator.

## Scientific boundaries

No physical-reliability supervision, target-statistics fitting, benchmark-strength tuning or new hyperparameters are added. The historical entry-code mismatch and missing source snapshots limit exact historical reproduction claims. Release verification covered synthetic tests and archived results. Replaying the historical GPU runs requires the exact inputs described in the [README](../README.md). Numerical summaries are extracted formal records, not local model scores.

- phase1b/corruptions.py: d8e89dd08b406d746a9ec2943c08683614a145710cf5a98d99a9e1cb73d6c689

- phase2/data.py: 3f0cc9eac9074abf3fd4ed8c39c642ec42c07be8388c1c75e810da0e3d1e6611

- phase2/models.py: 9c296d491e32d56545601c4736585c1ce8ce6ee446a3ce9e76a0f5227b9b90f3

- phase2/evaluate_baselines.py: 6d84ff2c6465b2722645ca269a2f1b10029c6b4002b74c27485ce66c26e36c9e

- phase3/__init__.py: 78bba2c9a3d5bcabaf16064450822ad747e1fb2ee02422baf5551476baeec91f

- phase3/legacy.py: dd628a6f6572be0df88ef61b5ecebedd8268777038e1c7bf280f776588db821c

- phase3/augmentation.py: 4d52a45fee2f26b95a4e07a96f212499c853fde9f28c4a154da74689bb04ca31

- phase3/inputs.py: f3ac7c4035d769e98b2aed29b536858184723dee70b2857bb9b85c900a1f11e7

- phase3/nets.py: 61efb45d6ebbceb0fa5d28aa27a8efa55ec27fa047fe259480c92d428a25a2c5

- phase3/runtime.py: 305dafba415a93ca8556cad8ae4ce92e6d9c0ab3b3d598f5f60e67d69824e4a1

- phase3/train.py: f686da42c689d99df60371e05bba40ff6826312cf9d8962cea742d4eaeb43b9b

- phase3/evaluate.py: c54d5a0430374bf06c8b5ca12c9611916bb22f74926d7fef345012ab21a289aa

- phase3e/__init__.py: 40e1b53363bee472facebe43e9f3763fc3ec0d727a140966bfaeacb428e3138e

- phase3e/common.py: 8c96ea7c4994d47f8d5b287d5ed0548cfd393cbf97e5e704d1c896ba6a410630

- phase3e/figures.py: d01615621bc90c0d25d6a0dd27443ebbe4dda9705ce6b6d63cc36478dcaf7c48

- phase3e/gates.py: 5ee53837e0ee6a9547bf81f7698ca5680bf23fa56f31eaa8e4e6544526d8f359

- phase3e/latency.py: 1593fce0030d12cb646481d9316b026f2fed1a86fc7b2c537ccf0604d1b6acf5

- phase3e/paper.py: e46973c5603851a4f1cf5364f34598e8b51ae83246f604a569b031378c4877ab
