# TGSG Sonar Robustness

**When Does Wavelet Subband Gating Help? An Empirical Study of Forward-Looking Sonar Image Classification under Synthetic Corruptions**

This repository accompanies the research manuscript named above. It studies when a fixed Sym4 wavelet input is vulnerable to synthetic corruptions, whether subband scaling helps, and whether current-image gate values matter within the same fitted TGSG model. It contains the shared experiment implementations and the aggregate evidence needed to rebuild the main figures and intervention tables. The full replay uses author-supplied, hash-pinned artifacts.

## Main findings

- At the strongest speckle-like and Gaussian corruptions, the fixed Sym4 pipeline scored below the spatially matched grayscale control in both source settings and all three training seeds.
- TGSG improved worst-condition Macro-F1 over ungated DWT in all six source-setting/seed pairs. Grayscale led mean-corruption Macro-F1 in both settings, and the size of the TGSG gain depended on the seed and the corruption.
- With each TGSG checkpoint frozen, adaptive gates outperformed the same image's clean-frozen gates across all six pairs at the strongest speckle-like level. Results under Gaussian noise were less uniform, and strong blur showed small, mixed differences.

## Repository layout

| Path | Contents |
| --- | --- |
| `phase1b/`, `phase2/`, `phase3/` | Corruptions, dataset splits, models, training, and evaluation |
| `phase4h3b/` | Adaptive, identity, and clean-frozen interventions |
| `phase3e/`, `scripts/` | Archive analysis, table and figure export, and command-line wrappers |
| `configs/`, `results/`, `tests/`, `docs/` | Fixed protocol, aggregate evidence, tests, and documentation |

See the [complete layout](docs/REPOSITORY_LAYOUT.md) and [paper-to-code map](docs/PAPER_CODE_MAP.md).

## Environment

The recorded experiment environment uses Python 3.9.24 and PyTorch 2.4.0+cu121 with torchvision 0.19.0+cu121. From the repository root on Linux, with Python 3.9 active:

```bash
git clone https://github.com/Zhang-0509-bq/TGSG-Sonar-Robustness.git
cd TGSG-Sonar-Robustness
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -B scripts/check_environment.py
```

For CPU-only development, use the PyTorch `cpu` wheel index instead of `cu121`. A CUDA device is required for the official intervention runs. The plotting code uses the dependency range declared in `requirements.txt`. The suites below also support CPU-only development. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v240)

```bash
python -B -m unittest discover -s tests -v
python -B -m unittest phase4h3b.test_phase4h3b -v
```

These suites use generated inputs and temporary checkpoints. The dependency check reports missing dependencies and GPU availability separately.

## Official data and fixed splits

Obtain the following two files from the [Marine Debris FLS Datasets fixed record](https://doi.org/10.5281/zenodo.15101686) and place them in `data/`:

```text
marine-debris-watertank-classification-96x96.hdf5
marine-debris-turntable-classification-object_classes-platform-96x96.hdf5
```

```bash
python -B scripts/verify_dataset.py --data-dir data
```

The verifier checks the provider MD5, formal SHA256, HDF5 schema and archived split indices. The shared classes are bottle, can, propeller, tire and valve. Watertank (WT) uses the provider's splits. Turntable (TT) uses the provider's training set with a fixed stratified validation subset (split seed 42) and the provider's test set. The five-class train/validation/source-test sizes are 1034/236/222 for WT and 728/184/404 for TT. The provider metadata states CC BY-NC-SA 4.0. See [dataset identity and sharing](docs/DATASET.md).

## Train and evaluate the six models

B3 is Gray96, B4 is Gray51, B5 is Fixed-DWT, B6 adds static scaling, B7 uses SE-style GAP scaling, and M1 is TGSG. The wrappers plan by default. Append `--execute` to a command to run it when authorized, using a fresh destination under `runs/`. The evaluation example assumes its training command has completed.

```bash
python -B scripts/run_training.py --data-dir data --direction wt-to-tt --model M1 --seed 11 --output-dir runs/train/wt-to-tt/M1_s11
python -B scripts/run_evaluation.py --data-dir data --direction wt-to-tt --model M1 --seed 11 --checkpoint runs/train/wt-to-tt/M1_s11/best.pt --output-dir runs/eval/wt-to-tt/M1_s11
```

Repeat for `wt-to-tt` and `tt-to-wt`, models `B3 B4 B5 B6 B7 M1`, and seeds `11 22 33`. Keep the same `runs/{train,eval}/<direction>/<model>_s<seed>/` layout for the aggregation command. The evaluator returns source clean, 15 source corruption conditions and target clean. Benchmark v2 applies five corruption types at three severities to the original 96×96 image before input representation and checkpoint normalization. Per-image corruption seeds use the fixed seed 1729 and stable identity. Training uses a separate shared augmentation plan. See [paper-to-code mapping](docs/PAPER_CODE_MAP.md) for the generating functions and the Macro-F1, MC and WC definitions.

## Official checkpoints and gate intervention (RQ3)

The authors hold the six official M1 checkpoints. Request access through the authors or an authorized review channel. There is currently no public checkpoint download. To replay the official results, obtain the two formal ZIPs and all six checkpoint triplets, including each original, unmodified `config.json` and `split_manifest.json`:

```text
inputs/archives/PHASE3D_MULTISEED_REVIEW.zip
inputs/archives/PHASE3E_FINAL_REVIEW.zip
inputs/checkpoints/train/{wt-to-tt,tt-to-wt}/M1_s{11,22,33}/
    best.pt
    config.json
    split_manifest.json
```

The historical archives and official checkpoints are supplied separately with permission. The CLI checks their exact hashes, sample correspondences and normalization. Checkpoints obtained by running the training wrapper anew are usable for the evaluation wrapper. The archive-locked intervention runner requires the official triplets. Keep original sidecar bytes intact. The index/config extracts in `configs/` document the protocol and split, while `docs/formal_run_index.json` records formal hashes.

```bash
bash phase4h3b/run_linux.sh check
bash phase4h3b/run_linux.sh smoke runs/intervention-smoke
bash phase4h3b/run_linux.sh full runs/intervention-full
bash phase4h3b/run_linux.sh summarize runs/intervention-full runs/intervention-summary runs/intervention-summary.zip
```

The smoke and full commands perform inference. The check command validates identities and loads on CPU without forward passes. The defaults use the tree above, two HDF5 files in `data/` and CUDA device 0. Set `TGSG_GPU_INDEX`, `TGSG_PHASE3D`, `TGSG_PHASE3E`, `TGSG_CHECKPOINTS`, `TGSG_WT` or `TGSG_TT` to override them. Prefer the recorded runtime and allow about 1.2 GiB for the full shared-input cache, plus run outputs. The direct interfaces are `python -B -m phase4h3b.runner --help` and `python -B -m phase4h3b.summarize --help`.

A uses the current input's gate. B uses four unit weights. C uses the same image's clean gate from the same checkpoint. All three arms share the corrupted coefficients, fitted model, preprocessing and label order. A's archived parity must pass before B and C for the corresponding run. Full output evaluates every source corruption and writes per-arm results and paired transitions. Treat run directories as private because they can contain sample identities and environment paths. Review even the aggregate return ZIP before external sharing.

## Rebuild the paper outputs

Use fresh output directories. The first four commands use only the small CSVs supplied here and perform no model runs:

```bash
python -B scripts/reproduce_tables.py
python -B scripts/build_final_tables.py --output-dir runs/paper-tables
python -B scripts/build_framework_figure.py --output-dir runs/figure1
python -B scripts/build_experiment_figures.py --output-dir runs/figures2-3
```

| Question | Reproduction entry | Paper artifacts |
| --- | --- | --- |
| RQ1 · Where is the fixed Sym4 input vulnerable? | `scripts/analyze_archives.py` derives clean-relative gaps and condition-level comparisons from archived predictions. `scripts/reproduce_tables.py` verifies the main performance table. | Tables 1–3 and S1–S2, Figure 2 |
| RQ2 · Can subband scaling mitigate that vulnerability? | `phase3e.paper` aggregates eval runs and optionally archived timings. `scripts/analyze_archives.py` reports paired differences and gate-response summaries. | Tables 3–5, Figures 2–3 |
| RQ3 · Does the current-image gate matter within the fitted model? | `phase4h3b.runner` and `phase4h3b.summarize` provide the archive-locked replay. `scripts/build_final_tables.py` accepts the resulting summary CSVs or the bundled aggregates. | Table 6 and Tables S3–S8 |

To recompute RQ1/RQ2 from the authorized formal archives, or build tables from an independently generated set of summaries:

```bash
python -B scripts/reproduce_tables.py --results inputs/archives/PHASE3D_MULTISEED_REVIEW.zip
python -B scripts/analyze_archives.py --phase3d inputs/archives/PHASE3D_MULTISEED_REVIEW.zip --phase3e inputs/archives/PHASE3E_FINAL_REVIEW.zip --output runs/representation
python -B scripts/build_final_tables.py --representation runs/representation --intervention runs/intervention-summary --output-dir runs/rebuilt-tables
```

For a fresh set of all 36 train/eval runs, aggregate with:

```bash
python -B -m phase3e.paper --results runs --output-dir runs/new-evaluation-tables
```

For the formal archive, use `--results inputs/archives/PHASE3D_MULTISEED_REVIEW.zip` and optionally `--latency-summary` pointing to the existing `phase3e_outputs/latency/latency_summary.json` member saved from the authorized Phase 3E archive. Without the timing file, it leaves latency cells unavailable. The command reads the attached measurements and performs no timing. Bundled `results/published_summary/efficiency_table.csv` already contains the paper's archived timings. Layout and aggregation sources are listed in [the artifact map](docs/PAPER_CODE_MAP.md).

## Version differences and research limits

Current multi-seed launchers `phase3/train.py`, `phase3/runtime.py` and `phase3/evaluate.py` differ from the historical seed-11 entry-point hashes. Exact historical source bodies are unavailable in the formal ZIPs. The representation, model, augmentation and corruption implementations match the recorded core hashes. In the intervention package, only input/output integration is adapted for this repository, with hashes and differences recorded in [assembly provenance](docs/assembly_provenance.json).

The release was checked with synthetic cases and read-only archive verification. The two synthetic test suites passed on Windows and Linux. These checks document code and aggregate integrity. Official replay requires the matching data, checkpoint triplets and archives. The study covers five classes on fixed image-level splits from two settings of one resource. It tests synthetic corruptions within the training augmentation support. The within-checkpoint gate replacement results describe these fitted models. Earlier official-test pilots informed the study scope, while formal checkpoints were selected on clean source validation.

No dataset pixels, weights or raw evaluation archives are distributed here. Software licensing and terms for separately held artifacts are described in [the license notice](LICENSE_DECISION_REQUIRED.md) and [dataset documentation](docs/DATASET.md).


## Git byte preservation

The root `.gitattributes` sets `* -text` to disable Git line-ending
normalization for tracked files, regardless of `core.autocrlf`. This preserves
recorded SHA256 values for research source, configurations and evidence CSVs.
Keep `phase4h3b/run_linux.sh` in LF. Editors and formatting tools should
preserve the recorded encodings and line endings of fingerprinted files.
