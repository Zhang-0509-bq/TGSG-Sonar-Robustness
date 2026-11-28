# Repository layout

| Path | Purpose |
| --- | --- |
| `phase1b/` | Frozen display-domain corruption functions. |
| `phase2/` | Dataset mapping, 96×96 and 51×51 representations, ResNet18 construction and benchmark metrics. Legacy package names preserve imports and provenance. |
| `phase3/` | Six classifiers, shared augmentation, source-only statistics, training and frozen benchmark evaluation. |
| `phase3e/` | Aggregate outputs and plotting, with original gate and latency entry points retained for provenance. |
| `phase4h3b/` | Archive identity checks, shared input handling, gate control, CUDA runner, summary and synthetic tests. |
| `scripts/` | Dataset and environment verification, plan-first wrappers, read-only summary audit, Phase 4H-3A archive analysis, final TeX and Figures 1–3 export. |
| `configs/` | Fingerprinted train/evaluation protocol subsets and fixed train/validation split index extracts. |
| `results/published_summary/` | Original aggregate data and per-seed metric summaries. |
| `results/analysis/{representation,intervention}/` | Seven 4H-3A and eight 4H-3B CSVs copied byte for byte from the manuscript. |
| `results/figure_inputs/` | Aggregate data for Figures 2, 3 and S1. |
| `tests/` | Existing synthetic and read-only regression tests. |
| `docs/` | Dataset provenance, historical source versions and the paper-to-code map. |
| `data/`, `inputs/`, `runs/` | User-supplied assets and generated outputs. These paths are ignored. |


