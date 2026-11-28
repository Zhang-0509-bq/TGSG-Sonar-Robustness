# Paper to code and evidence map

Manuscript baseline is `TGSG_FINAL_REVIEW_RESOLUTION.zip`. Its fingerprint and the inherited and adapted source fingerprints are in `assembly_provenance.json`.

| Manuscript location | Implementation and validation | Rebuild path |
| --- | --- | --- |
| §3, Figure 1 | `phase2/data.py:representation` and `phase3/inputs.py` implement Sym4/symmetric and two separate source fits. `phase3/nets.py:Classifier` implements the gates and ResNet18 interface. | `scripts/build_framework_figure.py` draws the framework without data or model runs. |
| §4.1–4.2, Tables 1–2 | `phase2/data.py:source_data`, split indices, `phase1b/corruptions.py:corrupt`, `phase2/evaluate_baselines.py:SPEC`, `phase3/augmentation.py:RANGES`. Training selection in `phase3/train.py`. | `scripts/verify_dataset.py`, `configs/{splits,evaluation,training}/`, and `scripts/run_{training,evaluation}.py`. |
| §4.3–4.4, Tables 3–4, Fig. 2 | Per-seed Macro-F1 comes from confusion matrices. MC is the mean of 15 non-clean scores. WC is the minimum per condition set and seed, computed before averaging across seeds. SD is the sample SD. Seed-matched increments preserve both direction and seed. | `scripts/reproduce_tables.py`, `phase3e.paper`, and `scripts/build_experiment_figures.py` using `results/figure_inputs/corruption_conditions.csv`. |
| §4.3–4.4, Tables S1–S2 | Gap and paired deltas come from existing source clean and corruption results. Analysis includes seed scopes and negative cases. | `scripts/analyze_archives.py` verifies and recomputes the representation CSVs, with `scripts/build_final_tables.py` exporting TeX. |
| §4.4, Table 5 | `phase3/nets.py:profile` and `phase3e/latency.py` define MAC conventions and timing boundaries. Timing values are from the stored Phase 3E GPU run. | `phase3e.paper --latency-summary …` uses archived timings. See also the bundled efficiency table CSV. |
| §3.6, §4.5, Table 6 and S3–S8 | `phase4h3b/runner.py` and `phase4h3b/intervention.py` use adaptive, identity and clean-frozen gates on the same source inputs. `phase4h3b/summarize.py` computes condition-, seed- and family-level metrics, including A−C and the auxiliary contrasts. The WT seed 11 absolute values in the text come from `condition_metrics_by_seed.csv`. | Replay from authorized official artifacts or build the exact TeX fragments with `scripts/build_final_tables.py` and the bundled aggregates. |
| §4.5, Figure 3 | `phase3e/gates.py` collects LL/LH/HL/HH values. Phase 4H-3A analysis uses archived per-image gates with sample identity checks. | `scripts/build_experiment_figures.py` reads `results/figure_inputs/gate_summary.csv`. |
| §4.6, Figure S1 | Aggregate target-clean M1 confusion counts by direction and seed. | `results/figure_inputs/target_clean_m1_counts.csv` provides the inputs for row normalization within each seed then equal-weight seed averaging. |

The manuscript's formatted legacy protocol and Table 3–5 layouts are part of the LaTeX submission. The candidate regenerates their evidence and retains the published numerical summaries. It regenerates the new Table 6 and S1–S8 TeX fragments.

