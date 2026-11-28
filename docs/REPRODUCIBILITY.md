# Reproduction contracts

1. Research modules are byte-identical extractions; package names/layout preserve
   legacy imports and hash keys. Wrappers are new orchestration, not rewritten TGSG.
2. Training config is the common field subset checked across all 36 formal configs;
   evaluation config comes from the archived frozen spec. Wrappers validate canonical
   fingerprints and reject changes. Model/direction/seed are selected through CLI.
3. docs/formal_run_index.json retains config/manifest/source-code hashes without
   private paths. Historical seed-11 train/runtime/evaluate hashes differ from current
   entries. Exact historical source bodies were not in the formal ZIPs; a hash is
   not source recovery.
4. Clean source train fits fixed coefficient/descriptor moments. The unchanged
   SHA256/PCG64 plan selects clean with probability 0.5 or one of five corruptions
   with probability 0.1 each. Older unused corruption branches remain in the copied
   function but are not enabled by Phase 3 protocols.
5. Original new_run rejects existing directories. Wrappers also restrict outputs to
   this repository's runs/. Training/inference require --execute.
6. Published numerical records come from existing results, not a new model. MC/WC
   exclude source clean; WC precedes seed averaging; sample SD uses ddof=1.
7. Checkpoints, original sidecars, data and GPU execution are user-supplied.
   Never describe skipped tests as successful full reproduction.
8. External formal results are read without extraction/writes. Summary verification
   does not establish bitwise model reproducibility.
