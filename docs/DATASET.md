# Dataset identity and sharing

Provider: https://doi.org/10.5281/zenodo.15101686 (fixed record);
concept DOI: 10.5281/zenodo.15101685. The record credits Matias Valdenegro, Bilal Wehbe and Yvan Petillot for Marine Debris FLS Datasets. The provider lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
No third-party pixels are distributed here. Public links do not grant
arbitrary redistribution or software relicensing.

Expected filenames, official MD5 and formal manifest SHA256 are encoded in
scripts/_common.py. Both independent checks must match. Selected source
train/validation/test counts are WT 1034/236/222 and TT 728/184/404.
Target clean uses the other setting's official test.
TT split seed 42 is independent of training seed.

configs/splits/ contains minimal indices/class names extracted from formal manifests,
without private source paths. The extracts select five shared classes and record the fixed training and validation partitions. Keep original checkpoint sidecars intact for strict hash validation.

Run python -B scripts/verify_dataset.py --data-dir ./data on your own files.
Preparation without real HDF5 cannot certify actual checksums or real-data counts.
