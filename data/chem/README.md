# Chemical model inputs

`single/split_train.csv` is the shared-run molecular training set. `single/compound_assignments.csv` records the full molecular cohort and `single/excluded.csv` records exclusions.

`oof/fold_i/split_train.csv` is the corresponding fold-specific molecular training set. `oof/fingerprints.npz` stores ECFP4 bits. `oof/fold_i/chemical.npz` retains the archived mean chemical predictions.

Canonical validation and test CSVs are under `../shared/single/` and `../shared/oof/fold_i.csv`. All molecular models, including Chemprop, use these holdouts. No expression arrays or biological transforms are stored in this directory. See [the input guide](../README.md).
