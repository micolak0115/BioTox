# Fusion models and matched controls

The root directory contains the archived fitted early-fusion and residual models, the biological predictors reused by late fusion, and the chemical-only and shuffled controls required to reproduce the comparisons. Filenames retain the original prediction identifiers.

`Main_*` and `Full_*` distinguish the primary molecular configuration and the all-eight-model sensitivity analysis. `Early` concatenates chemical and biological features. `Residual` corrects a chemical logit with biological features. `Bio_*` and `*_Chem_*` are comparator models. `_Shuffle` denotes the corresponding shuffled biological input control.

Late fusion combines existing molecular probabilities and a fitted Bio predictor. Its selected mixing weights and learner configurations are stored in `late_fusion.json`; it has no independently trained neural checkpoint. The original selection record and statistical outputs remain in `../../experiments/fusion/single/`.

`oof/fold_i.npz` contains reconstructed fold-specific biological coefficients and intercepts for the retrospective late-fusion analysis; `oof/thresholds.csv` stores its validation-selected cutoffs. Molecular OOF models remain in `../tox21_oof_trained/`.

To verify archived heads, run `python training/check_heads.py` from the repository root in the pinned environment. Fresh fusion training writes to the isolated `work/experiments/fusion/single/models/` directory by default.

The measured and shuffled Full residual L1 fits have identical serialized parameters. Both use `Full_Residual_L1.joblib`. The verification script checks predictions separately on each input.
