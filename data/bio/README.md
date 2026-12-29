# LINCS expression inputs

Each preprocessing fit has one aligned Gene978 matrix. Use the **same pack** for training and inference within a run. The training profiles determine batch adjustment and scaling. A compound can therefore have different features across folds.

| Analysis | Feature pack | Compound order and outcomes |
|---|---|---|
| Primary | [single/fit_data.npz](single/fit_data.npz) | [Primary cohort](../shared/single/compound_metadata.csv) |
| Five-fold | `oof/fold_i/base.npz` for i = 0–4 | [OOF cohort](../shared/oof/cohort.csv) |

The arrays `train`, `valid` and `test` contain row indices. The primary pack masks test labels. Use the shared outcome files for scoring. OOF packs contain observed labels for every role. Restrict model fitting to training rows.

```python
import numpy as np

with np.load("data/bio/single/fit_data.npz") as pack:
    indices = pack["train"]
    X_train = pack["bio"][indices]
    y_train = pack["y"][indices]
    X_valid = pack["bio"][pack["valid"]]
    X_test = pack["bio"][pack["test"]]
```

[Gene order](gene_order.tsv) applies to every pack. Each adjacent `bio_preprocessing.joblib` stores the fitted batch adjustment and scaler. The Hallmark collection supports the ssGSEA analysis.

The [MCF7](profiles/MCF7) and [HepG2](profiles/HEPG2) folders each contain `profile.csv` and `centered.npz`. The [matched cohort](../shared/single/matched_contexts.csv) records profile counts at 9–11 µM. See the [input guide](../README.md) for split conventions.
