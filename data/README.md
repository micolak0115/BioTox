# Model inputs and evaluation cohorts

| Directory | Contents |
|---|---|
| [chem](chem) | Molecular training inputs, structures, fingerprints and fold predictions |
| [bio](bio) | Centered LINCS profiles, Gene978 matrices and training-fitted transforms |
| [shared](shared) | Compound identities, assay outcomes, scaffold assignments and evaluation cohorts |

## Primary analysis

Molecular training uses [6,538 compounds](chem/single/split_train.csv), including the 906 compounds with MCF7 profiles used for transcriptomic training. Both modalities use the same [302 validation](shared/single/split_valid.csv) and [302 test](shared/single/split_test.csv) compounds. Join the 14-character connectivity key `inchikey` to `ids` in each feature pack.

[All molecular assignments](chem/single/compound_assignments.csv) and [paired assignments](shared/single/compound_metadata.csv) document the two training populations. The [matched context subset](shared/single/matched_contexts.csv) retains 400 training, 146 validation and 148 test compounds. The default 9–11 µM window covers 976 MCF7 and 778 HepG2 profiles. The exact 10 µM sensitivity analysis retains the same compounds and excludes one profile per context.

## Five-fold out-of-fold analysis

For run i, use `chem/oof/fold_i/split_train.csv` and [shared assignments](shared/oof/compound_assignments.csv). The test fold is i and the validation fold is (i + 1) mod 5. The other three folds form the paired training set. Molecular training counts after scaffold filtering are 5,004, 6,208, 6,160, 6,043 and 5,001. Each paired split contains 906 training, 302 validation and 302 test compounds.

The [biological input guide](bio/README.md) shows how to select features by partition. Run `python scripts/check_chemical_inputs.py` from the repository root to check IDs, labels, feature dimensions, partition membership and scaffold separation. See the [reproduction guide](../docs/REPRODUCE.md) for training commands.
