# Shared cohorts and evaluation outcomes

These files define the same evaluation compounds and Tox21 outcomes for chemical unimodal, biological unimodal and fusion models. They do not contain gene-expression features.

| Path | Purpose |
|---|---|
| `single/compound_metadata.csv` | All 1,510 matched compounds, canonical SMILES, names, scaffolds, 12 outcomes and shared train/validation/test roles. |
| `single/matched_contexts.csv` | Shared 694-compound subset with original partitions and profile counts for both cell contexts. Join to compound_metadata.csv by inchikey for labels. |
| `single/split_valid.csv` | Canonical metadata and outcomes for the 302 validation compounds. |
| `single/split_test.csv` | Canonical metadata and outcomes for the 302 test compounds. |
| `oof/cohort.csv` | Fixed row order, labels and held-out fold for the 1,510-compound retrospective cohort. |
| `oof/compound_assignments.csv` | Compound roles across the five OOF runs. |
| `oof/fold_i.csv` | Test compounds for fold i and validation compounds for fold (i + 4) mod 5. |

Chemical models read the SMILES and twelve endpoint columns. Biological models use the matching IDs to align the Gene978 features in `../bio/single/` or `../bio/oof/fold_i/` with these outcomes. The shared single-split evaluation populations stay fixed across modalities, despite their different training pool sizes.

Validation labels guide configuration and cutoff selection. Test labels are used for evaluation after selection. The OOF analysis is retrospective and retains the previously selected configurations.

See [the complete input guide](../README.md).
