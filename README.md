# BioTox

BioTox evaluates whether LINCS expression profiles improve molecular predictions across 12 Tox21 assays. The primary analysis uses MCF7 cells at 24 h and 9–11 µM.

## Install

Run from the repository root or extracted `BioTox/` folder on Linux x86-64 with Python 3.9. The CPU workflow needs no neural checkpoints.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements.txt
python -m pip check
```

## Reproduce

```bash
python scripts/verify_files.py --skip-lfs
python pipeline/test.py
python pipeline/run.py --config pipeline/configs/replay_primary_results.json
```

Check `work/replay_primary_results/metrics.csv` for test macro-AUPRC.

| Model | Prediction | Expected |
|---|---|---:|
| `Ensemble_top5` | Equal mean of GraphMVP, GCN, GIN, ECFP4 logistic regression and ChemBERTa | 0.510036 |
| `Main_Late_L2` | 75% Top-5 and 25% Gene978 L2 | 0.542795 |

Replay combines saved component scores and reads archived Early L1 and Residual MLP predictions. Run `python pipeline/test.py --refit` to check linear refits for primary MCF7 and matched MCF7 and HepG2.

## Compound-level data

| Analysis | Assignments | Predictions |
|---|---|---|
| Molecular | [Splits](data/chem/single/compound_assignments.csv) | [Individual models](experiments/chemical/single/predictions.npz) |
| Primary | [Splits and labels](data/shared/single/compound_metadata.csv) | [Models and controls](predictions/shared.csv.gz) |
| Five-fold | [Folds](data/shared/oof/compound_assignments.csv) | [Held-out scores](predictions/oof.csv.gz) |
| Matched contexts | [Shared compounds](data/shared/single/matched_contexts.csv) | [Held-out scores](experiments/context/matched_oof_predictions.csv) |

Join primary files on `inchikey`. For each `task`, evaluate `partition=test` rows with observed `y`.

[Model selection](docs/DESIGN.md) · [Configurations](pipeline/configs) · [Training and figures](docs/REPRODUCE.md) · [Sources](docs/SOURCES.md) · [Citation](CITATION.cff)
