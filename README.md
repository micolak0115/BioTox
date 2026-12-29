# BioTox

**Quantifying the Biological Complementarity of Perturbation Transcriptomics to Molecular Structure in Tox21 Bioactivity Prediction**

[Compound splits and predictions](#compound-assignments-and-predictions) · [Model definitions](#manuscript-models) · [Reproduction guide](docs/REPRODUCE.md) · [Data sources and reuse](docs/SOURCES.md)

BioTox evaluates whether LINCS perturbation profiles improve molecular predictions across 12 Tox21 assays. This repository contains the submitted manuscript’s **Top-5 molecular ensemble**, the early, residual and late fusion experiments, and their compound-level splits and predictions. The primary comparison uses MCF7 profiles at 24 h and 9–11 µM.

## Reproduce the main results

Extract the CPU archive or use a repository checkout. To avoid downloading neural weights when cloning, set GIT_LFS_SKIP_SMUDGE=1 for the clone command. Run from the repository root on Linux x86-64 with Python 3.9 (tested with 3.9.25). The CPU workflow uses local data and saved model outputs. It requires no GPU, neural checkpoint download or external data service.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements.txt
python -m pip check
python scripts/verify_files.py --skip-lfs
python pipeline/test.py
python pipeline/run.py --config pipeline/configs/replay_primary_results.json
```

The test checks scaffold separation, labels, publication tables, screening and five-fold predictions. The [main pipeline](pipeline/run.py) rebuilds the ensemble and late fusion from component scores, checks the paired predictions against the archive and computes average precision (AP) for each assay. It uses the saved early and residual predictions.

Open `work/replay_primary_results/metrics.csv`. The test-set mean AP across 12 assays should be **0.510036** for `Ensemble_top5` and **0.542795** for `Main_Late_L2`. The same directory contains assay scores (`assays.csv`), paired scores (`predictions.csv.gz`), paired scaffold-bootstrap intervals for differences from Top-5 (`bootstrap.csv`) and the run configuration (`config.json`).

## Compound assignments and predictions

| Analysis | Compound assignments | Predictions |
|---|---|---|
| Molecular training and evaluation | [6,538 train, 302 validation, 302 test](data/chem/single/compound_assignments.csv) | [Molecular views on the shared cohort](experiments/chemical/single/predictions.npz) |
| Primary comparison | [906 train, 302 validation, 302 test](data/shared/single/compound_metadata.csv) | [All models and controls](predictions/shared.csv.gz) |
| Retrospective five-fold analysis | [Held-out fold and roles](data/shared/oof/compound_assignments.csv) | [14,813 labeled out-of-fold pairs](predictions/oof.csv.gz) |
| Matched cell contexts | [694 shared compounds](data/shared/single/matched_contexts.csv) | [Matched out-of-fold pairs](experiments/context/matched_oof_predictions.csv) |

The 906 paired training compounds are part of the molecular training set. All primary models use the same validation and test compounds. Join predictions to assignments by `inchikey` (the InChIKey connectivity block). Each prediction row identifies an assay by `task`. Blank `y` values are missing labels and are excluded from scoring. Use `partition=test` for the primary comparison and `fold` for the separate out-of-fold analysis.

## Manuscript models

- **Molecular** (`Ensemble_top5`) averages probabilities from GraphMVP fine-tuned, GCN, GIN, ECFP4 and ChemBERTa fine-tuned with equal weights.
- **Early** (`Main_Early_L1`) fits L1 logistic regression to the concatenated GraphMVP, GCN and GIN features (900 dimensions) and 978 gene features.
- **Residual** (`Main_Residual_MLP`) adds a transcriptomic correction to the fixed Top-5 logit and averages probabilities over five seeds.
- **Late** (`Main_Late_L2`) combines 75% Top-5 probability and 25% transcriptomic L2 probability (`Bio_L2`).

The [molecular ranking](experiments/chemical/single/view_ranking.json), [selection record](experiments/chemical/single/selection.json) and [fusion settings](experiments/fusion/single/selection_lock.json) document validation-based choices. Archive columns beginning with `Full_` refer to the separate eight-model sensitivity analysis.

## Refit with a JSON configuration

These commands fit the transcriptomic and early logistic models from centered profiles and recompute late fusion with frozen molecular models. The matched runs compare MCF7 at 24 h and HepG2 at 6 h using the same inclusive 9–11 µM dose window as the primary analysis. The matched cohort contains 694 compounds. Cell line and duration change together.

```bash
python pipeline/run.py --config pipeline/configs/primary_mcf7_24h_9-11um.json
python pipeline/run.py --config pipeline/configs/matched_mcf7_24h_9-11um.json
python pipeline/run.py --config pipeline/configs/matched_hepg2_6h_9-11um.json
python pipeline/test.py --refit
```

Copy [primary_mcf7_24h_9-11um.json](pipeline/configs/primary_mcf7_24h_9-11um.json) to `work/custom.json`, edit it and run `python pipeline/run.py --config work/custom.json`. Paths in `inputs`, `models` and `output` are relative to the repository root. Choose a distinct output directory under `work/` for each run to preserve earlier results.

- `context` selects the available cell and time, inclusive dose bounds in µM within 9–11, and whether to restrict to shared compounds. HepG2 requires `matched: true`.
- `ensemble` sets the molecular members for averaging. `models.embeddings` separately selects early fusion inputs.
- `linear` sets regularization, solver tolerance, iteration limit and seed. `molecular_weight` controls late fusion.
- For optional residual refitting, install `python -m pip install torch==2.2.2` and set `residual_mlp.enabled` to `true`. Each seed has a corresponding epoch count.

## Interpreting the comparisons

[Figure 3](figures/Figure_03/Figure_03.pdf) compares each validation winner with its own shuffled control using the same head. Each signed difference is relative to the Top-5 ensemble. [Table S9](tables/Table_S09/Table_S09.pdf) additionally ranks shuffled heads within each strategy. The best shuffled head can differ from the paired control.

[Figure 4](figures/Figure_04/Figure_04.pdf) uses ranks within each held-out fold and assay. At 10% depth, each model selects 1,507 compound–assay pairs. A compound can appear in several assays. These rank-based events differ from classification changes at a validation threshold.

## Further reproduction

Each numbered [figure](figures/Figure_01) and [table](tables/Table_S01) includes `source_data/`, `script/` and PDF, PNG, EPS and TIFF files. [Browse Tables S1–S9](tables/TablesOnly.pdf).

- [Table S1](tables/Table_S01/Table_S01.pdf) scores assay correspondence with each LINCS context on a five-point scale.
- [Figure S1](figures/Figure_S01/Figure_S01.pdf) shows the LINCS batch diagnostic before and after ComBat. [Figure S2](figures/Figure_S02/Figure_S02.pdf) shows unimodal validation scores.
- [Figure S3](figures/Figure_S03/Figure_S03.pdf) compares fusion validation scores. [Figure S4](figures/Figure_S04/Figure_S04.pdf) compares matched MCF7 and HepG2 test performance.
- [Figure S5](figures/Figure_S05/Figure_S05.pdf) shows early enrichment across screening depths. [Figure 5](figures/Figure_05/Figure_05.pdf) and [Figure S6](figures/Figure_S06/Figure_S06.pdf) cover gene contributions for all 12 assays.
- [Table S7](tables/Table_S07/Table_S07.pdf) and [Table S8](tables/Table_S08/Table_S08.pdf) list transcriptome-only and fusion settings, respectively.
- [Table S9](tables/Table_S09/Table_S09.pdf) compares validation and test macro-AUPRC for 36 fusion configurations across the primary cohort, its shuffled control and both matched contexts. The primary analysis selected Late L2 by validation performance.

Run `python scripts/verify_files.py --skip-lfs` to check the [file hashes](SHA256SUMS) without neural weights. For full training, checkpoint verification and regeneration of [figures](figures) and [tables](tables), follow the [reproduction guide](docs/REPRODUCE.md). See the [study design](docs/DESIGN.md) for split selection and limitations and [sources and terms](docs/SOURCES.md) for data and model reuse.

## Release files

The CPU archive contains the files needed for the quick start and linear refits. Neural checkpoints are omitted. To build the archive from a checkout, run `python scripts/package_cpu.py`. The script verifies the manifest and writes `work/BioTox-CPU.zip`. The manuscript, local backups and generated outputs are excluded.

Please cite the study using the [citation metadata](CITATION.cff). Check [third-party terms](docs/SOURCES.md) before redistribution.
