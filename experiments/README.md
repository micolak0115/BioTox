# Experimental results by modality and evaluation protocol

| Directory | Results |
|---|---|
| `chemical/single/` | Single-split molecular models, ranked views, probability ensembles, multiview fits and sensitivity analysis. |
| `chemical/oof/` | Held-out chemical-ensemble predictions and per-assay and macro metrics across five folds. |
| `bio/single/gene978/` | Gene978 L1, L2 and MLP results, matched shuffled controls, tuning records and selected settings. |
| `bio/single/pca/` | PCA123 sensitivity results. |
| `bio/single/autoencoder/` | Autoencoder representation and downstream classifier sensitivity results. |
| `bio/single/ssgsea/` | Hallmark ssGSEA sensitivity results. |
| `bio/oof/` | Held-out Bio L2 predictions and metrics from the archived five-fold analysis. |
| `fusion/single/` | Early, residual and late fusion, validation selection, paired comparisons, uncertainty estimates and verification records. |
| `context/` | Matched MCF7 and HepG2 at 9–11 µM. Columns containing `_exact10_` hold the exact 10 µM sensitivity results. |
| `fusion/oof/` | Held-out Late L2 results, joint Chemical/Bio/Late comparisons and rescue/correction audits. |

`single` refers to the fixed 906/302/302 matched split, with 6,538 compounds available for molecular training. `oof` refers to the retrospective five-fold analysis with fold-specific training pools and preprocessing. OOF PCA, autoencoder, ssGSEA, L1 and MLP results were not generated and are not implied by this layout.

## Prediction and metric files

Unimodal OOF `predictions.npz` files contain compound IDs, endpoint names, labels, held-out fold and the corresponding model predictions. `macro_metrics.tsv` and `endpoint_metrics.tsv` contain that modality's scores.

`fusion/single/model_predictions.npz` contains fusion predictions only. `fusion/single/predictions_locked.npz` retains the original joint experiment, including unimodal and shuffled comparators required for paired inference. Its comparison tables retain reference models for the same reason.

`fusion/oof/predictions.npz`, `late_fusion_macro_metrics.tsv` and `late_fusion_endpoint_metrics.tsv` contain the isolated Late L2 results. `oof_predictions.npz`, `macro_metrics.tsv` and `endpoint_metrics.tsv` retain the original joint paired-comparison records. The original prediction arrays and metric values are preserved.

Gene978 single-split results and the isolated OOF files are deterministic views of those joint archives. Recreate them from the repository root with `python scripts/export_experiment_results.py --out work/experiment_exports`. `export_sources.json` records source checksums. These exports do not train models or select new configurations.

Diagnostic records are under the corresponding modality's `single/diagnostics/` directory. Fitted primary model checkpoints remain under `models/`. Some auxiliary representation packages retain their original joblib files beside their experiment records for reproducibility.

## Script paths

| Script | Archived input or result | Fresh output |
|---|---|---|
| `training/molecular.py` | `models/tox21_trained/` | `work/experiments/chemical/single/` |
| `training/oof_chemistry.py --fold i` | `data/chem/oof/`, `data/bio/oof/`, `data/shared/oof/` | `work/experiments/chemical/oof/fold_i/` |
| `training/prepare_bio.py` and `prepare_bio_all.py` | Gene978 input and PCA settings | `work/experiments/bio/single/pca/` |
| `training/bio_autoencoder.py` | Gene978 and archived Bio comparisons | `work/experiments/bio/single/autoencoder/` |
| `training/bio_ssgsea.py` | Gene978 and gene sets | `work/experiments/bio/single/ssgsea/` |
| `training/fusion.py` | Molecular and biological inputs | `work/experiments/fusion/single/` |
| `scripts/refit_oof.py` | Five-fold upstream predictions and locked fusion configuration | `work/experiments/bio/oof/` |

`refit_oof.py` reconstructs biological heads while verifying the joint Late L2 analysis; its files are biological coefficient arrays and validation cutoffs. Gene978 L1/L2/MLP training is part of the shared fusion experiment. The archived Bio-only view is exported to `bio/single/gene978/`. Existing environment-variable overrides for molecular input directories remain supported.

Run `python scripts/main_results.py` and `python scripts/reproduce.py` to verify the principal statistics and full shared/OOF exports. `python training/check_heads.py` verifies saved fusion heads against locked predictions. All these readers use the new directory paths.
