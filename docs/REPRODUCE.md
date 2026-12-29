# Reproduction guide

Run commands from the repository root. The [CPU quick start](../README.md) covers replay and linear refits. For the full workflow, use a separate Linux x86-64 environment with Git LFS and the training dependencies.

```bash
mkdir -p work
python3.9 -m venv work/venv-full
source work/venv-full/bin/activate
python -m pip install -r requirement.txt
python -m pip check
git lfs pull
python scripts/verify_files.py
```

The analysis starts with centered profiles. Generated files go to `work/`. Use separate workspaces for checkpoint inference and retraining because they share output names.

## Matched contexts and screening

```bash
python scripts/matched_oof.py
python scripts/matched_refit.py
python scripts/matched_bootstrap.py
python scripts/matched_screening.py
python figures/Figure_04/script/screening_build_source_data.py
python tables/Table_S01/script/context_table.py
python scripts/check_publication.py
```

Both contexts use 9–11 µM. Compare the four `matched_*.csv` files in `work/context/` with their namesakes in `experiments/context/`. Each script reads the archived inputs independently. Table S1 uses the supplied Tox21 cell annotations, including HepG2 for ARE and HCT116 for p53. An exact duration match earns 2 points and a nonzero difference up to 8 hours earns 1. [PubChem AID 651632](https://pubchem.ncbi.nlm.nih.gov/bioassay/651632) reports a 16-hour compound exposure for ATAD5. Mitochondrial depolarization contributes zero mechanistic points. The regenerated table is `work/S1.tex`.

## Publication files

Each numbered folder contains the released PDF, EPS, PNG and TIFF, a local input snapshot in `source_data/` and a plotting script or LaTeX source in `script/`. The S prefix identifies supplementary material. See [Figure 4](../figures/Figure_04) and [Table S1](../tables/Table_S01).

Run from the repository root with the plotting dependencies, LaTeX (latexmk) and Poppler utilities installed. These commands rebuild from the saved inputs under each item and write to `work/`, preserving the release files.

```bash
for script in figures/Figure_*/script/draw.py; do python "$script" || exit 1; done
python tables/Table_S09/script/build_summary.py
python tables/render.py
python figures/export_formats.py work/figures/Figure_*/*.pdf work/tables/Table_*/*.pdf
```

To redraw the batch diagnostic, run `python figures/Figure_S01/script/draw.py`. The script checks adjusted R² for PCs 1, 2 and 5 from the saved scores. This descriptive analysis used 7,543 profiles across 94 batches. Predictive models estimate batch parameters on training profiles only.

For a single plot, run e.g. `python figures/Figure_04/script/draw.py`. Table sources contain typeset values. After changing analytical inputs, refresh the corresponding snapshots and TeX values before rendering. [TablesOnly.pdf](../tables/TablesOnly.pdf) collects Tables S1–S9, one table per page. PNG and TIFF use 600 dpi.

The private manuscript and local backups are excluded from the public file inventory.

## Cohort and expression processing

```bash
python training/splits.py
python training/preprocess.py
```

- `splits.py` uses `data/chem/tox21_smiles.csv` and the bio cohort to repeat the seed-1 scaffold search. It checks the three ordered chemical partitions and writes the 319 exclusions to `work/excluded.csv`.
- `preprocess.py` reads `data/bio/profiles/MCF7/{centered.npz,profile.csv}` and the training indices in `data/bio/single/fit_data.npz` and `data/bio/oof/fold_i/base.npz`. It refits batch adjustment and scaling independently for the shared split and five folds. The six pairs of NPZ and joblib files in `work/preprocessed/` hold arrays and transforms. It compares each result to the reference. Subsequent fit scripts use the archived equivalents.
- Optional extraction from the original parent H5AD requires that external aggregate. Set `PARENT_H5AD` to the path of `lincs_merge_chemical_filter_select_align_aggregate.h5ad` and run `python training/extract_profiles.py "$PARENT_H5AD" data/bio/profiles/compoundinfo_beta.txt`. This writes `work/profiles/MCF7/centered.npz` and `profile.csv`. The equivalent subset is bundled in `data/bio/profiles/MCF7/`. This step does not reconstruct the raw wells.

## Checkpoint inference and selected refits

The following command uses fitted joblib heads and NPZ features. It can run without Git LFS. Use only trusted serialized models.

```bash
python training/check_heads.py --refit-mlp
```

The script reads `models/fusion/`, `selection_lock.json`, `predictions_locked.npz`, molecular scalers, the shuffle mapping and Gene978. Omitting `--refit-mlp` checks only the stored heads and late combinations. With the flag, it also refits the 12 selected MLP configurations and two Bio L2 fits. Check the logged maximum absolute errors and `work/locked_refit/` traces.

For neural inference use a Git LFS checkout with an empty `work/chemical/`.

```bash
git lfs install
git lfs pull
python scripts/verify_files.py
python training/check_scratch.py
python training/extract_finetuned.py
python training/chemprop_extract.py
```

| Script | Source | Output |
|---|---|---|
| `check_scratch.py` | Bio SMILES, manifest, each scratch `best.pt` and `features.npz` | CPU embedding and logit comparisons. Maximum probability error must be below 0.0001. |
| `extract_finetuned.py` | `models/pretrained/`, fine-tuned GraphMVP and ChemBERTa `best.pt` files and bio SMILES | `work/chemical/GraphMVP_finetuned.npz` and `ChemBERTa_finetuned.npz` with IDs, embeddings and probabilities |
| `chemprop_extract.py` | `models/tox21_trained/Chemprop/fold_0/model_0/model.pt` and bio SMILES | `work/chemical/Chemprop_bio.npz` with the same fields |

Compare extracted arrays to the archived views from the repository root.

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
for name in ["GraphMVP_finetuned", "ChemBERTa_finetuned", "Chemprop_bio"]:
    ref = np.load(Path("models/tox21_trained") / (name + ".npz"))
    fit = np.load(Path("work/chemical") / (name + ".npz"))
    np.testing.assert_array_equal(fit["ids"], ref["ids"])
    error = np.max(np.abs(fit["probability"] - ref["probability"]))
    print(name, error)
    assert error < 1e-4
PY
```

## Molecular and fusion searches

In a fresh output tree, use the archived eight views. No neural weights are required for this route.

```bash
python training/molecular.py
MOLECULAR=work/experiments/chemical/single python training/fusion.py
```

1. `molecular.py` reads `models/tox21_trained/`, `data/shared/single/compound_metadata.csv` and `fit_data.npz`. It writes `work/experiments/chemical/single/view_ranking.json`, `selection.json`, `main_table.tsv`, `concat_tuning.tsv`, eight fitted concatenation heads and `predictions.npz`. Check that the selected sizes are five for probabilities and three for embeddings. Compare the 24 candidate arrays by name. Two older frozen probes in the reference NPZ are outside this search.
2. `fusion.py` reads the selected molecular outputs, chemical features and bio Gene978. Without `MOLECULAR` it reads `experiments/chemical/single/`. It writes `work/experiments/fusion/single/` with the search history, shuffle mapping, models, selection record, locked probabilities, endpoint and macro tables, contrasts and `verification.json`. The code checks the published molecular configuration before fitting. A changed ranking or selected size can stop a fresh run. Inspect the difference before interpreting any new results.
3. Compare predictions with the following check. File digests for newly trained models and timing records can vary. This check uses the primary arrays, including all measured and shuffled fusion arms.

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
for folder, filename in [("chemical/single", "predictions.npz"), ("fusion/single", "predictions_locked.npz")]:
    ref = np.load(Path("experiments") / folder / filename)
    fit = np.load(Path("work/experiments") / folder / filename)
    keys = set(ref.files) - ({"GraphMVP", "ChemBERTa"} if folder == "chemical/single" else set())
    assert set(fit.files) == keys
    for key in sorted(keys):
        if key in {"ids", "tasks", "train", "valid", "test"}:
            np.testing.assert_array_equal(fit[key], ref[key])
        else:
            np.testing.assert_allclose(fit[key], ref[key], rtol=0, atol=1e-8, err_msg=key)
    print(folder, "passed")
PY
```

## Auxiliary biological models

```bash
python training/prepare_bio.py
python training/prepare_bio_all.py
python training/bio_autoencoder.py
python training/bio_ssgsea.py
```

These comparisons use the same bio split. They do not replace Gene978 in the principal fusion experiment.

| Script | Input and method | Result |
|---|---|---|
| `prepare_bio.py` | Bio expression and labels, training-only PCA and L2 | `work/experiments/bio/single/pca/PC123_predictions.npz` and selection metadata |
| `prepare_bio_all.py` | Preceding PCA results plus bio data, L1 and MLP | `work/experiments/bio/single/pca/bio_all_data.tsv`, predictions and trials. Run the two PCA commands in order with the script-defined single BLAS thread. |
| `bio_autoencoder.py` | Bio Gene978 and archived PCA comparison table, 123-dimensional latent representation | `work/experiments/bio/single/autoencoder/` with representations, predictions, `AE_results.tsv` and verification record |
| `bio_ssgsea.py` | Bio expression and `data/bio/hallmark.gmt`, 50 single-sample gene set scores | `work/experiments/bio/single/ssgsea/` with `scores.npz`, fitted models, `predictions.npz` and `results.tsv` |

## Upstream molecular training

This is an alternative to using stored views. Start a separate checkout with the same environment, the initial weights retrieved via Git LFS and a fresh `work/`. Select a visible device appropriate to your system. The commands use CUDA device 0. Verify CUDA availability before training.

```bash
set -e
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python training/scratch.py ECFP4
for model in GCN GAT GIN GraphSAGE
do
    DEVICE=cuda python training/scratch.py "$model"
done
python training/finetune_shared.py --model GraphMVP --seed 1 --out work/chemical/GraphMVP
python training/finetune_shared.py --model ChemBERTa --seed 1 --out work/chemical/ChemBERTa
GPU_INDEX=0 bash training/run_chemprop_shared.sh
FINETUNED_DIR=work/chemical python training/extract_finetuned.py
CHEMPROP_DIR=work/chemprop/model python training/chemprop_extract.py
CHEM_VIEWS=work/chemical python training/molecular.py
MOLECULAR=work/experiments/chemical/single CHEM_VIEWS=work/chemical python training/fusion.py
```

| Entry point | Input | Output and selection |
|---|---|---|
| `scratch.py ECFP4` | `data/chem/single/split_train.csv` and `data/shared/single/split_{valid,test}.csv` and ordered bio IDs | `work/chemical/ECFP4/` with `lr.joblib`, validation history and `features.npz` |
| `scratch.py MODEL` | Same chemical split, [settings](../data/chem/manifest.json) and [graph code](../training/stage1) | `work/chemical/MODEL/` with checkpoint, history, embeddings and logits. `DEVICE=cpu` is available. |
| `finetune_shared.py` | Chemical split and local pretrained checkpoints under `models/pretrained/` | Each `--out` directory receives `best.pt`, `history.tsv`, `predictions.tsv` and `metrics.json`. Use `--device cpu` for CPU execution. |
| `run_chemprop_shared.sh` | `data/chem/single/split_train.csv` and `data/shared/single/split_{valid,test}.csv` | `work/chemprop/train.log` and `work/chemprop/model/fold_0/model_0/model.pt`. The wrapper specifies Chemprop PRC-AUC for checkpoint selection. |
| Extraction scripts | `FINETUNED_DIR` points to the two model subdirectories and `CHEMPROP_DIR` to the directory containing `fold_0/` | The extracted views join the five scratch outputs in `work/chemical/`. Both downstream commands must receive `CHEM_VIEWS`. |

### Retrospective fold models

```bash
for fold in 0 1 2 3 4
do
    python training/oof_chemistry.py --fold "$fold" --device cuda
done
```

`oof_chemistry.py` uses `data/shared/oof/cohort.csv` and each fold's `split_train.csv` and `base.npz`. It trains five fold-specific chemical members and writes checkpoints, intermediate views and `predictions.npz` under `work/experiments/chemical/oof/fold_i/`. Existing completed folds are skipped. The [OOF verification](../scripts/refit_oof.py) always reads **archived** fold views. To assess a fresh run, compare its `Chem` arrays with `data/chem/oof/fold_i/chemical.npz` after confirming IDs, task order and fold indices. Previously fitted shared-split embeddings are unsuitable for held-out folds.

## Troubleshooting

- If `verify_files.py` reports missing weights, check `git lfs ls-files`, pull the objects and run verification again. A ZIP containing pointer files can still support the CPU review when the remaining files match.
- If a run stops because `work/experiments/chemical/single`, `work/experiments/fusion/single` or a derived view already exists, preserve the previous run and start a fresh checkout for the alternative experiment.
- For differences in MLP probabilities, check the exact Python, NumPy, scikit-learn and Torch versions and the CPU thread settings used by the reference environment. Keep the archived inputs unchanged. A new upstream training run can produce different probabilities even with the same seed.
