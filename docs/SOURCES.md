# Provenance and distribution

## Analytical boundaries

Historical paths below identify the upstream study records. All replay inputs are local. See [the reproduction guide](REPRODUCE.md) for commands and SHA256SUMS for the release inventory.

| Release component | Historical source |
|---|---|
| Figure S1 | LINCS MCF7 24 h diagnostic from `03_paired_pca_coordinates.csv` and `lincs_combat_associations.csv`. The [local inputs](../figures/Figure_S01/source_data/) include paired scores and batch associations on the original PC axes. |
| Figures 1, 2 and S2 | `publication/final/Figure_01`, `Figure_02` and `Figure_03` |
| Figures 3 and S3 | `Fusion_Combined/seed1`, with the archived fusion tables under each local data directory |
| Figures 4, 5, S5 and S6 | Fold-specific held-out probabilities, validation cutoffs and Gene978 coefficients from the locked Late L2 analysis |
| Figure S4 | Matched MCF7 and HepG2 predictions and selection summaries in `experiments/context/` |
| Chemical splits, model and scaffold utilities | Sibling BioTox tree, `publication/data/outputs/molecular_prediction_and_ensemble/gnn_scratch_mcf7_24h` and `publication/pipeline/stage1` |
| Scratch weights and ECFP4 | `biotox_unweighted/cuda_20261214_005047_FWtJz0` |
| Three other chemical checkpoints | `pretrained_chem_finetune_6538/repro_seed1_A` and `chemprop_repro_seed1_A`. See [checkpoint hashes](../experiments/chemical/single/seed1_recalculation.json). |
| Bio inputs | `publication/fixed_chem_gene978_complementarity`. The packaged fit array keeps IDs, task order, masked labels, roles and Gene978. Superseded chemical designs were omitted. |
| Molecular and fusion experiments | `publication/unweighted_gene978_final/molecular_capacity/primary` and `fusion_seed1_complementarity`. Local training modules consolidate the functions loaded dynamically by the original runner. |
| PCA, AE and ssGSEA comparisons | `molecular_capacity/figures/ChemicalOnly_macro`, `bio_autoencoder` and `bio_ssgsea`. PCA L1 probabilities were regenerated from the fitted representation and independently matched the reported scores. |
| Fold definitions and biological inputs | `biotox_full1510_oof_complementarity_v2/fold_i`. Only cohort construction and preprocessed inputs were used from that exploratory run. |
| Fold-specific chemical models | `biotox_locked_fusion_oof5/fold_i`. The historical chemical mean is retained separately from the old fusion heads. |
| Reported Late L2 results | `Fusion_Combined/seed1/late_l2_oof`. The audit includes secondary threshold and intercept controls. Rank-based screening uses raw scores. Threshold audits use the model-specific rows for Chemical and Late L2. |

## Inputs and upstream materials

The Tox21 SMILES and activity table and LINCS metadata come from the study archive. The manuscript identifies the [Tox21 Data Challenge](https://tripod.nih.gov/tox21/challenge/index.jsp), [LINCS Phase I, GSE92742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742) and [Phase II, GSE70138](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70138) as the upstream data sources. The release includes the 1,879 centered MCF7 profiles and 778 centered HepG2 profiles. It starts after matched-DMSO centering. The full multi-cell-line parent H5AD and individual untreated wells are outside the release. Raw measurement processing before centering was not audited.

The pretrained initialization sources recorded by the project are [GraphMVP-C](https://huggingface.co/chao1224/MoleculeSTM/blob/ff23a94ea69ed6063523af17685c58d03242ea2d/pretrained_GraphMVP/GraphMVP_C/model.pth) and [ChemBERTa-100M-MLM](https://huggingface.co/DeepChem/ChemBERTa-100M-MLM/tree/f5c45f44d3061f0346888f5c09db17ec1146d29d). The [MoleculeSTM implementation](https://github.com/chao1224/MoleculeSTM/blob/3cd986a1305eb9b07c57360417ddfa978cdcca72/MoleculeSTM/models/molecule_gnn_model.py) was adapted for the GraphMVP encoder with an unused import removed. The accompanying [NVIDIA source license](../training/LICENSE.GraphMVP) includes a research and evaluation use limitation. The Hallmark GMT retains MSigDB source links. Gene sets are used only for the auxiliary ssGSEA comparison.

## Reuse

The third-party datasets, gene sets, software and model weights retain their respective terms. This repository does not confer redistribution rights for those materials. See the [GraphMVP implementation license](../training/LICENSE.GraphMVP) and the upstream records above. No additional license for original study materials is specified here.
