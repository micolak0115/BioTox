# Study design

## Reporting arms

The default report is the **Top-k molecular configuration** (`Main_*` archive identifiers): `Ensemble_top5` for residual and late fusion, and the 900-dimensional `Multiview_top3` block for early fusion. Both values of *k* were selected on validation macro-AP alone.

The eight-model configuration (`Full_*`) uses all molecular views. The full ensemble averages all eight probability vectors. The full concatenation has 4,616 features.

The primary analysis uses MCF7 at 24 h and 9–11 µM. The matched comparison restricts both contexts to 694 shared compounds at 9–11 µM (MCF7 at 24 h and HepG2 at 6 h). Cell line and duration vary together.

## Cohort and independence

The split keys are the first InChIKey block and the nonchiral Bemis–Murcko scaffold. For an empty scaffold the implementation assigns `ACYCLIC:<canonical SMILES>`. This key does not group all acyclic molecules together. The connectivity key can collapse stereoisomers. The archived Tox21 preprocessing keeps the first record per connectivity key. Blank assay labels remain missing.

The primary split searches 10,000 seed-1 scaffold assignments with validation and test fractions of 0.2. Each must have at least five positive examples per assay in each holdout. The objective accounts for holdout size and loss of chemical-only training examples. Thus the split construction itself used labels for balance. Downstream hyperparameter selection used validation macro-AP. The development history includes previous exposure to this cohort and holdout. A claim of a prospective blind test would be inappropriate.

| Population | Training | Validation | Test |
|---|---:|---:|---:|
| Bio compounds | 906 | 302 | 302 |
| Bio scaffold keys | 532 | 253 | 206 |
| Chemical compounds | 6,538 | 302 | 302 |
| Chemical scaffold keys | 3,499 | 253 | 206 |

The 906 bio training compounds are a subset of chemical training. Molecular training and downstream fusion reuse their Tox21 labels. The primary experiment uses in-sample training representations and offsets. This affects interpretation of a residual as a biological effect. Validation compounds also serve in upstream model selection. The split checks cover the archived supervised inputs. They cannot rule out overlap with external pretraining corpora.

## Inputs and training

The biological features originate from 1,879 matched-DMSO-centered MCF7 LINCS chemical perturbation profiles, 24 hours and 9–11 µM, with 978 landmark genes. Within each split, parametric ComBat fits the training treatment profiles by batch with no covariates. Batches with fewer than two training profiles are ineligible. Unseen batches keep their centered values. The pipeline takes the compound median after adjustment and fits gene scaling on bio training compounds. The primary experiment stores the adjusted median at float32 before scaling. The fold pipeline retains float64 through scaling, then exports float32. See [preprocessing code](../training/preprocess.py). No separate raw-treatment and raw-DMSO ComBat fit is implied.

The eight chemical candidates in validation order were

| Rank | View | Input to concatenation |
|---:|---|---|
| 1 | GraphMVP-C, fine-tuned | 300 |
| 2 | GCN, scratch | 300 |
| 3 | GIN, scratch | 300 |
| 4 | ECFP4 logistic regression | 2,048 bits |
| 5 | ChemBERTa-100M-MLM, fine-tuned | 768 |
| 6 | GraphSAGE, scratch | 300 |
| 7 | GAT, scratch | 300 |
| 8 | Chemprop | 300 |

Scratch GNNs use atomic number and chirality, bond type and direction, five 300-dimensional layers, mean pooling, last-layer readout, dropout 0.5 and no residual skip. The fingerprint uses radius 2. [Training code](../training) and [settings](../data/chem/manifest.json) provide the exact options. Chemprop uses its own validation PRC-AUC checkpoint metric. Across candidates, the reported AUPRC is sklearn average precision. The ranking step computes the arithmetic mean over the twelve endpoints. The mean-probability ensemble and the concatenated representation each evaluate k from 1 through 8. Continuous embedding blocks are standardized on bio training compounds. Fingerprint bits retain their values. The selected Top-3 concatenation has 900 features and an L1 logistic head with C = 0.1. The selected Top-5 ensemble assigns 0.2 to each member.

## Fusion matrix

The main configuration uses Top-3 for early fusion and Top-5 for residual and late fusion. The full sensitivity uses all eight molecular views. Each configuration evaluates three learners per strategy and a measured and shuffled profile arm. The 18 measured configurations have 18 matched shuffle controls. Chemical-only head fits, biological baselines and archived controls are also retained.

| Strategy | Prediction | Validation-selected main learner |
|---|---|---|
| Early | Fit on concatenated molecular blocks and Gene978 | L1 logistic regression, C = 0.1 |
| Residual | Apply sigmoid to the clipped chemical logit plus a learned Gene978 correction | MLP, width 32, mean of five probability predictions |
| Late | Convex mean of chemical and biological assay probabilities | L2 logistic regression on Gene978, C = 0.001, chemical weight 0.75 |

The residual logit clips probabilities to [10⁻⁷, 1 − 10⁻⁷]. The L1 and L2 search uses C in {0.0001, 0.001, 0.01, 0.1, 1}. MLP widths are 32 and 64, with seeds 11, 22, 33, 44 and 55. These are initializations within a split. The late chemical weight grid is {1, 0.75, 0.5, 0.25, 0}. A single shuffle permutes intact gene profiles within each partition using seed 1. The controls reuse the selected hyperparameters, epochs and mixing weight. A single permutation does not yield an empirical null distribution.

## Evaluation

AP omits missing labels per assay. Macro means give each of seven NR and five SR assays equal weight in the all-task score. The paired bootstrap samples test scaffold groups jointly for all endpoints and models, with seed 20261214 and 2,000 draws. A draw must retain both classes in every included assay. The all-task Top-5 contrast retains 1,997 draws. Reported intervals are percentile intervals without multiplicity adjustment.

The secondary OOF analysis keeps the selected configuration and rotates held-out fold i, validation fold (i+1) mod 5 and three training folds. Upstream fitting filters the retained 7,142-compound pool against each fold's validation and test scaffolds. It uses fold-specific chemical models and batch adjustment. Fine-tuning seeds differ between the primary run (1) and the OOF GraphMVP and ChemBERTa fits (11). Each assay and model uses its own validation F1-maximizing threshold with the first maximum in ascending order. Active means score ≥ threshold. The probability outputs and classification changes should be interpreted separately. With the chemical threshold transferred unchanged, Late L2 pooled F1 is 0.326045. The reported 0.476664 uses model-specific thresholds. See the [threshold sensitivity](../experiments/fusion/oof/audit/classification.tsv).

The OOF exercise is retrospective and does not repeat selection inside outer folds. Figures 4 and S5 select the highest raw scores within each assay and fold, rounding the number selected up at 5%, 10% and 20%. The enrichment factor divides observed hits by the sum of the expected hits under random selection within each list. A rescue adds an active pair to the selected set. A correction removes an inactive pair. In the separate classification audit, a rescue changes a false negative to a true positive. A correction changes a false positive to a true negative. Counts are compound–assay pairs. Gene rankings use mean absolute coefficient times standardized expression in observed held-out pairs. They measure contribution to a fitted logit. Mechanistic and causal interpretation requires independent evidence.

## Implementation details

The manuscript uses “AUPRC” for non-interpolated average precision. See [the ranking code](../training/molecular.py), [the downstream heads](../training/heads.py) and [the fusion search](../training/fusion.py). Missing labels do not enter supervised losses. The molecular and biological fitting pools overlap on the 906 bio training compounds.

| Component | Fitting procedure |
|---|---|
| Morgan logistic model | Per-assay LIBLINEAR with L2, seed 1, tolerance 10⁻⁶ and 5,000 iterations at most. The validation grid was C = 0.001, 0.01, 0.1, 1, 10 or 100. |
| Scratch GCN, GAT, GIN and GraphSAGE | Seed 1, AdamW, learning rate 0.001, batch size 32, up to 200 epochs, patience 30. The molecular GAT implementation averages two heads and normalizes attention on the source index. |
| Fine-tuning | A linear 12-logit layer follows each pretrained encoder. AdamW uses weight decay 0.0001, gradient norm clipping at 1 and batch size 32. Encoder rates are 0.0001 for GraphMVP and 0.00002 for ChemBERTa. The head rate is ten times higher. Training runs for up to 30 epochs with patience 6. |
| Chemprop | Single D-MPNN with a two-layer feed-forward head of width 300, batch size 50 and 30 epochs. See [training arguments](../models/tox21_trained/Chemprop/args.json) for the schedule and recorded options. |
| Chemical concatenation | Eight prefixes × two penalties × four C values (0.001, 0.01, 0.1, 1). One validation choice per prefix. The matched chemical-only refits in the fusion stage have a separate grid. |
| Biological, early and matched linear heads | One logistic model per assay with LIBLINEAR, seed 11, tolerance 10⁻⁶ and at most 5,000 iterations. The strings LASSO and Ridge refer to L1 and L2 penalties in binary classification. |
| Residual linear heads | A fixed molecular logit supplies the offset. L-BFGS-B minimizes penalized binomial loss with an unpenalized intercept. |
| Multitask MLP | One hidden layer, ReLU, dropout 0.5 and 12 outputs. Full-batch AdamW uses learning rate 0.001 and weight decay 0.01. Validation occurs at epochs 0 and 1 and every five epochs to 200. Early stopping is allowed from epoch 50 with patience 40. The ensemble averages probabilities after sigmoid, including the offset for residual fits. |

The 84 head settings comprise seven input designs (Bio, plus chemical, early and residual for each of the two molecular arms) times 12 settings per design. The 30 late trials cover two arms, three learner families and five weights. Shuffled controls reuse the measured selections. The two frozen pretraining probes in the [historical molecular table](../experiments/chemical/single/main_table.tsv) are retained as ancillary records and excluded from both ranked prefixes.
