# Model artifacts

| Directory | Contents | Role in the analysis |
|---|---|---|
| `pretrained/` | External pretrained GraphMVP and ChemBERTa checkpoints, with ChemBERTa configuration and tokenizer files | Initialization before Tox21 fine-tuning. These weights have not undergone the BioTox Tox21 fine-tuning step. |
| `tox21_trained/` | Molecular checkpoints trained or fine-tuned on the shared Tox21 training split, training records and exported embedding/probability arrays | Inputs to molecular model ranking, probability ensembles, multiview models and downstream fusion. |
| `fusion/` | Fitted fusion heads, matched controls, late-fusion settings and OOF biological coefficients | Shared-split and retrospective multimodal analyses. |
| `tox21_oof_trained/` | Fold-specific upstream molecular models and exports for the five-fold analysis | Each held-out compound is predicted by models trained using the corresponding fold's training pool. |

Within `tox21_trained/`, GCN, GAT, GIN, GraphSAGE and Chemprop were trained from random initialization. GraphMVP and ChemBERTa were fine-tuned from the checkpoints in `pretrained/`. ECFP4 uses fixed molecular fingerprints and fitted logistic regression predictors.

The shared molecular training pool contains 6,538 compounds. The five out-of-fold runs use their own scaffold-filtered training pools. The `tox21_trained` directory name refers to the supervised toxicity task, while evaluation and exported features can include held-out compounds. See [the study design](../docs/DESIGN.md) and [reproduction instructions](../docs/REPRODUCE.md).

## Directory migration

| Previous path | Current path |
|---|---|
| `models/initial/` | `models/pretrained/` |
| `models/chemical/` | `models/tox21_trained/` |
| `models/oof/` | `models/tox21_oof_trained/` |

Existing environment variable names such as `CHEM_VIEWS` and `FINETUNED_DIR` retain their interface. Their default paths use the new directory names. Historical manuscript ZIP and DOCX attachments retain their original contents.
