"""Refit fusion heads with fixed molecular views and training-only LINCS transforms."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from full_oof_lincs import FrozenComBat


def residual(settings, x, y, train, ensemble):
    import torch
    if torch.__version__.split("+")[0] != "2.2.2":
        raise RuntimeError("Residual refitting requires torch==2.2.2 for reproducibility")
    from heads import Head, bce

    seeds, epochs = settings["seeds"], settings["epochs"]
    if not seeds or len(seeds) != len(epochs) or min(epochs) < 1:
        raise ValueError("Specify a positive epoch count per seed")
    torch.set_num_threads(2)
    offset = logit(ensemble.clip(1e-7, 1-1e-7))
    xt = torch.tensor(x[train])
    yt = torch.tensor(y[train], dtype=torch.float32)
    ot = torch.tensor(offset[train], dtype=torch.float32)
    predictions = []
    for seed, count in zip(seeds, epochs):
        torch.manual_seed(seed)
        model = Head(x.shape[1], settings["width"])
        model.net[2].p = settings["dropout"]
        opt = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                weight_decay=settings["weight_decay"])
        for _ in range(count):
            opt.zero_grad(set_to_none=True)
            bce(model(xt) + ot, yt).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            predictions.append(expit(model(torch.tensor(x)).numpy() + offset))
    return np.mean(predictions, axis=0)


def fit(config, frame, mol, tasks, local):
    ctx = config["context"]
    cell = ctx["cell"]
    low, high = ctx["dose_um"]
    if not 9 <= low <= high <= 11 or not isinstance(ctx["matched"], bool):
        raise ValueError("Use a window within 9–11 µM and a Boolean matched flag")
    if cell == "HepG2" and not ctx["matched"]:
        raise ValueError("HepG2 is available only for the matched cohort")
    profiles = config["inputs"]["profiles"]
    metadata, centered = profiles[cell]
    meta = pd.read_csv(local(metadata), keep_default_na=False)
    with np.load(local(centered)) as source:
        np.testing.assert_array_equal(meta.profile, source["profile"])
        expression = source["x"]
    if not (meta.cell_id.str.upper().eq(cell.upper()) & meta.pert_time.eq(ctx["hours"])).all():
        raise ValueError("Available profiles are MCF7 at 24 h and HepG2 at 6 h")
    keep = meta.pert_dose.between(low, high)
    if ctx["matched"]:
        for path, _ in profiles.values():
            other = pd.read_csv(local(path))
            keep &= meta.inchikey.isin(other.loc[other.pert_dose.between(low, high), "inchikey"])
    meta = meta[keep]
    use = frame.inchikey.isin(meta.inchikey).to_numpy()
    if not use.any() or (not ctx["matched"] and not use.all()):
        raise ValueError("Dose window lacks profiles for the requested cohort")
    frame = frame[use].reset_index(drop=True)
    train = frame.partition.eq("train").to_numpy()
    y = frame[tasks].to_numpy(float)
    print(cell, ctx["hours"], "h", len(meta), "profiles", frame.partition.value_counts().to_dict())
    b = meta.batch_id.replace("unknown", "").to_numpy(str)
    mask = meta.inchikey.isin(frame.inchikey[train]).to_numpy()
    x = expression[keep]
    adjusted = FrozenComBat.fit(x[mask], b[mask]).apply(x, b)
    x = pd.DataFrame(adjusted, index=meta.inchikey).groupby(level=0).median().loc[frame.inchikey].to_numpy()
    if not ctx["matched"]:
        x = x.astype("float32")
    bio = StandardScaler().fit(x[train]).transform(x).astype("float32")

    members = config["ensemble"]
    allowed = {"GCN", "GAT", "GIN", "GraphSAGE", "GraphMVP_finetuned",
               "ChemBERTa_finetuned", "ECFP4", "Chemprop"}
    if not members or len(set(members)) != len(members) or not set(members) <= allowed:
        raise ValueError("Choose distinct molecular model IDs from the eight ranked views")
    ensemble = np.mean([mol[key][use] for key in members], axis=0)
    blocks = []
    for path in config["models"]["embeddings"]:
        with np.load(local(path)) as view:
            np.testing.assert_array_equal(view["ids"], mol["ids"])
            z = view["embedding"]
            # Reuse scaling learned on all paired molecular training compounds.
            blocks.append(StandardScaler().fit(z[mol["train"]]).transform(z[use]))
    early = np.column_stack(blocks + [bio])
    if not ctx["matched"]:
        early = early.astype(float)
    settings = config["linear"]

    def linear(features, penalty, c):
        values = []
        for target in y.T:
            valid = train & np.isfinite(target)
            clf = LogisticRegression(C=c, penalty=penalty, solver="liblinear",
                                     random_state=settings["seed"], tol=settings["tol"],
                                     max_iter=settings["max_iter"])
            clf.fit(features[valid], target[valid])
            if clf.n_iter_[0] >= settings["max_iter"]:
                raise RuntimeError("Linear fit reached max_iter")
            values.append(clf.predict_proba(features)[:, 1])
        return np.column_stack(values)

    w = config["molecular_weight"]
    if not 0 <= w <= 1:
        raise ValueError("molecular_weight must lie in [0, 1]")
    gene = linear(bio, "l2", settings["bio_l2_C"])
    scores = {"Molecular": ensemble, "Bio_L2": gene,
              "Early_L1": linear(early, "l1", settings["early_l1_C"]),
              "Late_L2": w * ensemble + (1-w) * gene}
    if config["residual_mlp"]["enabled"]:
        scores["Residual_MLP"] = residual(config["residual_mlp"], bio, y, train, ensemble)
    return frame, scores
