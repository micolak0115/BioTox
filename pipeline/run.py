"""Replay the submitted experiment or refit heads on a selected LINCS cohort."""
import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from bootstrap import weighted_ap_batch

TOP5 = ["GraphMVP_finetuned", "GCN", "GIN", "ECFP4", "ChemBERTa_finetuned"]


def local(name):
    path = (ROOT / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(ROOT):
        raise ValueError(f"Expected a repository-relative path, got {name}")
    return path


def replay(config, frame, mol, tasks):
    lock = json.loads(local(config["inputs"]["selection"]).read_text())
    assert lock["test_labels_used"] is False
    selected = lock["selected"]
    assert selected["Main_Late_L2"]["chem_weight"] == .75
    assert selected["Main_Early_L1"]["config"]["C"] == .1
    assert selected["Main_Residual_MLP"]["config"]["width"] == 32
    assert selected["Bio_L2"]["config"]["C"] == .001
    with np.load(local(config["models"]["fusion"])) as fusion:
        for key in ("ids", "tasks", "train", "valid", "test"):
            np.testing.assert_array_equal(mol[key], fusion[key])
        scores = {key: fusion[key] for key in (
            "Bio_L2", "Bio_L2_Shuffle", "Main_Early_L1", "Main_Residual_MLP",
            "Main_Late_L2", "Main_Late_L2_Shuffle")}
    ensemble = np.mean([mol[k] for k in TOP5], axis=0)
    np.testing.assert_allclose(ensemble, mol["Ensemble_top5"], atol=1e-12, rtol=0)
    for suffix in ("", "_Shuffle"):
        mixed = .75 * ensemble + .25 * scores["Bio_L2" + suffix]
        np.testing.assert_allclose(mixed, scores["Main_Late_L2" + suffix], atol=1e-12, rtol=0)
    scores = {"Ensemble_top5": ensemble, "Multiview_top3": mol["Multiview_top3"], **scores}
    reference = pd.read_csv(local(config["inputs"]["reference"]), float_precision="round_trip",
                            usecols=["inchikey", "task", "partition", "y", *scores])
    index = pd.MultiIndex.from_product([frame.inchikey, tasks], names=["inchikey", "task"])
    assert len(reference) == len(index)
    aligned = reference.set_index(["inchikey", "task"]).loc[index]
    np.testing.assert_array_equal(aligned.partition, np.repeat(frame.partition, len(tasks)))
    np.testing.assert_array_equal(aligned.y, frame[tasks].to_numpy().ravel())
    for name, values in scores.items():
        np.testing.assert_allclose(aligned[name], values.ravel(), atol=1e-10, rtol=0)
    return scores


def intervals(settings, test, tasks, scores, out):
    group, scaffolds = pd.factorize(test.scaffold)
    n = len(scaffolds)
    draws = settings["draws"]
    if not 1 <= draws <= 10000:
        raise ValueError("Use 1 to 10000 bootstrap draws")
    weights = np.random.default_rng(settings["seed"]).multinomial(n, np.full(n, 1/n), draws)[:, group]
    def sampled(name):
        result = []
        for j, task in enumerate(tasks):
            y = test[task].to_numpy()
            ok = np.isfinite(y)
            result.append(weighted_ap_batch(y[ok], scores[name][test.index, j][ok], weights[:, ok]))
        return np.mean(result, axis=0)
    rows = []
    baseline = sampled("Ensemble_top5")
    for name in ("Main_Early_L1", "Main_Residual_MLP", "Main_Late_L2"):
        diff = sampled(name) - baseline
        valid = diff[np.isfinite(diff)]
        rows.append([name, len(valid), *np.quantile(valid, [.025, .975])])
    pd.DataFrame(rows, columns=["model", "valid_draws", "lower", "upper"]).to_csv(
        out / "bootstrap.csv", index=False)


def report(frame, tasks, scores, out):
    pairs = frame[["inchikey", "partition", *tasks]].melt(
        ["inchikey", "partition"], var_name="task", value_name="y")
    for name, values in scores.items():
        assert values.shape == (len(frame), len(tasks))
        assert np.all((values >= 0) & (values <= 1))
        pairs[name] = values.T.ravel()
    pairs.to_csv(out / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    rows = []
    observed = pairs[pairs.partition.isin(["valid", "test"])].dropna(subset=["y"])
    for (split, task), group in observed.groupby(["partition", "task"]):
        if group.y.nunique() != 2:
            raise ValueError(f"Both classes required for {split} {task}")
        for name in scores:
            rows.append((split, name, task, average_precision_score(group.y, group[name])))
    ap = pd.DataFrame(rows, columns=["partition", "model", "task", "AP"])
    ap.to_csv(out / "assays.csv", index=False)
    wide = ap.pivot(index=["partition", "model"], columns="task", values="AP")[tasks]
    macro = pd.DataFrame({"NR": wide.filter(regex="^NR-").mean(axis=1),
                          "SR": wide.filter(regex="^SR-").mean(axis=1), "ALL": wide.mean(axis=1)})
    macro.to_csv(out / "metrics.csv")
    print(macro.loc["test"].round(6).to_string())


def main():
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="pipeline/configs/replay_primary_results.json")
    config = json.loads(local(parser.parse_args().config).read_text())
    mode = config["mode"]
    if config["schema_version"] != 1 or mode not in {"replay", "refit"}:
        raise ValueError("Expected schema_version 1 and mode replay or refit")
    template = "replay_primary_results" if mode == "replay" else "primary_mcf7_24h_9-11um"
    schema = json.loads(local(f"pipeline/configs/{template}.json").read_text())
    def check_keys(obj, example):
        if isinstance(example, dict):
            if obj.keys() != example.keys():
                raise ValueError(f"Unexpected or missing keys: {obj.keys() ^ example.keys()}")
            for key in example:
                check_keys(obj[key], example[key])
    check_keys(config, schema)
    out = local(config["output"])
    if ROOT / "work" not in out.parents:
        raise ValueError("Set output to a subdirectory of work/")
    frame = pd.read_csv(local(config["inputs"]["compounds"]))
    with np.load(local(config["models"]["molecular"])) as mol:
        tasks = mol["tasks"].tolist()
        assert frame.inchikey.is_unique and len(tasks) == 12
        assert frame.groupby("scaffold", dropna=False).partition.nunique().max() == 1
        np.testing.assert_array_equal(frame.inchikey, mol["ids"])
        for split in ("train", "valid", "test"):
            np.testing.assert_array_equal(frame.index[frame.partition == split], mol[split])
        if mode == "replay":
            scores = replay(config, frame, mol, tasks)
        else:
            from refit import fit
            frame, scores = fit(config, frame, mol, tasks, local)
    out.mkdir(exist_ok=True, parents=True)
    if mode == "replay":
        intervals(config["bootstrap"], frame[frame.partition == "test"], tasks, scores, out)
    report(frame, tasks, scores, out)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{mode} completed in {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
