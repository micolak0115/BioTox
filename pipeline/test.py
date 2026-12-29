"""Check the release and optionally refit all three fixed linear configurations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def check_refit(name, tmp):
    config = json.loads((ROOT / f"pipeline/configs/{name}.json").read_text())
    out = tmp / name
    config["output"] = str(out.relative_to(ROOT))
    path = tmp / "test.json"
    path.write_text(json.dumps(config))
    run("pipeline/run.py", "--config", str(path.relative_to(ROOT)))
    if not config["context"]["matched"]:
        keys = ["inchikey", "partition", "task"]
        expected = pd.read_csv(ROOT / "predictions/shared.csv.gz").set_index(keys)
        actual = pd.read_csv(out / "predictions.csv.gz").set_index(keys).rename(columns={
            "Molecular": "Ensemble_top5", "Early_L1": "Main_Early_L1", "Late_L2": "Main_Late_L2"})
        pd.testing.assert_frame_equal(actual.sort_index(), expected[actual.columns].sort_index(),
                                      atol=1e-10, rtol=0)
    else:
        keys = ["split", "task", "model"]
        expected = pd.read_csv(ROOT / "experiments/context/matched_assay_ap.csv")
        actual = pd.read_csv(out / "assays.csv").rename(columns={"partition": "split"})
        actual["model"] = actual.model.replace("Molecular", "Ensemble_top5")
        subset = expected[(expected.cell == config["context"]["cell"]) & expected.model.isin(actual.model)]
        assert len(actual) == len(subset) == 96
        np.testing.assert_allclose(actual.set_index(keys).sort_index().AP,
                                   subset.set_index(keys).sort_index().AP, atol=1e-10, rtol=0)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Also check CPU refits")
    check_models = parser.parse_args().refit
    for filename in ("check_chemical_inputs", "check_publication", "reproduce"):
        run(f"scripts/{filename}.py")
    if check_models:
        (ROOT / "work").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=ROOT / "work") as tmp:
            for name in ('primary_mcf7_24h_9-11um', 'matched_mcf7_24h_9-11um', 'matched_hepg2_6h_9-11um'):
                check_refit(name, Path(tmp))
    print("PASS. All requested checks completed.")
