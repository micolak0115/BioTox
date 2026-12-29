"""Rank held-out pairs within each assay and fold at matched screening depths."""
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "work/context"
out.mkdir(parents=True, exist_ok=True)
pairs = pd.read_csv(root / "experiments/context/matched_oof_predictions.csv", float_precision="round_trip")
assert len(pairs) == 6784 and not pairs.duplicated(["inchikey", "task"]).any()
groups = pairs.groupby(["task", "fold"])
size = groups.y.transform("size")
active = pairs.y.eq(1)
rows = []
for depth in (5, 10, 20):
    budget = np.ceil(depth * size / 100)
    expected = (active * budget / size).sum()
    baseline = groups.Chem.rank(method="first", ascending=False) <= budget
    for name in ("Chem", "MCF7_fusion", "HepG2_fusion"):
        selected = groups[name].rank(method="first", ascending=False) <= budget
        added = selected & ~baseline
        lost = baseline & ~selected
        for task in ["All", *pairs.task.unique()]:
            mask = pairs.task.eq(task) if task != "All" else pairs.task.notna()
            n = (selected & mask).sum()
            hits = (selected & active & mask).sum()
            rows.append([depth, name, task, n, hits, hits/n, hits/(active & mask).sum(),
                         hits/expected if task == "All" else np.nan,
                         (added & active & mask).sum(), (lost & active & mask).sum(),
                         (lost & ~active & mask).sum(), (added & ~active & mask).sum()])
columns = ["q", "model", "task", "selected", "hits", "precision", "recall", "EF",
           "Rescue", "New FN", "Correction", "New FP"]
pd.DataFrame(rows, columns=columns).to_csv(out / "matched_screening.csv", index=False)
