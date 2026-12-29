"""Check publication tables and matched-context screening against local inputs."""
import re
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
tables = root / "tables"
for kind, main_count, supplement_count in (("Figure", 5, 6), ("Table", 0, 9)):
    for prefix, count in (("", main_count), ("S", supplement_count)):
        for number in range(1, count + 1):
            name = f"{kind}_{prefix}{number:02d}"
            folder = root / (kind.lower() + "s") / name
            source = "draw.py" if kind == "Figure" else name + ".tex"
            assert any(p.is_file() and p.stat().st_size for p in (folder / "source_data").glob("*")), name
            paths = [folder / "script" / source, folder / (name + ".pdf")]
            paths.extend(folder / f"{name}.{ext}" for ext in ("png", "eps", "tiff"))
            for path in paths:
                assert path.is_file() and path.stat().st_size, path
print("PASS. Numbered figure and table packages.")
diagnostic = runpy.run_path(str(root / "figures/Figure_S01/script/draw.py"))
diagnostic["load_data"]()
print("PASS. Paired LINCS scores and batch associations for PCs 1, 2 and 5.")
context = root / "experiments/context"
assign = pd.read_csv(root / "data/chem/single/compound_assignments.csv")
bio = pd.read_csv(root / "data/shared/single/compound_metadata.csv")
oof = pd.read_csv(context / "matched_oof_predictions.csv", float_precision="round_trip")
matched = bio[bio.inchikey.isin(oof.inchikey)]
counts = pd.concat(pd.read_csv(tables / f"Table_S0{i}/source_data/counts.csv") for i in (2, 3, 4)).set_index(["table", "task", "split"])
tasks = list(bio.columns[2:14])
assert len(oof) == 6784 and oof.inchikey.nunique() == 694
assert not oof.duplicated(["inchikey", "task"]).any()
assert len(counts) == 144 and counts.index.is_unique
for number, frame in enumerate((assign, bio, matched), 2):
    assert frame.inchikey.is_unique
    assert frame.groupby("scaffold", dropna=False).partition.nunique().max() == 1
    tex = (tables / f"Table_S0{number}/script/Table_S0{number}.tex").read_text()
    for task in tasks:
        values = []
        for part in ["pool", "train", "valid", "test"]:
            sub = frame if part == "pool" else frame[frame.partition == part]
            y = sub[task]
            v = [y.count(), y.eq(1).sum(), y.eq(0).sum(), y.isna().sum()]
            assert v == counts.loc[(number, task, part)].tolist()
            values.extend(v)
        key = task[3:].replace("gamma", r"$\gamma$")
        assert " & ".join([key] + [f"{x:,}" for x in values]) + r" \\" in tex
contexts = pd.read_csv(root / "data/shared/single/matched_contexts.csv").set_index("inchikey")
assert contexts.index.is_unique
pd.testing.assert_series_equal(contexts.partition.sort_index(),
                               matched.set_index("inchikey").partition.sort_index())
for cell in ("MCF7", "HepG2"):
    meta = pd.read_csv(root / f"data/bio/profiles/{cell.upper()}/profile.csv")
    counts_by_id = meta.loc[meta.pert_dose.between(9, 11), "inchikey"].value_counts()
    np.testing.assert_array_equal(counts_by_id.loc[contexts.index], contexts[f"n_profiles_{cell}"])
print("PASS. 144 assay and partition rows across Tables S2–S4.")

metadata = pd.read_csv(tables / "Table_S01/source_data/context.csv")
assert len(metadata) == 24 and not metadata.duplicated(["task", "LINCS"]).any()
assert metadata.loc[metadata.task == "SR-ATAD5", "hours"].tolist() == [16, 16]
gap = (metadata.hours - metadata.duration).abs()
np.testing.assert_array_equal(metadata.time, np.select([gap == 0, gap <= 8], [2, 1]))
np.testing.assert_array_equal(metadata.score, metadata.cell + metadata.time + metadata.mechanism)
assert metadata.score.between(0, 5).all()
summary = tables / "Table_S09/script"
builder = runpy.run_path(str(summary / "build_summary.py"))
assert builder["render"]() == (summary / "Table_S09.tex").read_text()
pd.testing.assert_frame_equal(builder["MATCHED"], pd.read_csv(context / "matched_assay_ap.csv", float_precision="round_trip"))
primary = builder["PRIMARY"]
for row in pd.read_table(root / "experiments/fusion/single/macro_metrics.tsv").itertuples():
    np.testing.assert_allclose(primary.loc[(row.model, row.split), row.scope], row.AP, atol=1e-10, rtol=0)
print("PASS. Context scores and fusion performance.")

screen = pd.read_csv(context / "matched_screening.csv")
for (percent, model), data in screen.groupby(["q", "model"]):
    selected = hits = expected = 0
    for (_, _), g in oof.groupby(["task", "fold"]):
        k = int(np.ceil(len(g) * percent / 100))
        selected += k
        hits += g.nlargest(k, model).y.sum()
        expected += k * g.y.mean()
    ref = data[data.task == "All"].iloc[0]
    np.testing.assert_allclose([selected, hits, hits/selected, hits/oof.y.sum(), hits/expected],
                               [ref.selected, ref.hits, ref.precision, ref.recall, ref.EF])
print("PASS. Matched OOF screening at all three depths.")

documents = [root / "README.md"]
for folder in ("data", "docs", "experiments", "figures", "models", "pipeline", "scripts", "tables", "training"):
    documents.extend((root / folder).rglob("*.md"))
for p in documents:
    for link in re.findall(r"\]\(([^)]+)\)", p.read_text()):
        if "://" not in link and not link.startswith("#"):
            assert (p.parent / link.split("#")[0]).exists(), (p, link)
