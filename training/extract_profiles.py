"""Extract only the bio MCF7 profiles from the source aggregate."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.experimental import read_elem
from matplotlib import pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def load_lincs(path, cohort):
    with h5py.File(path, "r") as source:
        obs = read_elem(source["obs"])
        var = read_elem(source["var"])
        mask = (
            obs["cell_id"].isin(cohort["cells"])
            & obs["pert_type"].eq("trt_cp")
            & pd.to_numeric(obs["pert_time"], errors="coerce").eq(cohort["exposure_time_hours"])
            & pd.to_numeric(obs["pert_dose"], errors="coerce").between(*cohort["dose_window_um"])
            & obs["pert_time_unit"].eq("h")
            & obs["pert_dose_unit"].eq("um")
        )
        positions = np.flatnonzero(mask)
        landmarks = pd.to_numeric(var["pr_is_lm"]).eq(1).to_numpy()
        genes = var.index[landmarks].astype(str).tolist()
        if len(genes) != 978 or len(set(genes)) != 978 or len(positions) < 51:
            raise ValueError(f"Expected 978 unique landmarks and >=51 profiles, found {len(genes)}, {len(positions)}")
        matrix = source["obsm/X_centered"]
        if matrix.shape != (len(obs), len(var)):
            raise ValueError("X_centered does not align with obs and var")
        values = np.empty((len(positions), len(genes)), dtype=np.float64)
        for start in range(0, len(positions), 256):
            rows = positions[start:start + 256]
            values[start:start + len(rows)] = matrix[rows, :][:, landmarks]
    selected = obs.iloc[positions].copy()
    if not selected.index.is_unique or not np.isfinite(values).all():
        raise ValueError("Nonunique LINCS sample IDs or nonfinite expression")
    return selected, values, genes



parser = argparse.ArgumentParser()
parser.add_argument('h5ad')
parser.add_argument('compound_info')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
out = root/'work/profiles/MCF7'
out.mkdir(parents=True,exist_ok=True)
obs,x,genes = load_lincs(args.h5ad,dict(cells=['MCF7'],exposure_time_hours=24,dose_window_um=[9,11]))
mapping = pd.read_table(args.compound_info,usecols=['pert_id','inchi_key'],dtype=str)
mapping['inchikey']=mapping.inchi_key.str.split('-').str[0]
mapping=mapping[mapping.pert_id.isin(obs.pert_id)].dropna()
assert mapping.groupby('pert_id').inchikey.nunique().max()==1
keys=obs.pert_id.astype(str).map(mapping.drop_duplicates('pert_id').set_index('pert_id').inchikey)
rows=pd.read_csv(root/'data/shared/single/compound_metadata.csv')
mask=keys.isin(rows.inchikey)
meta=obs.loc[mask,['pert_id','cell_id','pert_time','pert_dose','batch_id']].copy()
meta['inchikey']=keys[mask]
meta['batch_id']=meta.batch_id.astype('string').replace('unknown','').fillna('')
assert set(meta.inchikey)==set(rows.inchikey)
np.testing.assert_array_equal(genes,pd.read_table(root/'data/bio/gene_order.tsv').gene_id.astype(str))
meta.to_csv(out/'profile.csv',index_label='profile')
np.savez_compressed(out/'centered.npz',profile=meta.index.to_numpy(str),genes=np.array(genes),x=x[mask])
print(meta.shape)
