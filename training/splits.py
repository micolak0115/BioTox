"""Regenerate the primary scaffold split and check the exclusion of chemical-only compounds."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from stage1 import splitter

root = Path(__file__).resolve().parents[1]
chem = root/'data/chem'
profiles = root/'data/bio/profiles'
tasks = np.load(root/'data/bio/single/fit_data.npz')['tasks'].tolist()
raw = pd.read_csv(chem/'tox21_smiles.csv',usecols=['inchikey','smiles_canon',*tasks])
raw['inchikey'] = raw.inchikey.map(splitter.ik_skeleton)
indexed = raw.dropna(subset=['inchikey']).drop_duplicates('inchikey').set_index('inchikey')
meta = pd.read_csv(profiles/'MCF7/profile.csv')
mapping = pd.read_table(profiles/'compoundinfo_beta.txt',dtype={'pert_id':str}).set_index('pert_id').inchi_key.to_dict()
keys = meta.pert_id.map(mapping).map(splitter.ik_skeleton)
np.testing.assert_array_equal(keys,meta.inchikey)
matched = indexed.loc[sorted(set(keys))].reset_index()
bio,train_ids,counts = splitter.build_cohort_split(
    matched,indexed,tasks,frac_valid=.2,frac_test=.2,n_trials=10000,seed=1,
    min_valid_pos=5,min_test_pos=5)
assert counts==json.loads((chem/'manifest.json').read_text())['split_counts']
rows = pd.read_csv(root/'data/shared/single/compound_metadata.csv')
for part in ['train','valid','test']:
    bio_set = getattr(bio,part)
    assert set(bio_set.inchikey)==set(rows.inchikey[rows.partition==part])
    frame = indexed.loc[sorted(train_ids)].reset_index() if part=='train' else bio_set
    ref = pd.read_csv((chem/'single' if part == 'train' else root/'data/shared/single')/f'split_{part}.csv')
    pd.testing.assert_frame_equal(frame[ref.columns],ref,check_dtype=False)
excluded = indexed.loc[~indexed.index.isin(set(matched.inchikey)|train_ids)].copy()
excluded['scaffold'] = excluded.smiles_canon.map(splitter.get_scaffold)
held = rows[rows.partition!='train'].set_index('scaffold').partition.to_dict()
excluded['conflict_with'] = excluded.scaffold.map(held).fillna('invalid_scaffold')
assert excluded.loc[excluded.conflict_with=='invalid_scaffold','scaffold'].isna().all()
print(excluded.conflict_with.value_counts())
out = root/'work'
out.mkdir(exist_ok=True)
excluded.to_csv(out/'excluded.csv',index_label='inchikey')
print('PASS',counts)
