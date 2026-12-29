"""Fit the no-covariate ComBat transform on in-split training profiles and audit Gene978."""
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from full_oof_lincs import FrozenComBat

root = Path(__file__).resolve().parents[1]
data = root/'data'
meta = pd.read_csv(data/'bio/profiles/MCF7/profile.csv',keep_default_na=False)
source = np.load(data/'bio/profiles/MCF7/centered.npz')
np.testing.assert_array_equal(meta.profile,source['profile'])
x = source['x']
batches = meta.batch_id.to_numpy(str)
ids = meta.inchikey.to_numpy(str)
out = root/'work/preprocessed'
out.mkdir(exist_ok=True, parents=True)
for name in ['bio']+[f'fold_{i}' for i in range(5)]:
    bio = name=='bio'
    ref = np.load(data/'bio/single/fit_data.npz' if bio else data/'bio/oof'/name/'base.npz')
    tr = ref['train']
    mask = np.isin(ids,ref['ids'][tr])
    combat = FrozenComBat.fit(x[mask],batches[mask])
    adjusted = combat.apply(x,batches)
    aggregated = pd.DataFrame(adjusted).groupby(ids).median().loc[ref['ids']].to_numpy()
    if bio:
        aggregated = aggregated.astype(np.float32)
    scaler = StandardScaler().fit(aggregated[tr])
    values = scaler.transform(aggregated).astype('float32')
    print(name, 'maximum standardized error', abs(values-ref['bio']).max(),flush=True)
    np.testing.assert_allclose(aggregated,ref['bio_original' if bio else 'adjusted_expression'],atol=1e-6)
    np.testing.assert_allclose(values,ref['bio'],atol=1e-6)
    joblib.dump(dict(combat=combat,scaler=scaler),out/(name+'.joblib'))
    np.savez_compressed(out/(name+'.npz'),ids=ref['ids'],bio=values,adjusted_expression=aggregated)
