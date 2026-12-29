"""Compute the principal results directly from the two reviewer CSVs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training'))
from bootstrap import weighted_ap_batch

read = lambda name: pd.read_csv(ROOT/'predictions'/name,float_precision='round_trip')
data = read('shared.csv.gz')
assert not data.duplicated(['inchikey','task']).any()
labels = data.pivot(index='inchikey',columns='task',values='y')
test = data[data.partition=='test']
assert len(test)==302*12
ids = test.inchikey.drop_duplicates()
tasks = test.task.drop_duplicates()
scaffolds = pd.read_csv(ROOT/'data/shared/single/compound_metadata.csv').set_index('inchikey').loc[ids,'scaffold']
group,unique = pd.factorize(scaffolds)
weights = np.random.default_rng(20261214).multinomial(
    len(unique),np.ones(len(unique))/len(unique),size=2000)[:,group]
names = ['Ensemble_top5','Multiview_top3','Bio_L2','Main_Early_L1','Main_Residual_MLP',
         'Main_Late_L2','Main_Late_L2_Shuffle']
frames = {t:test[test.task==t].set_index('inchikey').loc[ids] for t in tasks}
draws = {}
results = []
for name in names:
    per_task = []
    resamples = []
    for t,frame in frames.items():
        mask = frame.y.notna().to_numpy()
        y = frame.y.to_numpy()[mask]
        p = frame[name].to_numpy()[mask]
        per_task.append(average_precision_score(y,p))
        resamples.append(weighted_ap_batch(y,p,weights[:,mask]))
    draws[name] = np.column_stack(resamples)
    results.append([name,np.mean(per_task[:7]),np.mean(per_task[7:]),np.mean(per_task)])
scores = pd.DataFrame(results,columns=['model','NR','SR','ALL']).set_index('model')
print(scores.round(6).to_string())
for name,comparison in [('Ensemble_top5','CommonTop5'),('Main_Late_L2_Shuffle','Shuffle')]:
    delta = (draws['Main_Late_L2']-draws[name]).mean(1)
    valid = delta[np.isfinite(delta)]
    low,high = np.quantile(valid,[.025,.975])
    change = scores.loc['Main_Late_L2','ALL']-scores.loc[name,'ALL']
    print(f'Late L2 minus {name}  {change:+.6f}  95% CI [{low:.6f}, {high:.6f}]  {len(valid)} draws')
    if (ROOT/'experiments/fusion/single/contrasts.tsv').exists():
        archive = pd.read_table(ROOT/'experiments/fusion/single/contrasts.tsv').set_index(['model','contrast','scope'])
        ref = archive.loc[('Main_Late_L2',comparison,'ALL')]
        np.testing.assert_allclose([change,low,high,len(valid)],ref[['delta_AP','ci95_low','ci95_high','n_valid_draws']].to_numpy(float),atol=1e-10,rtol=0)

oof = read('oof.csv.gz').dropna(subset=['y'])
assert len(oof)==14813 and not oof.duplicated(['inchikey','task']).any()
np.testing.assert_array_equal(labels.stack().reindex(oof.set_index(['inchikey','task']).index),oof.y)
for name in ['Chem','Late_L2']:
    call = oof[name]>=oof[name+'_threshold']
    np.testing.assert_array_equal(call,oof[name+'_call'])
    print(f'{name}  positive-class F1 across observed pairs  {f1_score(oof.y,call):.6f}')
print(oof.event.value_counts().to_string())
