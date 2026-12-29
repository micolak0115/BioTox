"""Regenerate paired top-K analyses from the BioTox OOF release."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

here = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=here.parent)
parser.add_argument("--out", type=Path, default=here.parent / "work/screening")
args = parser.parse_args()
root, out = args.root, args.out
out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(root/'predictions/oof.csv.gz', float_precision='round_trip')
names = pd.read_csv(root/'data/shared/oof/cohort.csv').set_index('inchikey').compound
tasks = d.task.unique()
short = [x.split('-',1)[1].replace('gamma','γ') for x in tasks]
assert len(tasks)==12 and d.inchikey.nunique()==1510 and len(d)==1510*12
assert not d.duplicated(['task','inchikey']).any() and d.groupby('inchikey').fold.nunique().max()==1
g = d.dropna(subset=['y']).copy()
assert len(g)==14813 and g.y.isin([0,1]).all() and g.y.sum()==1228
assert np.isfinite(g[['Chem','Late_L2']]).all().all()
events = ['Rescue','New FN','Correction','New FP']
tags = ['Unchanged',*events,'Missing']
colors = ['#edf1f5','#00816e','#a93c68','#316bad','#c75c19','#a8b5c3']
fractions = [5,10,20]
groups = ['task','fold']
for model in ['Chem','Late_L2']:
    g[model+'_rank'] = g.groupby(groups)[model].rank(ascending=False,method='min').astype(int)
n = g.groupby(groups).y.transform('size')
per_fold = []
for p in fractions:
    k = (n*p+99)//100
    c = g.Chem_rank<=k
    l = g.Late_L2_rank<=k
    y = g.y.eq(1)
    code = np.select([y&~c&l,y&c&~l,~y&c&~l,~y&~c&l],[1,2,3,4],0)
    d[f'top{p}'] = 5
    d.loc[g.index,f'top{p}'] = code
    records = g[groups].assign(n=1,active=y,K=k,chem_selected=c,fusion_selected=l,
                               chem_hits=c&y,fusion_hits=l&y)
    for j,ev in enumerate(events,1):
        records[ev] = code==j
    q = records.groupby(groups).agg({col:'first' if col=='K' else 'sum' for col in records if col not in groups})
    assert (q.chem_selected==q.K).all() and (q.fusion_selected==q.K).all()
    q['percent'] = p
    per_fold.append(q.drop(columns=['chem_selected','fusion_selected']).reset_index())
f = pd.concat(per_fold,ignore_index=True)
assert len(f)==180 and f.active.min()>0
a = f.drop(columns='fold').groupby(['percent','task']).sum().reset_index()
s = a.drop(columns='task').groupby('percent').sum()
for frame in (f,a,s):
    frame['delta_hits'] = frame.fusion_hits-frame.chem_hits
    assert (frame.delta_hits==frame.Rescue-frame['New FN']).all()
    assert (frame.delta_hits==frame.Correction-frame['New FP']).all()
    for m,den in [('precision','K'),('recall','active')]:
        for model in ['chem','fusion']:
            frame[model+'_'+m] = frame[model+'_hits']/frame[den]
        frame['delta_'+m+'_pp'] = 100*frame.delta_hits/frame[den]
ratios = list(a.columns[-6:])
macro = a.groupby('percent')[ratios].mean().add_prefix('macro_')
s = s.rename(columns={key:'micro_'+key for key in ratios}).join(macro)
f.to_csv(out/'screening_fold.csv',index=False)
a.to_csv(out/'screening_assay.csv',index=False)
s.to_csv(out/'screening_summary.csv')
detail=d[['inchikey','task','fold','y','top5','top10','top20']].copy()
for p in fractions:
    detail[f'top{p}']=detail[f'top{p}'].map(dict(enumerate(tags)))
detail.to_csv(out/'screening_pair_events.csv.gz',index=False)
print(s.T)
z = d.pivot(index='inchikey',columns='task',values='top10')[tasks].sort_index()
cases=[]
for panel,event in [('D',1),('E',3)]:
    counts=z.eq(event).sum(axis=1)
    selected=counts[counts>0].nlargest(15,keep='first').index
    cases.append(z.loc[selected].replace(dict(enumerate(tags))).assign(panel=panel,compound=names.loc[selected]))
pd.concat(cases).to_csv(out/'screening_cases.csv')

