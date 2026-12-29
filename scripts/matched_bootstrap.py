import pandas as pd,numpy as np
from pathlib import Path
w=Path('experiments/context')
out=Path('work/context')
out.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(w/'matched_oof_predictions.csv',float_precision='round_trip').merge(pd.read_csv('data/shared/oof/cohort.csv')[['inchikey','scaffold','fold']],on=['inchikey','fold'],validate='m:1')
assert len(d)==6784 and d.groupby('scaffold').fold.nunique().max()==1
d['i'],sc=pd.factorize(d.scaffold)
weights=np.random.default_rng(1223).multinomial(len(sc),np.ones(len(sc))/len(sc),2000)
scores=[]
for col in ['Chem','HepG2_fusion','MCF7_fusion']:
 vals=[]
 for _,g in d.groupby('task'):
  g=g.sort_values(col,ascending=False)
  end=np.r_[np.diff(g[col])!=0,True]
  n=weights[:,g.i]
  pos=n*g.y.to_numpy()
  tp=pos.cumsum(axis=1)[:,end];total=n.cumsum(axis=1)[:,end]
  vals.append((tp/np.maximum(total,1)*np.diff(tp,axis=1,prepend=0)).sum(axis=1)/tp[:,-1])
 scores.append(np.array(vals))
c,h,m=scores
rows=[]
for label,a in [('M-C',m-c),('H-C',h-c),('H-M',h-m)]:
 for t,v in zip(sorted(d.task.unique())+['Overall','NR','SR'],list(a)+[a.mean(0),a[:7].mean(0),a[7:].mean(0)]):
  rows.append([label,t,*np.nanpercentile(v,[2.5,97.5]),np.isfinite(v).sum()])
pd.DataFrame(rows,columns=['contrast','task','lo','hi','valid']).to_csv(out/'matched_bootstrap_intervals.csv',index=False)
