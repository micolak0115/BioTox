from pathlib import Path
import sys
sys.path.insert(0,'training')
from full_oof_lincs import FrozenComBat
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
w=Path('data/bio/profiles')
out=Path('work/context')
out.mkdir(parents=True,exist_ok=True)
h=pd.read_csv(w/'HEPG2/profile.csv')
m=pd.read_csv('data/bio/profiles/MCF7/profile.csv')
co=pd.read_csv('data/shared/oof/cohort.csv')
t=pd.read_csv('data/chem/tox21_smiles.csv').dropna(subset=['inchikey']).drop_duplicates('inchikey')
ids=set(h.loc[h.pert_dose.between(9,11),'inchikey'])&set(m.loc[m.pert_dose.between(9,11),'inchikey'])&set(t.inchikey)
print('matched',len(ids),len(ids-set(co.inchikey)))
assert ids<=set(co.inchikey)
co=co[co.inchikey.isin(ids)].set_index('inchikey')
tasks=co.columns[1:13].tolist()
print(tasks)
p=pd.read_csv('predictions/oof.csv.gz',float_precision='round_trip')
p=p[p.inchikey.isin(ids)].dropna(subset=['y'])[['inchikey','task','fold','y','Chem']].copy()
for name,meta,x in [('HepG2',h,np.load(w/'HEPG2/centered.npz')['x']),('HepG2_exact10',h,np.load(w/'HEPG2/centered.npz')['x']),('MCF7_exact10',m,np.load('data/bio/profiles/MCF7/centered.npz')['x']),('MCF7',m,np.load('data/bio/profiles/MCF7/centered.npz')['x'])]:
 keep=meta.inchikey.isin(ids)&meta.pert_dose.between(9,11)
 if name.endswith('_exact10'):keep &= meta.pert_dose.eq(10)
 x=x[keep]; meta=meta[keep]
 print(name,len(meta),meta.inchikey.nunique())
 batches=meta.batch_id.fillna('').replace('unknown','').to_numpy(str)
 keys=meta.inchikey.to_numpy(str)
 for f in range(5):
  tr=co[~co.fold.isin([f,(f+1)%5])]
  te=co[co.fold==f]
  assert set(tr.scaffold).isdisjoint(te.scaffold)
  mask=np.isin(keys,tr.index)
  z=FrozenComBat.fit(x[mask],batches[mask]).apply(x,batches)
  z=pd.DataFrame(z,index=keys).groupby(level=0).median()
  scaler=StandardScaler().fit(z.loc[tr.index])
  X=scaler.transform(z.loc[tr.index]).astype('float32')
  T=scaler.transform(z.loc[te.index]).astype('float32')
  va=co[co.fold==(f+1)%5]
  V=scaler.transform(z.loc[va.index]).astype('float32')
  c=np.load(f'data/chem/oof/fold_{f}/chemical.npz')
  chem=pd.DataFrame(c['Chem'],index=c['ids'],columns=c['tasks'])
  assert set(va.index)<=set(c['ids'][c['valid']])
  from scipy.special import logit,expit
  for a in tasks:
   ok=tr[a].notna()
   model=LogisticRegression(C=.001,solver='liblinear',tol=1e-6,max_iter=5000,random_state=11).fit(X[ok],tr.loc[ok,a])
   pred=pd.Series(model.predict_proba(T)[:,1],index=te.index)
   sel=(p.fold==f)&(p.task==a)
   p.loc[sel,name+'_bio']=p.loc[sel,'inchikey'].map(pred)
   if name.endswith('_exact10'):continue
   valid=va[a].notna()
   for key,q,tst in [('Chem',chem.loc[va.index,a].values,p.loc[sel,'Chem'].values),(name,.75*chem.loc[va.index,a].values+.25*model.predict_proba(V)[:,1],.75*p.loc[sel,'Chem'].values+.25*p.loc[sel,name+'_bio'].values)]:
    from sklearn.metrics import precision_recall_curve
    pr,rec,t=precision_recall_curve(va.loc[valid,a],q[valid])
    p.loc[sel,key+"_cut"]=t[np.argmax(2*pr[:-1]*rec[:-1]/np.maximum(1e-15,pr[:-1]+rec[:-1]))]
    fit=LogisticRegression(C=1,tol=1e-10,max_iter=2000).fit(logit(q[valid].clip(1e-12,1-1e-12))[:,None],va.loc[valid,a])
    p.loc[sel,key+'_cal']=fit.predict_proba(logit(tst.clip(1e-12,1-1e-12))[:,None])[:,1] if fit.coef_[0,0]>0 else va[a].mean()
 p[name+'_fusion']=.75*p.Chem+.25*p[name+'_bio']
assert not p.isna().any().any()
p.to_csv(out/'matched_oof_predictions.csv',index=False)
