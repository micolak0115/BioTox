from pathlib import Path
import numpy as np,pandas as pd,sys,json,joblib,tempfile
from scipy.special import logit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as ap
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,'training')
from full_oof_lincs import FrozenComBat
import heads as S
S.torch.set_num_threads(1)
out=Path('work/context')
out.mkdir(parents=True,exist_ok=True)
h=Path('data/bio/profiles')
o=pd.read_csv('experiments/context/matched_oof_predictions.csv')
def transform(cell,keys,tr,raw=False):
 folder=h/cell.upper()
 m,x=pd.read_csv(folder/'profile.csv'),np.load(folder/'centered.npz')['x']
 keep=m.inchikey.isin(keys)&m.pert_dose.between(9,11)
 m=m[keep];x=x[keep]
 batches=m.batch_id.fillna('').replace('unknown','').to_numpy(str)
 mask=m.inchikey.isin(keys[tr]).to_numpy()
 z=FrozenComBat.fit(x[mask],batches[mask]).apply(x,batches)
 z=pd.DataFrame(z,index=m.inchikey).groupby(level=0).median().loc[keys].to_numpy()
 if raw:return z
 return StandardScaler().fit(z[tr]).transform(z).astype('float32')
cells=['MCF7','HepG2']
def single():
 a=np.load('experiments/chemical/single/predictions.npz')
 meta=pd.read_csv('data/shared/single/compound_metadata.csv')
 np.testing.assert_array_equal(a['ids'],meta.inchikey)
 sub=meta.inchikey.isin(o.inchikey).to_numpy()
 meta=meta[sub];keys=meta.inchikey.to_numpy()
 assert len(keys)==694 and meta.groupby('scaffold',dropna=False).partition.nunique().max()==1
 tasks=a['tasks']; y=meta[tasks].to_numpy()
 tr,va,te=[np.where(meta.partition==p)[0] for p in ['train','valid','test']]
 print(len(tr),len(va),len(te))
 base={n:a[n][sub] for n in a.files[5:] if n not in ['GraphMVP','ChemBERTa']}
 chem=base['Ensemble_top5'];offset=logit(chem.clip(1e-7,1-1e-7));zero=np.zeros_like(offset)
 cfg=json.load(open('experiments/fusion/single/selection_lock.json'))['selected']
 old=joblib.load('experiments/chemical/single/concat_top3.joblib')
 parts=[]
 for n,sc in zip(old['members'],old['scalers']):
  f=np.load('models/tox21_trained/'+('GraphMVP_finetuned.npz' if n=='GraphMVP_finetuned' else n+'/features.npz'))
  np.testing.assert_array_equal(f['ids'],a['ids'])
  z=f['embedding'][sub]
  parts.append(sc.transform(z) if sc is not None else z)
 chemx=np.column_stack(parts).astype('float32')
 print(chemx.shape)
 rows=[]
 for cell in cells:
  b=transform(cell,keys,tr)
  sh=b.copy();rng=np.random.default_rng(11)
  for idx in [tr,va,te]: sh[idx]=b[rng.permutation(idx)]
  scores=base.copy()
  for fam in ['L1','L2','MLP']:
   for kind,x,off in [('Bio',b,zero),('Shuffle',sh,zero),('Early',np.column_stack([chemx,b]),zero),('Residual',b,offset)]:
    k=('Bio' if kind in ['Bio','Shuffle'] else 'Main_'+kind)+'_'+fam
    c=cfg[k]
    with tempfile.TemporaryDirectory() as tmp:
     model=S.fit_cfg(c['config'],x[tr],y[tr],x[va],y[va],off[tr],off[va],'ALL',tasks,Path(tmp),k,c['epochs'])
     scores[kind+'_'+fam]=S.predict(model,x,off)
    print(cell,kind,fam)
   w=cfg['Main_Late_'+fam]['chem_weight']
   scores['Late_'+fam]=w*chem+(1-w)*scores['Bio_'+fam]
  for split,idx in [('valid',va),('test',te)]:
   for j,t in enumerate(tasks):
    ids=idx[np.isfinite(y[idx,j])]
    for name,q in scores.items():
     rows.append([cell,split,t,name,len(ids),int(y[ids,j].sum()),ap(y[ids,j],q[ids,j])])
  pd.DataFrame(rows,columns='cell split task model n active AP'.split()).to_csv(out/'matched_assay_ap.csv',index=False)

if __name__ == '__main__':
 single()
