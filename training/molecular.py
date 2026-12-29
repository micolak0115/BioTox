"""Validation-ranked chemical ensemble and multiview capacity sensitivity."""
import json
import os
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
RUN=HERE=Path(os.environ.get('CHEM_VIEWS', ROOT/'models/tox21_trained'))
OUT=ROOT/'work/experiments/chemical/single'
OUT.mkdir(parents=True,exist_ok=False)
BASE=ROOT/'data/bio'
d=np.load(BASE/'single/fit_data.npz')
rows=pd.read_csv(ROOT/'data/shared/single/compound_metadata.csv')
assert np.array_equal(rows.inchikey,d['ids'])
tasks=d['tasks'].tolist()
y=rows[tasks].to_numpy(float)
tr,va,te=[d[k] for k in ('train','valid','test')]
assert [len(tr),len(va),len(te)]==[906,302,302]
views={};pred={}
for name in ['ECFP4','GCN','GAT','GIN','GraphSAGE']:
    z=np.load(RUN/name/'features.npz')
    np.testing.assert_array_equal(z['ids'],d['ids'])
    views[name]=z['embedding'];pred[name]=expit(z['logits'])
z=np.load(HERE/'Chemprop_bio.npz')
np.testing.assert_array_equal(z['ids'],d['ids'])
views['Chemprop']=z['embedding'];pred['Chemprop']=z['probability']

def ap(p,indices):
    result=[]
    for j in range(12):
        mask=np.isfinite(y[indices,j])
        assert len(np.unique(y[indices,j][mask]))==2
        q=p[indices,j][mask]
        assert np.isfinite(q).all()
        result.append(average_precision_score(y[indices,j][mask],q))
    return np.array(result)

pool=list(views)
for family in ['GraphMVP','ChemBERTa']:
    name=family+'_finetuned'
    z=np.load(HERE/(name+'.npz'))
    np.testing.assert_array_equal(z['ids'],d['ids'])
    views[name]=z['embedding'];pred[name]=z['probability']
    pool.append(name)
ranking=sorted(pool,key=lambda name:(-ap(pred[name],va).mean(),name))
assert {'GraphMVP_finetuned','ChemBERTa_finetuned'} <= set(ranking)
assert not {'GraphMVP','ChemBERTa'} & set(ranking)
validation_ranking=[dict(model=name,validation_macro_ap=float(ap(pred[name],va).mean())) for name in ranking]
(OUT/'view_ranking.json').write_text(json.dumps(validation_ranking,indent=2))
records=[];grid=[];all_predictions={}
def record(name,p,kind,k=1,members=None,head='original'):
    scores=ap(p,te)
    v=ap(p,va)
    nr=np.array([t.startswith('NR-') for t in tasks])
    records.append(dict(model=name,kind=kind,k=k,members=';'.join(members or [name]),head=head,
        validation_macro_ap=v.mean(),**dict(zip(tasks,scores)),NR_macro=scores[nr].mean(),
        SR_macro=scores[~nr].mean(),ALL_macro=scores.mean()))
    all_predictions[name]=p
for name in sorted(views):
    record(name,pred[name],'individual')
for k in range(1,len(ranking)+1):
    members=ranking[:k]
    ensemble=np.mean([pred[n] for n in members],axis=0)
    record(f'Ensemble_top{k}',ensemble,'ensemble',k,members)
    cache=OUT/f'concat_top{k}.joblib'
    start=time.perf_counter()
    # Continuous embedding blocks are scaled on bio training compounds only.
    blocks=[];scalers=[]
    for name in members:
        if name=='ECFP4':
            blocks.append(views[name]);scalers.append(None)
        else:
            scaler=StandardScaler().fit(views[name][tr])
            blocks.append(scaler.transform(views[name]));scalers.append(scaler)
    x=np.column_stack(blocks).astype(np.float64)
    if cache.exists():
        fitted=joblib.load(cache)
        assert fitted['members']==members
    else:
        best=-np.inf
        trials=[]
        for penalty in ['l1','l2']:
            for c in [.001,.01,.1,1.]:
                heads=[];p=np.zeros((len(y),12))
                for j in range(12):
                    observed=np.isfinite(y[tr,j])
                    model=LogisticRegression(penalty=penalty,C=c,solver='liblinear',
                        max_iter=3000,tol=1e-5,random_state=1).fit(x[tr][observed],y[tr,j][observed])
                    if model.n_iter_[0]>=3000:
                        raise RuntimeError('Concat head failed to converge')
                    p[:,j]=model.predict_proba(x)[:,1];heads.append(model)
                score=float(ap(p,va).mean())
                trials.append(dict(k=k,penalty=penalty,C=c,validation_macro_ap=score))
                if score>best:
                    best=score
                    fitted=dict(members=members,penalty=penalty,C=c,heads=heads,scalers=scalers,
                                probability=p,trials=trials)
        fitted['seconds']=time.perf_counter()-start
        joblib.dump(fitted,cache,compress=3)
    grid.extend(fitted['trials'])
    record(f'Multiview_top{k}',fitted['probability'],'multiview',k,members,
           f"{fitted['penalty']} C={fitted['C']}")
    pd.DataFrame(records).to_csv(OUT/'main_table.tsv',sep='\t',index=False)
    pd.DataFrame(grid).to_csv(OUT/'concat_tuning.tsv',sep='\t',index=False)
    print('Finished k',k,flush=True)
table=pd.DataFrame(records)
choices={}
for kind in ['ensemble','multiview']:
    block=table[table.kind==kind]
    selected=block.sort_values(['validation_macro_ap','k'],ascending=[False,True]).iloc[0]
    full=block[block.k==len(ranking)].iloc[0]
    choices[kind]=dict(validation_selected=selected.model,selected_k=int(selected.k),
        full_model=full.model,full_test_best=bool(full.ALL_macro==block.ALL_macro.max()),
        test_winner_descriptive=block.loc[block.ALL_macro.idxmax(),'model'])
(OUT/'selection.json').write_text(json.dumps(choices,indent=2))
np.savez_compressed(OUT/'predictions.npz',ids=d['ids'],tasks=d['tasks'],train=tr,valid=va,test=te,**all_predictions)
# A single manuscript table includes every individual model and every k.
columns=['model','validation_macro_ap']+tasks+['NR_macro','SR_macro','ALL_macro']
with (OUT/'main_table.md').open('w') as out:
    out.write('| '+' | '.join(columns)+' |\n')
    out.write('| '+' | '.join(['---']*len(columns))+' |\n')
    for _,row in table.iterrows():
        out.write('| '+' | '.join(str(row[c]) if c=='model' else f'{row[c]:.3f}' for c in columns)+' |\n')
print(json.dumps(choices,indent=2),flush=True)
