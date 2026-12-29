"""Add all L1/L2/MLP learners for measured, shuffled and train-only PCA123 Bio."""
import importlib.util
import os
# Match archived float32 PCA and downstream features.
for library in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[library]='1'
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'work/experiments/bio/single/pca'
HERE.mkdir(parents=True,exist_ok=True)
BASE=ROOT/'data/bio'
d=np.load(BASE/'single/fit_data.npz');rows=pd.read_csv(ROOT/'data/shared/single/compound_metadata.csv');tasks=d['tasks']
y=rows[tasks].to_numpy();tr,va,te=[d[k] for k in ['train','valid','test']]
state=joblib.load(HERE/'PC123_L2.joblib')
x=state['scaler'].transform(state['pca'].transform(d['bio'])).astype(np.float32)
records=[];trials=[]
def record(name,p,head):
    r=dict(model=name,kind='bio',head=head)
    for part,indices in [('valid',va),('test',te)]:
        scores=[]
        for j,task in enumerate(tasks):
            observed=np.isfinite(y[indices,j]);score=average_precision_score(y[indices,j][observed],p[indices,j][observed]);scores.append(score)
            if part=='test':r[task]=score
        if part=='valid':r['validation_macro_ap']=float(np.mean(scores))
    records.append(r)
record('Bio_PC123_L2',np.load(HERE/'PC123_predictions.npz')['probability'],'L2')
best=-np.inf
for c in [.0001,.001,.01,.1,1.]:
    p=np.zeros_like(y);heads=[]
    for j in range(12):
        observed=np.isfinite(y[tr,j])
        model=LogisticRegression(penalty='l1',C=c,solver='liblinear',tol=1e-6,max_iter=5000,random_state=11).fit(x[tr][observed],y[tr,j][observed]);heads.append(model)
        if model.n_iter_[0]>=5000:raise RuntimeError('L1 head convergence failure')
        p[:,j]=model.predict_proba(x)[:,1]
    score=np.mean([average_precision_score(y[va,j][np.isfinite(y[va,j])],p[va,j][np.isfinite(y[va,j])]) for j in range(12)])
    trials.append(dict(head='L1',C=c,valid_AP=score))
    if score>best:best=score;best_p=p.copy();best_heads=heads;best_c=c
record('Bio_PC123_L1',best_p,'L1')
np.savez_compressed(HERE/'PC123_L1_predictions.npz',ids=d['ids'],tasks=tasks,probability=best_p)
joblib.dump(dict(heads=best_heads,C=best_c),HERE/'PC123_L1.joblib',compress=3)
import torch
from torch import nn
torch.set_num_threads(2)
zero=np.zeros_like(y)
def train_mlp(width, seed):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(123,width),nn.ReLU(),nn.Dropout(.5),nn.Linear(width,12))
    nn.init.normal_(net[-1].weight,std=.001);nn.init.zeros_(net[-1].bias)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    xt=torch.tensor(x[tr]);xv=torch.tensor(x[va]);labels=torch.tensor(y[tr],dtype=torch.float32)
    observed=torch.isfinite(labels);best=-np.inf;best_epoch=0;history=[]
    for epoch in range(201):
        if epoch:
            net.train();optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(net(xt)[observed],labels[observed])
            loss.backward();optimizer.step()
        if epoch%5==0 or epoch==1:
            net.eval()
            with torch.no_grad():p=torch.sigmoid(net(xv)).numpy()
            score=float(np.mean([average_precision_score(y[va,j][np.isfinite(y[va,j])],p[:,j][np.isfinite(y[va,j])]) for j in range(12)]))
            history.append(dict(epoch=epoch,validation_macro_ap=score))
            if score>best+1e-8:
                best=score;best_epoch=epoch;state={k:v.detach().clone() for k,v in net.state_dict().items()}
        if epoch>=50 and epoch-best_epoch>=40:break
    net.load_state_dict(state);net.eval()
    with torch.no_grad():p=torch.sigmoid(net(torch.tensor(x))).numpy()
    pd.DataFrame(history).to_csv(HERE/f'PC123_MLP_w{width}_seed{seed}.tsv',sep='\t',index=False)
    return p,dict(width=width,seed=seed,best_epoch=best_epoch,state=state)
best=-np.inf
for width in [32,64]:
    fits=[train_mlp(width,seed) for seed in [11,22,33,44,55]]
    p=np.mean([fit[0] for fit in fits],axis=0)
    score=float(np.mean([average_precision_score(y[va,j][np.isfinite(y[va,j])],p[va,j][np.isfinite(y[va,j])]) for j in range(12)]))
    trials.append(dict(head='MLP',width=width,valid_AP=score))
    if score>best:best=score;best_p=p;best_model=[fit[1] for fit in fits]
record('Bio_PC123_MLP',best_p,'MLP');joblib.dump(best_model,HERE/'PC123_MLP.joblib',compress=3)
np.savez_compressed(HERE/'PC123_MLP_predictions.npz',ids=d['ids'],tasks=tasks,probability=best_p)
for r in records:
    for scope in ['NR','SR']:r[scope+'_macro']=float(np.mean([r[t] for t in tasks if t.startswith(scope+'-')]))
    r['ALL_macro']=float(np.mean([r[t] for t in tasks]))
pd.DataFrame(records).to_csv(HERE/'bio_all_data.tsv',sep='\t',index=False)
(HERE/'PC123_additional_selection.json').write_text(json.dumps(trials,indent=2))
print(pd.DataFrame(records)[['model','NR_macro','SR_macro','ALL_macro']].to_string(index=False))
