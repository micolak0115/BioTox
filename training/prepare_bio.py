"""Prepare matched L2 Bio-only rows and train-only PCA123 sensitivity."""
import os
# Match archived float32 PCA and downstream features.
for library in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[library]='1'
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'work/experiments/bio/single/pca'
HERE.mkdir(parents=True,exist_ok=True)
d=np.load(ROOT/'data/bio/single/fit_data.npz')
rows=pd.read_csv(ROOT/'data/shared/single/compound_metadata.csv')
np.testing.assert_array_equal(rows.inchikey,d['ids'])
tasks=d['tasks'];y=rows[tasks].to_numpy();tr,va,te=[d[k] for k in ['train','valid','test']]
pca=PCA(n_components=123,svd_solver='full').fit(d['bio'][tr])
x=pca.transform(d['bio'])
scaler=StandardScaler().fit(x[tr]);x=scaler.transform(x)
trials=[];best=-np.inf
for c in [.0001,.001,.01,.1,1.]:
    p=np.zeros_like(y);models=[]
    for j in range(12):
        mask=np.isfinite(y[tr,j])
        model=LogisticRegression(C=c,penalty='l2',solver='liblinear',max_iter=5000,tol=1e-6,random_state=11).fit(x[tr][mask],y[tr,j][mask])
        if model.n_iter_[0]>=5000:raise RuntimeError('PCA head convergence failure')
        p[:,j]=model.predict_proba(x)[:,1];models.append(model)
    scores=[]
    for j in range(12):
        mask=np.isfinite(y[va,j]);scores.append(average_precision_score(y[va,j][mask],p[va,j][mask]))
    value=float(np.mean(scores));trials.append(dict(C=c,validation_macro_ap=value))
    if value>best:best=value;chosen=c;probability=p.copy();heads=models
record=dict(model='Bio_PC123',kind='bio',head='L2',validation_macro_ap=best)
for j,task in enumerate(tasks):
    mask=np.isfinite(y[te,j]);record[task]=average_precision_score(y[te,j][mask],probability[te,j][mask])
records=[record]
joblib.dump(dict(pca=pca,scaler=scaler,heads=heads,C=chosen),HERE/'PC123_L2.joblib',compress=3)
np.savez_compressed(HERE/'PC123_predictions.npz',ids=d['ids'],tasks=tasks,probability=probability)
(HERE/'bio_selection.json').write_text(json.dumps(dict(PC123_components=123,PCA_fit_n=len(tr),PCA_fit_partition='train',C=chosen,trials=trials,Gene978_learner='Bio_L2',shuffled_settings='matched to measured Bio_L2',source="data/bio/single/fit_data.npz"),indent=2))
