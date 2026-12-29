"""Reconstruct the fixed Late L2 retrospective analysis from the five held-out chemical views."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/chem/oof'
OUT = ROOT / 'work/experiments/bio/oof'
OUT.mkdir(exist_ok=True, parents=True)
reference = ROOT / 'experiments/fusion/oof'
pack = dict(np.load(reference / 'oof_predictions.npz'))
ids, tasks, y, fold = (pack[k] for k in ('ids','tasks','y','fold'))
genes = pd.read_table(ROOT / 'data/bio/gene_order.tsv').gene_id.values
assert len(genes) == 978
np.testing.assert_array_equal(pd.read_csv(ROOT/'data/shared/oof/cohort.csv').inchikey, ids)
lock = json.loads((ROOT/'experiments/fusion/single/selection_lock.json').read_text())['selected']
w = lock['Main_Late_L2']['chem_weight']
C = lock['Bio_L2']['config']['C']
assert (w,C) == (0.75,0.001)
thresholds = pd.read_table(reference/'audit/validation_thresholds.tsv').set_index(['fold','assay','model'])
terms = np.empty((*y.shape,len(genes)),dtype=np.float32)
logits = np.empty_like(y,dtype=float)
rows = []
for i in range(5):
    name = f'fold_{i}'
    base = dict(np.load(ROOT/'data/bio/oof'/name/'base.npz'))
    archived = np.load(DATA/name/'chemical.npz')
    for k in ('ids','tasks','y','train','valid','test'):
        np.testing.assert_array_equal(archived[k],base[k])
    for k in ('ids','tasks','y'):
        np.testing.assert_array_equal(pack[k],base[k])
    tr,va,te = [base[k] for k in ('train','valid','test')]
    np.testing.assert_array_equal(np.sort(te), np.flatnonzero(fold==i))
    np.testing.assert_array_equal(np.sort(np.r_[tr,va,te]),np.arange(len(ids)))
    x = base['bio'].astype(np.float32)
    chem = {}
    for view in ('GraphMVP','GCN','GIN','ECFP4','ChemBERTa'):
        a = np.load(ROOT/'models/tox21_oof_trained'/name/(view+'.npz'))
        np.testing.assert_array_equal(a['ids'],ids)
        chem[view] = a['probability']
    p = np.mean(list(chem.values()),axis=0)
    np.testing.assert_array_equal(p, archived['Chem'])
    np.testing.assert_array_equal(p[te],pack['Chem'][te])
    heads = []
    for j,assay in enumerate(tasks):
        train = tr[np.isfinite(y[tr,j])]
        valid = va[np.isfinite(y[va,j])]
        model = LogisticRegression(C=C,solver='liblinear',max_iter=5000,tol=1e-6,random_state=11)
        model.fit(x[train],y[train,j])
        assert model.n_iter_[0] < 5000
        heads.append(model)
        logits[te,j] = model.decision_function(x[te])
        terms[te,j] = x[te]*model.coef_[0]
        b = model.predict_proba(x)[:,1]
        late = w*p[:,j]+(1-w)*b
        for tag,a in [('Bio_L2',b),('Late_L2',late)]:
            np.testing.assert_allclose(a[te],pack[tag][te,j],rtol=0,atol=1e-8)
        for tag,a in [('Chemical',p[:,j]),('Late L2',late)]:
            pr,rec,t = precision_recall_curve(y[valid,j], a[valid])
            f1 = 2*pr[:-1]*rec[:-1]/np.maximum(pr[:-1]+rec[:-1],1e-15)
            cut = t[np.argmax(f1)]
            np.testing.assert_allclose(cut,thresholds.loc[(i,assay,tag),'threshold'],atol=1e-8,rtol=0)
            rows.append((i,assay,tag,cut,len(valid)))
    np.savez_compressed(OUT/(name+'.npz'),tasks=tasks,genes=genes,
                        coef=np.vstack([h.coef_ for h in heads]),intercept=np.concatenate([h.intercept_ for h in heads]))
pd.DataFrame(rows,columns=['fold','assay','model','threshold','n']).to_csv(OUT/'thresholds.csv',index=False)
ranking = pd.read_table(ROOT/'figures/Figure_05/source_data/gene_ranking.tsv')
for j,assay in enumerate(tasks):
    m = np.isfinite(y[:,j])
    ref = ranking[ranking.assay==assay].set_index('entrez_gene_id').loc[genes]
    importance = np.array([abs(terms[m,j,k]).mean() for k in range(len(genes))])
    np.testing.assert_allclose(importance,ref.mean_absolute_logit_term,atol=1e-8)
    original = average_precision_score(y[m,j],pack['Late_L2'][m,j])
    reduced = w*pack['Chem'][m,j,None]+(1-w)*expit(logits[m,j,None]-terms[m,j])
    delta = [original-average_precision_score(y[m,j],q) for q in reduced.T]
    np.testing.assert_allclose(delta,ref.AP_drop_when_zeroed,atol=1e-9)
print('PASS. Five chemical means, 60 Bio refits, 120 thresholds and 11,736 gene terms reproduced.')
