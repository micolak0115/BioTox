"""Offline figure and prediction audit. No joblib deserialization or GPU required."""
import hashlib
import json
import runpy
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

if not __debug__:
    raise RuntimeError('Run with Python assertions enabled')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'work/replay'
EXP = ROOT/'experiments'
DATA = ROOT/'data'
SPLITS = ['train','valid','test']
eq = np.testing.assert_array_equal


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)


def export(df,path):
    target = OUT/path
    target.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(target,index=False,compression={'method':'gzip','mtime':0} if path.endswith('.gz') else None)
    archived = ROOT/path
    pd.testing.assert_frame_equal(pd.read_csv(archived,float_precision='round_trip'),
                                      pd.read_csv(target,float_precision='round_trip'),rtol=0,atol=1e-10)


def check_groups(df):
    assert df.inchikey.is_unique and df.inchikey.str.fullmatch('[A-Z]{14}').all()
    assert df.scaffold.notna().all() and df.groupby('scaffold').partition.nunique().max()==1


def scores(y,p):
    assert p.shape == y.shape and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    result = []
    for a,b in zip(y.T,p.T):
        mask = np.isfinite(a)
        eq(np.unique(a[mask]),[0,1])
        result.append(average_precision_score(a[mask],b[mask]))
    return np.array(result)


def long_frame(ids,tasks,y,**columns):
    df = pd.DataFrame({'inchikey':np.repeat(ids,len(tasks)), 'task':np.tile(tasks,len(ids)), 'y':y.ravel()})
    for name,col in columns.items():
        df[name] = np.repeat(col,len(tasks))
    return df


def shared(rows,d,y):
    train,valid,test = (d[s] for s in SPLITS)
    eq(np.sort(np.r_[train,valid,test]),np.arange(len(rows)))
    eq([len(train),len(valid),len(test)],[906,302,302])
    assert np.isnan(d['y'][test]).all()
    eq(d['y'][np.r_[train,valid]],y[np.r_[train,valid]])
    tasks = d['tasks']
    chem = pd.read_csv(DATA/'chem/oof/chem.csv').set_index('inchikey')
    manifest = json.loads((DATA/'chem/manifest.json').read_text())
    split = []
    for part in SPLITS:
        path = DATA/('chem/single' if part == 'train' else 'shared/single')/f'split_{part}.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['split_sha256'][part]
        frame = pd.read_csv(path)
        frame['partition'] = part
        frame['scaffold'] = chem.loc[frame.inchikey,'scaffold'].to_numpy()
        frame['in_bio_cohort'] = frame.inchikey.isin(rows.inchikey)
        eq(rows.partition.iloc[d[part]],np.repeat(part,len(d[part])))
        assert set(rows.inchikey.iloc[d[part]])==set(frame.inchikey[frame.in_bio_cohort])
        split.append(frame)
    eq(list(map(len,split)),[6538,302,302])
    all_chem = pd.concat(split,ignore_index=True)
    check_groups(all_chem)
    check_groups(rows)
    keyed = all_chem.set_index('inchikey').loc[rows.inchikey]
    eq(keyed.scaffold,rows.scaffold)
    eq(keyed[tasks].values,y)
    export(all_chem,'data/chem/single/compound_assignments.csv')
    export(rows,'data/shared/single/compound_metadata.csv')
    m = dict(np.load(EXP/'chemical/single/predictions.npz'))
    f = dict(np.load(EXP/'fusion/single/predictions_locked.npz'))
    for k in ['ids','tasks']+SPLITS:
        eq(m.pop(k),d[k])
        eq(f.pop(k),d[k])
    rank = [r['model'] for r in json.loads((EXP/'chemical/single/view_ranking.json').read_text())]
    assert rank==sorted(rank,key=lambda n:(-scores(y[valid],m[n][valid]).mean(),n))
    assert rank==['GraphMVP_finetuned','GCN','GIN','ECFP4','ChemBERTa_finetuned','GraphSAGE','GAT','Chemprop']
    for k in range(1,9):
        eq(np.mean([m[n] for n in rank[:k]],axis=0),m[f'Ensemble_top{k}'])
    for key in ['GraphMVP','ChemBERTa']:
        m.pop(key,None)  # historical frozen probes outside the eight-model candidate set
    lock = json.loads((EXP/'fusion/single/selection_lock.json').read_text())
    assert lock['test_labels_used'] is False
    assert hashlib.sha256((EXP/'fusion/single/predictions_locked.npz').read_bytes()).hexdigest()==lock['prediction_sha256']
    for scope,k1,k2 in [('Main',5,3),('Full',8,8)]:
        eq(f[scope+'_Ensemble'],m[f'Ensemble_top{k1}'])
        eq(f[scope+'_ArchivedConcat'],m[f'Multiview_top{k2}'])
        for family in ('L1','L2','MLP'):
            name = scope+'_Late_'+family
            w = lock['selected'][name]['chem_weight']
            for suffix in ('','_Shuffle'):
                eq(f[name+suffix],w*f[scope+'_Ensemble']+(1-w)*f['Bio_'+family+suffix])
    aux = {}
    for key,label in [('autoencoder','AE123'),('ssgsea','ssGSEA50')]:
        a = np.load(EXP/f'bio/single/{key}/predictions.npz')
        eq(a['ids'],d['ids'])
        eq(a['tasks'],tasks)
        for h in ('L1','L2','MLP'):
            aux[f'Bio_{label}_{h}']=a[h]
    for h,tag in [('L1','_L1'),('L2',''),('MLP','_MLP')]:
        a = np.load(EXP/f'bio/single/pca/PC123{tag}_predictions.npz')
        eq(a['ids'],d['ids'])
        eq(a['tasks'],tasks)
        aux['Bio_PC123_'+h]=a['probability']
    models = {**m,**f,**aux}
    assert len(models)==85
    table = long_frame(d['ids'],tasks,y,partition=rows.partition.values)
    results = []
    for name,p in models.items():
        table[name] = p.ravel().astype(float)
        for part in SPLITS:
            ix = d[part]
            ap = scores(y[ix],p[ix])
            results.append(dict(model=name,split=part,**dict(zip(tasks,ap)),NR=ap[:7].mean(),SR=ap[7:].mean(),ALL=ap.mean()))
    export(table,'predictions/shared.csv.gz')
    results = pd.DataFrame(results)
    export(results,'tables/Table_S09/source_data/shared.csv')
    r = results.set_index(['model','split'])
    for path in (ROOT/'figures/Figure_02/source_data/unimodal.tsv',EXP/'chemical/single/Table_sensitivity_topk.tsv'):
        for _,row in pd.read_table(path).iterrows():
            name = row.model.replace('Bio_Gene978_','Bio_')
            if name.startswith('Bio_Shuffled_'):
                name = 'Bio_'+name.split('_')[-1]+'_Shuffle'
            close(r.loc[(name,'test')].values,row[list(tasks)+['NR_macro','SR_macro','ALL_macro']].to_numpy(float))
            close(r.loc[(name,'valid'),'ALL'],row.validation_macro_ap)
    for prefix,k in [('Ensemble',5),('Multiview',3)]:
        assert 1+np.argmax([r.loc[(f'{prefix}_top{i}','valid'),'ALL'] for i in range(1,9)])==k
    endpoint = pd.read_table(EXP/'fusion/single/endpoint_metrics.tsv')
    assert len(endpoint)==len(f)*36 and not endpoint.duplicated(['model','split','task']).any()
    for row in endpoint.itertuples():
        j = list(tasks).index(row.task)
        ix = d[row.split]
        ix = ix[np.isfinite(y[ix,j])]
        a,b = y[ix,j], f[row.model][ix,j]
        close([row.AP,row.AUROC,row.Brier,row.n_observed,row.n_positive],
              [r.loc[(row.model,row.split),row.task],roc_auc_score(a,b),np.mean((a-b)**2),len(a),a.sum()])
    for row in pd.read_table(EXP/'fusion/single/macro_metrics.tsv').itertuples():
        close(r.loc[(row.model,row.split),row.scope],row.AP)
    for row in pd.read_table(EXP/'fusion/single/validation_winners.tsv').itertuples():
        names = [f'{row.configuration}_{row.strategy}_{h}' for h in ['L1','L2','MLP']]
        assert max(names,key=lambda n:r.loc[(n,'valid'),'ALL'])==row.model
        close([row.validation_AP,row.test_AP],[r.loc[(row.model,s),'ALL'] for s in ('valid','test')])
    print('PASS. Shared split, 85 prediction columns, 27 unimodal rows, top-k selection and',len(endpoint),'fusion endpoint rows.')


def oof(rows,d,y):
    archive = EXP/'fusion/oof'
    pred = dict(np.load(archive/'oof_predictions.npz'))
    tasks,ids,fold = pred['tasks'],pred['ids'],pred['fold']
    eq(ids,d['ids'])
    eq(tasks,d['tasks'])
    eq(y,pred['y'])
    eq(fold,pd.read_csv(DATA/'shared/oof/cohort.csv').fold)
    eq(np.bincount(fold),[302]*5)
    splits = rows[['inchikey','smiles_canon','scaffold']].copy()
    splits['held_out_fold'] = fold
    cuts = pd.read_table(archive/'audit/validation_thresholds.tsv').set_index(['fold','assay','model'])
    table = long_frame(ids,tasks,y,fold=fold)
    for model in ('Chem','Bio_L2','Late_L2'):
        table[model]=pred[model].ravel()
    threshold = {k:np.full_like(y,np.nan) for k in ['Chem','Late_L2']}
    pool = pd.read_csv(DATA/'chem/oof/chem.csv')
    for i in range(5):
        folder = DATA/'chem/oof'/f'fold_{i}'
        base = np.load(DATA/f'bio/oof/fold_{i}/base.npz')
        eq(base['ids'],ids)
        eq(base['tasks'],tasks)
        eq(base['y'],y)
        roles = np.full(len(ids),'',dtype='<U5')
        for part in SPLITS:
            roles[base[part]]=part
        eq(np.sort(base['test']),np.flatnonzero(fold==i))
        eq(np.sort(base['valid']),np.flatnonzero(fold==(i+1)%5))
        eq(np.sort(np.concatenate([base[s] for s in SPLITS])),np.arange(len(ids)))
        check_groups(splits.assign(partition=roles))
        splits[f'fold_{i}']=roles
        up = pd.read_csv(folder/'split_train.csv')
        held = set(splits.scaffold[roles!='train'])
        assert up.inchikey.is_unique and held.isdisjoint(up.scaffold)
        assert set(up.inchikey)==set(pool.inchikey[~pool.scaffold.isin(held)])
        assert set(splits.inchikey[roles=='train'])<=set(up.inchikey)
        eq(up.inchikey,json.loads((ROOT/f'models/tox21_oof_trained/fold_{i}/split_audit.json').read_text())['upstream_ids'])
        for model,label in [('Chem','Chemical'),('Late_L2','Late L2')]:
            threshold[model][fold==i]=[cuts.loc[(i,t,label),'threshold'] for t in tasks]
    export(splits,'data/shared/oof/compound_assignments.csv')
    eq(pred['Late_L2'],.75*pred['Chem']+.25*pred['Bio_L2'])
    ref = pd.read_table(archive/'endpoint_metrics.tsv').set_index('assay').loc[tasks]
    res = pd.DataFrame({'task':tasks})
    for name in ['Chem','Bio_L2','Late_L2']:
        res[name]=scores(y,pred[name])
        close(res[name],ref[name])
    for name,t in threshold.items():
        assert np.isfinite(t).all()
        table[name+'_threshold']=t.ravel()
        table[name+'_call']=(pred[name]>=t).astype(int).ravel()
    a,b = table.Chem_call,table.Late_L2_call
    table['event']=np.select([table.y.isna(),(table.y==1)&(b>a),(table.y==0)&(b<a),
                              (table.y==0)&(b>a),(table.y==1)&(b<a)],
                             ['missing','rescue','correction','new_FP','new_FN'],default='unchanged')
    counts = table.event.value_counts()
    eq(counts[['rescue','correction','new_FP','new_FN']],[80,367,170,40])
    ref = pd.read_table(archive/'audit/classification.tsv').set_index(['model','threshold_policy'])
    for label,call in [('Chemical',a),('Late L2',b)]:
        row = ref.loc[(label,'model-specific')]
        tp,fp,fn,tn = [int(((table.y==l)&(call==c)).sum()) for l,c in [(1,1),(0,1),(1,0),(0,0)]]
        close([tp,fp,fn,tn,2*tp/(2*tp+fp+fn)],row[['TP','FP','FN','TN','F1_micro']].values)
    export(table,'predictions/oof.csv.gz')
    print('PASS. Five scaffold folds,',int(table.y.notna().sum()),'observed pairs.',counts.to_dict())


if __name__=='__main__':
    rows = pd.read_csv(DATA/'shared/single/compound_metadata.csv')
    d = dict(np.load(DATA/'bio/single/fit_data.npz'))
    runpy.run_path(str(ROOT/'scripts/screening_verify.py'))
    eq(d['ids'],rows.inchikey)
    eq(np.char.startswith(d['tasks'],'NR-'),[True]*7+[False]*5)
    y = rows[d['tasks']].to_numpy(float)
    shared(rows,d,y)
    oof(rows,d,y)
