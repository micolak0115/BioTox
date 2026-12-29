"""Independently reload all heads and compare locked predictions and metrics."""
import argparse
import json
import platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import fusion as R
OUT=R.ROOT/'experiments/fusion/single'
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--refit-mlp',action='store_true')
    args = parser.parse_args()
    traces=R.ROOT/'work/locked_refit'
    traces.mkdir(exist_ok=True,parents=True)
    assert json.loads((OUT/'verification.json').read_text())['status']=='PASS'
    lock=json.loads((OUT/'selection_lock.json').read_text())
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert lock['test_labels_used'] is False
    # Both entries retain their original checksums in the selection lock.
    filenames = {'Full_Residual_L1_Shuffle.joblib': 'Full_Residual_L1.joblib'}
    paths = {name: R.ROOT/'models/fusion'/filenames.get(name, name)
             for name in lock['model_sha256']}
    for name, checksum in lock['model_sha256'].items():
        assert R.sha(paths[name]) == checksum, name
    assert R.sha(OUT/'predictions_locked.npz')==lock['prediction_sha256']
    d=np.load(R.BASE/'single/fit_data.npz')
    pack=np.load(OUT/'predictions_locked.npz')
    tr,va,te=[d[k] for k in ('train','valid','test')]
    tasks=d['tasks']
    mapping=pd.read_table(OUT/'shuffle_mapping.tsv').sort_values('target_index')
    source=np.arange(1510)
    rng=np.random.default_rng(1)
    for ix in (tr,va,te):
        source[ix]=rng.permutation(ix)
        assert set(mapping.source_index.values[ix])==set(ix)
    np.testing.assert_array_equal(source,mapping.source_index)
    bio=d['bio'];sh=bio[source]
    zero=np.zeros((1510,12))
    designs={}
    for scope,k in [('Main',3),('Full',8)]:
        old=joblib.load(R.PRIOR/f'concat_top{k}.joblib')
        blocks=[]
        for name,scaler in zip(old['members'],old['scalers']):
            path=(R.CAP/('Chemprop_bio.npz' if name=='Chemprop' else name+'.npz')
                  if name in ('GraphMVP_finetuned','ChemBERTa_finetuned','Chemprop')
                  else R.RUN/name/'features.npz')
            a=np.load(path)
            np.testing.assert_array_equal(a['ids'],d['ids'])
            blocks.append(a['embedding'] if scaler is None else scaler.transform(a['embedding']))
        designs[scope]=np.column_stack(blocks).astype(np.float64)
    max_error=0.
    resources=pd.read_table(OUT/'resources.tsv').set_index('model')
    for filename, path in paths.items():
        if path.suffix != '.joblib':
            continue
        name = Path(filename).stem
        is_null=name.endswith('_Shuffle')
        main_name=name.removesuffix('_Shuffle')
        model=joblib.load(path)
        b=sh if is_null else bio
        if main_name.startswith('Bio_'):
            x,offset=b,zero
        else:
            scope,strategy,family=main_name.split('_')
            x=designs[scope] if strategy=='Chem' else np.column_stack([designs[scope],b]) if strategy=='Early' else b
            offset=logit(np.clip(pack[scope+'_Ensemble'],1e-7,1-1e-7)) if strategy=='Residual' else zero
        if args.refit_mlp and (isinstance(model,list) or main_name=='Bio_L2'):
            cfg=lock['selected'][main_name]
            z=x.astype(np.float32) if isinstance(model,list) else x
            y=d['y']
            fresh=R.S.fit_cfg(cfg['config'],z[tr],y[tr],z[va],y[va],offset[tr],offset[va],
                              'ALL',tasks,traces,name,fixed_epochs=cfg['epochs'] if is_null else None)
            delta=np.max(abs(R.S.predict(fresh,z,offset)-pack[name]))
            print('Refit',name,'maximum probability error',delta,flush=True)
            assert delta < 1e-8
        p=R.S.predict(model,x,offset)
        error=float(np.max(np.abs(p-pack[name])))
        assert error<1e-10,(name,error)
        max_error=max(max_error,error)
        if not is_null:
            assert R.parameter_count(model)==resources.loc[name,'head_parameters']
        elif isinstance(model,list):
            measured=joblib.load(path.with_name(main_name+'.joblib'))
            assert [m['best_epoch'] for m in model]==[m['best_epoch'] for m in measured]
    for scope in ('Main','Full'):
        for family in R.FAMILIES:
            name=f'{scope}_Late_{family}'
            w=lock['selected'][name]['chem_weight']
            for suffix in ('','_Shuffle'):
                expected=w*pack[scope+'_Ensemble']+(1-w)*pack['Bio_'+family+suffix]
                np.testing.assert_array_equal(expected,pack[name+suffix])
    trials=pd.read_table(OUT/'tuning_trials.tsv')
    for name,block in trials.groupby('model'):
        np.testing.assert_allclose(lock['selected'][name]['validation_AP'],block.validation_AP.max(),atol=1e-12)
    rows=pd.read_csv(R.ROOT/'data/shared/single/compound_metadata.csv')
    y=rows[list(tasks)].values
    archived=np.load(R.PRIOR/'predictions.npz')
    concat_validation=[R.S.macro(y[va],archived[f'Multiview_top{k}'][va],tasks,'ALL') for k in range(1,9)]
    ensemble_validation=[R.S.macro(y[va],archived[f'Ensemble_top{k}'][va],tasks,'ALL') for k in range(1,9)]
    assert int(np.argmax(concat_validation))+1==3
    assert int(np.argmax(ensemble_validation))+1==5
    metrics=pd.read_table(OUT/'endpoint_metrics.tsv')
    for name in metrics.model.unique():
        p=pack[name]
        for j,task in enumerate(tasks):
            ix=te[np.isfinite(y[te,j])]
            expected=average_precision_score(y[ix,j],p[ix,j])
            actual=metrics.query("model == @name and task == @task and split == 'test'").AP.iloc[0]
            np.testing.assert_allclose(expected,actual,atol=1e-12)
    print('All fitted heads and late weights verified. Maximum probability error', max_error)
if __name__=='__main__':
    main()
