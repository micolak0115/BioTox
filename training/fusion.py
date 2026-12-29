"""Locked top-3/top-5 versus full-eight fusion experiment; no test selection."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/biotox_topk_fusion_mpl')
import hashlib
import json
import time
import types
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from scipy.optimize import minimize, brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'work/experiments/fusion/single'
CAP = RUN = Path(os.environ.get('CHEM_VIEWS', ROOT / 'models/tox21_trained'))
PRIOR = Path(os.environ.get('MOLECULAR',ROOT / 'experiments/chemical/single'))
BASE = ROOT / 'data/bio'
import heads as S
SEEDS = [11, 22, 33, 44, 55]
FAMILIES = ['L1', 'L2', 'MLP']
BOOTSTRAPS = 2000

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')

torch.set_num_threads(2)

def config_grid(family):
    if family == 'MLP':
        return [dict(family='MLP', width=w) for w in (32, 64)]
    return [dict(family='LASSO' if family == 'L1' else 'Ridge', C=c)
            for c in (.0001, .001, .01, .1, 1.)]

def parameter_count(model):
    if isinstance(model, list):
        return sum(parameter_count(m) for m in model)
    if model['type'] == 'linear':
        return int(model['coef'].size + model['intercept'].size)
    return sum(v.numel() for v in model['state'].values())

def predict_timed(fn):
    fn()
    elapsed = []
    for _ in range(3):
        t = time.perf_counter()
        p = fn()
        elapsed.append(time.perf_counter() - t)
    return p, float(np.median(elapsed))

def main():
    assert not (OUT / 'protocol.json').exists(), 'Use a new output directory for a new run'
    if torch.__version__.split('+')[0] != '2.2.2':
        print('WARNING. The original MLP fits used torch 2.2.2. Other versions can change selection and predictions.',flush=True)
    started = time.perf_counter()
    (OUT / 'models').mkdir(parents=True)
    (OUT / 'traces').mkdir()
    d = np.load(BASE/'single/fit_data.npz')
    tr, va, te = [d[k] for k in ('train', 'valid', 'test')]
    ids, tasks = d['ids'], d['tasks']
    y = d['y'].copy()
    assert np.isnan(y[te]).all()
    assert [len(tr), len(va), len(te)] == [906, 302, 302]
    np.testing.assert_array_equal(np.sort(np.r_[tr, va, te]), np.arange(1510))
    rows = pd.read_csv(ROOT/'data/shared/single/compound_metadata.csv')
    np.testing.assert_array_equal(rows.inchikey, ids)
    assert rows.inchikey.is_unique and rows.groupby('scaffold').partition.nunique().max() == 1
    archived = np.load(PRIOR / 'predictions.npz')
    np.testing.assert_array_equal(archived['ids'], ids)
    np.testing.assert_array_equal(archived['tasks'], tasks)
    for part in ('train', 'valid', 'test'):
        np.testing.assert_array_equal(archived[part], d[part])
    ranking = [v['model'] for v in json.loads((PRIOR / 'view_ranking.json').read_text())]
    choices = json.loads((PRIOR / 'selection.json').read_text())
    assert choices['multiview']['selected_k'] == 3 and choices['ensemble']['selected_k'] == 5
    assert ranking[:3] == ['GraphMVP_finetuned', 'GCN', 'GIN']
    input_paths = [BASE/'single/fit_data.npz', ROOT/'data/shared/single/compound_metadata.csv', PRIOR / 'selection.json',
                   PRIOR / 'view_ranking.json', PRIOR / 'predictions.npz', Path(S.__file__), Path(__file__)]
    views = {}
    for name in ranking:
        path = (CAP / ('Chemprop_bio.npz' if name == 'Chemprop' else name + '.npz')
                if name in ('GraphMVP_finetuned', 'ChemBERTa_finetuned', 'Chemprop')
                else RUN / name / 'features.npz')
        a = np.load(path)
        np.testing.assert_array_equal(a['ids'], ids)
        p = a['probability'] if 'probability' in a else expit(a['logits'])
        np.testing.assert_allclose(p, archived[name], atol=1e-7)
        views[name] = a['embedding']
        input_paths.append(path)
    recomputed = sorted(ranking, key=lambda n: (-S.macro(y[va], archived[n][va], tasks, 'ALL'), n))
    assert recomputed == ranking
    x = {}
    archived_heads = {}
    for scope, k in [('Main', 3), ('Full', 8)]:
        path = PRIOR / f'concat_top{k}.joblib'
        old = joblib.load(path)
        blocks = []
        for name, scaler in zip(old['members'], old['scalers']):
            block = views[name]
            if scaler is not None:
                fresh = StandardScaler().fit(block[tr])
                np.testing.assert_allclose(fresh.mean_, scaler.mean_)
                np.testing.assert_allclose(fresh.scale_, scaler.scale_)
                assert scaler.n_samples_seen_ == len(tr)
                block = scaler.transform(block)
            blocks.append(block)
        x[scope] = np.column_stack(blocks).astype(np.float64)
        p = np.column_stack([m.predict_proba(x[scope])[:, 1] for m in old['heads']])
        np.testing.assert_allclose(p, archived[f'Multiview_top{k}'], atol=1e-8)
        archived_heads[scope] = old
        input_paths.append(path)
    bio = d['bio']
    np.testing.assert_allclose(StandardScaler().fit(d['bio_original'][tr]).transform(d['bio_original']), bio, atol=1e-6)
    rng = np.random.default_rng(1)
    source = np.arange(len(ids))
    for ix in (tr, va, te):
        source[ix] = rng.permutation(ix)
        assert set(source[ix]) == set(ix)
    sh = bio[source]
    mapping = pd.DataFrame(dict(target_index=np.arange(len(ids)), source_index=source,
                                target_id=ids, source_id=ids[source], self_match=source == np.arange(len(ids))))
    mapping['partition'] = np.empty(len(ids), dtype=object)
    for part in ('train', 'valid', 'test'):
        mapping.loc[d[part], 'partition'] = part
    mapping.to_csv(OUT / 'shuffle_mapping.tsv', sep='\t', index=False)
    inputs = {str(p): sha(p) for p in input_paths}
    dump(OUT / 'protocol.json', dict(
        bio_n=1510, split_sizes=[906,302,302], main_early_views=ranking[:3], main_ensemble_views=ranking[:5],
        full_views=ranking, chemical_feature_dimensions={s: v.shape[1] for s,v in x.items()},
        primary_common_reference='Ensemble_top5', families=FAMILIES,
        C_grid=[.0001,.001,.01,.1,1.], widths=[32,64], model_seeds=SEEDS,
        MLP=dict(lr=.001, dropout=.5, weight_decay=.01, max_epochs=200, patience=40, earliest_stop=50,
                 epoch_zero_eligible=True, selection='per-seed validation AP checkpoint, then probability ensemble'),
        late_chem_weights=[1.,.75,.5,.25,0.], selection='12-task validation macro AP only',
        null='one seed-1 intact row permutation within each split; refit with measured config, epochs and late weight',
        inferential_scope='paired test scaffold bootstrap; conditional and exploratory, no empirical permutation P-value',
        prior_test_exposure=True, no_cross_fitting=True,
        in_sample_chemical_offsets=True, CPU_threads=2, input_sha256=inputs))
    zero = np.zeros((1510, 12))
    trials, selected, models, predictions, resources = [], {}, {}, {}, []
    def fit_family(name, family, features, off, null_features=None):
        # The archived Torch fitter preserves NumPy dtype; neural inputs must
        # match its float32 weights. Keep linear models on their original arrays.
        if family == 'MLP':
            features = features.astype(np.float32)
            if null_features is not None:
                null_features = null_features.astype(np.float32)
        stage_start = time.perf_counter()
        best = -np.inf
        candidate_times = []
        for j, cfg in enumerate(config_grid(family)):
            t = time.perf_counter()
            model = S.fit_cfg(cfg, features[tr], y[tr], features[va], y[va], off[tr], off[va],
                              'ALL', tasks, OUT / 'traces', f'{name}_{j}')
            elapsed = time.perf_counter() - t
            score = S.macro(y[va], S.predict(model, features[va], off[va]), tasks, 'ALL')
            candidate_times.append(elapsed)
            trials.append(dict(model=name, trial=j, **cfg, validation_AP=score, seconds=elapsed))
            if score > best:
                best, winner, config, fit_seconds = score, model, cfg, elapsed
        joblib.dump(winner, OUT / 'models' / (name + '.joblib'))
        models[name] = winner
        measured = S.predict(winner, features, off)
        predictions[name] = measured
        selected[name] = dict(config=config, validation_AP=best,
            epochs=[m['best_epoch'] for m in winner] if isinstance(winner,list) else None)
        _, infer_time = predict_timed(lambda: S.predict(winner, features[va], off[va]))
        resources.append(dict(model=name, head_parameters=parameter_count(winner),
            selected_candidate_fit_seconds=fit_seconds, tuning_fit_seconds=sum(candidate_times),
            stage_seconds=time.perf_counter()-stage_start, validation_head_inference_seconds=infer_time,
            inference_n=len(va), inference_scope='head including prediction construction; cached frozen features/offset'))
        if null_features is not None:
            t = time.perf_counter()
            null = S.fit_cfg(config, null_features[tr], y[tr], null_features[va], y[va], off[tr], off[va],
                             'ALL', tasks, OUT / 'traces', name + '_shuffle', fixed_epochs=selected[name]['epochs'])
            null_seconds = time.perf_counter()-t
            joblib.dump(null, OUT / 'models' / (name + '_Shuffle.joblib'))
            models[name + '_Shuffle'] = null
            predictions[name + '_Shuffle'] = S.predict(null, null_features, off)
            selected[name]['shuffle_fit_seconds'] = null_seconds
        print(name, 'validation_AP', round(best,6), 'parameters', parameter_count(winner), flush=True)
    for family in FAMILIES:
        fit_family('Bio_' + family, family, bio, zero, sh)
    for scope, k in [('Main', 5), ('Full', 8)]:
        chem = archived[f'Ensemble_top{k}']
        np.testing.assert_allclose(chem, np.mean([archived[n] for n in ranking[:k]], axis=0), atol=1e-8)
        off = logit(np.clip(chem, 1e-7, 1-1e-7))
        for family in FAMILIES:
            fit_family(f'{scope}_Chem_{family}', family, x[scope], zero)
            fit_family(f'{scope}_Early_{family}', family, np.column_stack([x[scope],bio]), zero,
                       np.column_stack([x[scope],sh]))
            fit_family(f'{scope}_Residual_{family}', family, bio, off, sh)
            name = f'{scope}_Late_{family}'
            bp = predictions['Bio_' + family]
            candidates = [(S.macro(y[va], w*chem[va]+(1-w)*bp[va], tasks, 'ALL'), w)
                          for w in (1.,.75,.5,.25,0.)]
            score, weight = max(candidates)
            trials.extend(dict(model=name, trial=j, chem_weight=w, validation_AP=s, seconds=None)
                          for j,(s,w) in enumerate(candidates))
            selected[name] = dict(chem_weight=weight, validation_AP=score, bio_model='Bio_' + family,
                                 chemical_model=f'Ensemble_top{k}')
            predictions[name] = weight*chem + (1-weight)*bp
            predictions[name + '_Shuffle'] = weight*chem + (1-weight)*predictions['Bio_' + family + '_Shuffle']
            resources.append(dict(model=name, head_parameters=parameter_count(models['Bio_' + family]) if weight<1 else 0,
                selected_candidate_fit_seconds=None, tuning_fit_seconds=None, stage_seconds=None,
                validation_head_inference_seconds=None, inference_n=len(va),
                inference_scope='reuses selected Bio model; count its training once'))
        predictions[f'{scope}_Ensemble'] = chem
        predictions[f'{scope}_ArchivedConcat'] = archived['Multiview_top3' if scope=='Main' else 'Multiview_top8']
    # A validation-only stronger head is retained as a second common reference if selected.
    chem_candidates = ['Main_Ensemble','Full_Ensemble','Main_ArchivedConcat','Full_ArchivedConcat'] + [f'{s}_Chem_{f}' for s in ('Main','Full') for f in FAMILIES]
    strong = max(chem_candidates, key=lambda n: (S.macro(y[va],predictions[n][va],tasks,'ALL'), n))
    selected['strongest_validation_chemical_reference'] = strong
    for scope in ('Main','Full'):
        for strategy in ('Early','Residual','Late'):
            names = [f'{scope}_{strategy}_{f}' for f in FAMILIES]
            selected[f'{scope}_{strategy}_winner'] = max(names,key=lambda n:selected[n]['validation_AP'])
    pd.DataFrame(trials).to_csv(OUT / 'tuning_trials.tsv', sep='\t', index=False)
    pd.DataFrame(resources).to_csv(OUT / 'resources.tsv', sep='\t', index=False)
    np.savez_compressed(OUT / 'predictions_locked.npz', ids=ids, tasks=tasks, train=tr, valid=va, test=te, **predictions)
    dump(OUT / 'selection_lock.json', dict(selected=selected,
        prediction_sha256=sha(OUT/'predictions_locked.npz'), test_labels_used=False,
        model_sha256={p.name:sha(p) for p in (OUT/'models').glob('*.joblib')},
        input_sha256=inputs, fitting_seconds=time.perf_counter()-started))
    assert all(sha(p)==h for p,h in inputs.items())
    # Evaluation starts only after all hyperparameters, model choices and predictions are locked.
    y = rows[list(tasks)].to_numpy(float)
    endpoints, macros = [], []
    for name,p in predictions.items():
        assert p.shape==(1510,12) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        for split, ix in [('train',tr),('valid',va),('test',te)]:
            vals = []
            for j,task in enumerate(tasks):
                obs = np.isfinite(y[ix,j])
                yy, pp = y[ix,j][obs], p[ix,j][obs]
                v=average_precision_score(yy,pp)
                vals.append(v)
                endpoints.append(dict(model=name,split=split,task=task,AP=v,AUROC=roc_auc_score(yy,pp),
                                      Brier=np.mean((yy-pp)**2),n_observed=len(yy),n_positive=int(yy.sum())))
            for scope in ('ALL','NR','SR'):
                eligible=np.array([scope=='ALL' or t.startswith(scope+'-') for t in tasks])
                macros.append(dict(model=name,split=split,scope=scope,AP=float(np.array(vals)[eligible].mean())))
    endpoint=pd.DataFrame(endpoints)
    macro=pd.DataFrame(macros)
    endpoint.to_csv(OUT/'endpoint_metrics.tsv',sep='\t',index=False)
    macro.to_csv(OUT/'macro_metrics.tsv',sep='\t',index=False)
    # Joint paired scaffold resamples retain compound and endpoint dependence.
    group, unique=pd.factorize(rows.iloc[te].scaffold)
    weights=np.random.default_rng(20261214).multinomial(len(unique),np.ones(len(unique))/len(unique),size=BOOTSTRAPS)[:,group]
    bootstrap={}
    for name,p in predictions.items():
        draws=[]
        for j in range(12):
            obs=np.isfinite(y[te,j])
            yy,pp=y[te,j][obs],p[te,j][obs]
            # Check the vectorized implementation against sklearn's weighted AP.
            values=S.weighted_ap_batch(yy,pp,weights[:,obs])
            for b in range(3):
                w=weights[b,obs]
                if np.isfinite(values[b]):
                    np.testing.assert_allclose(values[b],average_precision_score(yy,pp,sample_weight=w),atol=1e-12)
            draws.append(values)
        bootstrap[name]=np.column_stack(draws)
    contrasts=[]
    for scope in ('Main','Full'):
        for strategy in ('Early','Residual','Late'):
            for family in FAMILIES:
                name=f'{scope}_{strategy}_{family}'
                refs=dict(CommonTop5='Main_Ensemble',StrongestValidationChem=strong,
                          MatchedChem=f'{scope}_Chem_{family}' if strategy=='Early' else f'{scope}_Ensemble',
                          Shuffle=name+'_Shuffle',Bio='Bio_'+family,
                          ArchivedChem=f'{scope}_ArchivedConcat' if strategy=='Early' else f'{scope}_Ensemble')
                for contrast,ref in refs.items():
                    for family_scope in ('ALL','NR','SR'):
                        eligible=np.array([family_scope=='ALL' or t.startswith(family_scope+'-') for t in tasks])
                        a,b=bootstrap[name][:,eligible],bootstrap[ref][:,eligible]
                        valid=np.isfinite(a).all(1)&np.isfinite(b).all(1)
                        draws=(a[valid]-b[valid]).mean(1)
                        lo,hi=np.quantile(draws,[.025,.975])
                        score=lambda n:float(macro.loc[macro.model.eq(n) & macro.split.eq('test') & macro.scope.eq(family_scope), 'AP'].iloc[0])
                        contrasts.append(dict(model=name,contrast=contrast,reference=ref,scope=family_scope,
                            delta_AP=score(name)-score(ref),ci95_low=lo,ci95_high=hi,n_valid_draws=int(valid.sum())))
    pd.DataFrame(contrasts).to_csv(OUT/'contrasts.tsv',sep='\t',index=False)
    # Seed statistics are scored per model, not misreported as independent splits.
    seed_scores=[]
    for name,model in models.items():
        if not isinstance(model,list) or name.endswith('_Shuffle'):
            continue
        if name.startswith('Bio_'):
            design,off=bio,zero
        elif '_Chem_' in name:
            design,off=x[name.split('_')[0]],zero
        elif '_Early_' in name:
            design,off=np.column_stack([x[name.split('_')[0]],bio]),zero
        else:
            design=bio
            off=logit(np.clip(predictions[name.split('_')[0]+'_Ensemble'],1e-7,1-1e-7))
        for m in model:
            p=S.predict(m,design[te],off[te])
            seed_scores.append(dict(model=name,seed=m['seed'],test_AP=S.macro(y[te],p,tasks,'ALL'),best_epoch=m['best_epoch']))
    pd.DataFrame(seed_scores).to_csv(OUT/'MLP_seed_scores.tsv',sep='\t',index=False)
    make_report(macro,pd.DataFrame(contrasts),pd.DataFrame(resources),selected)
    dump(OUT/'verification.json',dict(status='PASS',permutation_self_matches=int((source==np.arange(1510)).sum()),
        selection_and_inputs_unchanged=all(sha(p)==h for p,h in inputs.items()),
        prediction_lock_unchanged=sha(OUT/'predictions_locked.npz')==json.loads((OUT/'selection_lock.json').read_text())['prediction_sha256'],
        original_chemical_predictions_reproduced=True,source_ranking_reproduced=True,
        split_and_scalers_verified=True,weighted_bootstrap_checked_against_sklearn=True,
        n_fusion_configurations=18,n_metric_rows=len(endpoint),total_seconds=time.perf_counter()-started))
    print('COMPLETE', OUT, flush=True)

def make_report(macro,contrasts,resources,selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    score=lambda n,split='test',scope='ALL':float(macro.query('model == @n and split == @split and scope == @scope').AP.iloc[0])
    lines=['# Top-3 / Top-5 / Full-eight fusion results','',
           'Single retrospective 906/302/302 scaffold split; no OOF. AP is average precision, macro averaged over 12 endpoints. All choices use validation labels only. A single seed-1 Shuffle is a negative control, not a permutation significance test. Bootstrap intervals are conditional on fitted models and selection, exploratory, and unadjusted for multiple comparisons.','',
           f"Common requested reference: Ensemble_top5, validation AP {score('Main_Ensemble','valid'):.6f}, test AP {score('Main_Ensemble'):.6f}.",
           f"Strongest validation-only chemical candidate including new matched heads: {selected['strongest_validation_chemical_reference']}.",'',
           '| Configuration | Learner | Validation AP | Test AP | Matched Chem AP | Shuffle AP | Δ common top-5 | Δ shuffle | Head parameters | Tuning fit s |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    table=[]
    for scope in ('Main','Full'):
        for strategy in ('Early','Residual','Late'):
            for family in FAMILIES:
                name=f'{scope}_{strategy}_{family}'
                ref=f'{scope}_Chem_{family}' if strategy=='Early' else f'{scope}_Ensemble'
                r=resources.set_index('model').loc[name]
                record=dict(configuration=scope,strategy=strategy,learner=family,model=name,
                    validation_AP=score(name,'valid'),test_AP=score(name),NR_AP=score(name,scope='NR'),SR_AP=score(name,scope='SR'),
                    matched_Chem_AP=score(ref),shuffle_AP=score(name+'_Shuffle'),Bio_AP=score('Bio_'+family),
                    delta_common_top5=score(name)-score('Main_Ensemble'),delta_matched=score(name)-score(ref),
                    delta_shuffle=score(name)-score(name+'_Shuffle'),head_parameters=int(r.head_parameters),
                    tuning_fit_seconds=r.tuning_fit_seconds,
                    validation_selected_learner=selected[f'{scope}_{strategy}_winner']==name)
                table.append(record)
                seconds='reused Bio' if pd.isna(r.tuning_fit_seconds) else f'{r.tuning_fit_seconds:.2f}'
                lines.append(f"| {scope} {strategy} | {family} | {record['validation_AP']:.4f} | {record['test_AP']:.4f} | {record['matched_Chem_AP']:.4f} | {record['shuffle_AP']:.4f} | {record['delta_common_top5']:+.4f} | {record['delta_shuffle']:+.4f} | {record['head_parameters']:,} | {seconds} |")
    table=pd.DataFrame(table)
    table.to_csv(OUT/'fusion_comparison.tsv',sep='\t',index=False)
    lines += ['', 'Head parameters exclude frozen chemical encoders and cached upstream models. Residual counts all five MLP members. Late reuses the selected Bio-only model; its parameters count only an active Bio component, and one validation-selected mixing weight is reported separately. Inference timings exclude encoder extraction and measure heads on cached inputs. Training time includes candidate fitting; see resources.tsv and tuning_trials.tsv. Frozen source encoders were not retrained.', '',
              'MLP ensemble AP is the score of mean predicted probabilities. MLP_seed_scores.tsv reports individual initialization scores; these five seeds share the same split and are not independent generalization repetitions.', '',
              'All positive and negative gains are retained. Biological predictive complementarity requires improvement over both strong Chem and matched Shuffle; a positive point estimate alone is not statistical evidence. Any claim about superiority to both modalities should additionally compare Bio-only. No claim of causal or structure-conditionally independent biological signal is made.', '',
              'Prior upstream training and checkpoint selection used chemical train/validation; the same validation split is reused here. Chemical offsets on training rows are in-sample. This is a predictive fusion comparison, not orthogonal residual attribution. Full-eight models are sensitivity comparisons, never reselected using test scores.', '',
              'The protocol and model/prediction locks were saved before test scoring. The underlying cohort has prior test exposure, so this is retrospective. Sources and hashes are in protocol.json.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharey=True,layout='constrained')
    for row,scope in enumerate(('Main','Full')):
        for col,strategy in enumerate(('Early','Residual','Late')):
            ax=axes[row,col]
            q=table[(table.configuration==scope)&(table.strategy==strategy)].set_index('learner').loc[FAMILIES]
            xx=np.arange(3)
            for shift,key,label,color in [(-.25,'matched_Chem_AP','Matched Chem','#7d8993'),(0,'test_AP','Measured','#167c80'),(.25,'shuffle_AP','Shuffled','#c46a69')]:
                ax.bar(xx+shift,q[key],width=.24,label=label,color=color)
            ax.axhline(score('Main_Ensemble'),color='#263b56',linestyle='--',label='Common top-5 Chem')
            ax.set(title=f'{scope}: {strategy}',xticks=xx,xticklabels=FAMILIES,ylabel='Test macro AP',ylim=(0,max(.65,table.test_AP.max()+.05)))
    axes[0,0].legend(fontsize=7)
    fig.savefig(OUT/'fusion_comparison.pdf',bbox_inches='tight')
    fig.savefig(OUT/'fusion_comparison.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    main()
