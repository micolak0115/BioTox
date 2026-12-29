"""Clean-input autoencoder sensitivity with frozen encoder and matched Bio heads."""
from pathlib import Path
import copy
import hashlib
import json
import time
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'work/experiments/bio/single/autoencoder'
HERE.mkdir(parents=True,exist_ok=True)
BASE=ROOT/'data/bio'
COMPARISON=ROOT/'experiments/bio/single/pca/bio_all_data.tsv'
torch.set_num_threads(2)
SEEDS=[11,22,33,44,55]

def ap(y,p):
    return float(np.mean([average_precision_score(y[np.isfinite(y[:,j]),j],p[np.isfinite(y[:,j]),j]) for j in range(y.shape[1])]))

def autoencoder():
    return nn.Sequential(nn.Linear(978,256),nn.ReLU(),nn.Linear(256,123),nn.Linear(123,256),nn.ReLU(),nn.Linear(256,978))

def classifier(width):
    net=nn.Sequential(nn.Linear(123,width),nn.ReLU(),nn.Dropout(.5),nn.Linear(width,12))
    nn.init.normal_(net[-1].weight,std=.001);nn.init.zeros_(net[-1].bias)
    return net

def main():
    started=time.perf_counter()
    d=np.load(BASE/'single/fit_data.npz');rows=pd.read_csv(ROOT/'data/shared/single/compound_metadata.csv')
    np.testing.assert_array_equal(rows.inchikey,d['ids'])
    tr,va,te=(d[k] for k in ['train','valid','test'])
    assert [len(tr),len(va),len(te)]==[906,302,302]
    assert len(set(tr)|set(va)|set(te))==1510
    raw=d['bio_original']; scaler=StandardScaler().fit(raw[tr]);x=scaler.transform(raw).astype(np.float32)
    np.testing.assert_array_equal(x,d['bio'])
    torch.manual_seed(11);net=autoencoder();optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    xt=torch.tensor(x[tr]);xv=torch.tensor(x[va]);history=[];best=np.inf;epochbest=0
    for epoch in range(501):
        if epoch:
            net.train();optimizer.zero_grad(set_to_none=True)
            # Ordinary AE: the same clean tensor is both input and target.
            loss=nn.functional.mse_loss(net(xt),xt);loss.backward();optimizer.step()
        if epoch%5==0:
            net.eval()
            with torch.no_grad():tl=float(nn.functional.mse_loss(net(xt),xt));vl=float(nn.functional.mse_loss(net(xv),xv))
            history.append(dict(epoch=epoch,train_MSE=tl,valid_MSE=vl))
            if vl<best-1e-7:best=vl;epochbest=epoch;state=copy.deepcopy(net.state_dict())
        if epoch>=100 and epoch-epochbest>=60:break
    net.load_state_dict(state);net.eval()
    with torch.no_grad():latent=net[:3](torch.tensor(x)).numpy()
    latent_scaler=StandardScaler().fit(latent[tr]);z=latent_scaler.transform(latent).astype(np.float32)
    joblib.dump(dict(gene_scaler=scaler,latent_scaler=latent_scaler,state=state,architecture=[978,256,123,256,978],seed=11,best_epoch=epochbest),HERE/'AE123.joblib',compress=3)
    pd.DataFrame(history).to_csv(HERE/'AE_learning_curve.tsv',sep='\t',index=False)
    np.savez_compressed(HERE/'representations.npz',ids=d['ids'],latent=latent,standardized_latent=z)
    # No test labels are read during representation/head fitting or selection.
    yt=d['y'][tr];yv=d['y'][va];tasks=d['tasks'];assert np.isnan(d['y'][te]).all()
    trials=[];selected={};predictions={};lock={}
    for head,penalty in [('L1','l1'),('L2','l2')]:
        best=-np.inf
        for c in [.0001,.001,.01,.1,1.]:
            models=[];pv=[]
            for j in range(12):
                mask=np.isfinite(yt[:,j]);m=LogisticRegression(C=c,penalty=penalty,solver='liblinear',tol=1e-6,max_iter=5000,random_state=11).fit(z[tr][mask],yt[mask,j])
                assert m.n_iter_[0]<5000
                models.append(m);pv.append(m.predict_proba(z[va])[:,1])
            score=ap(yv,np.column_stack(pv));trials.append(dict(head=head,C=c,validation_macro_ap=score))
            if score>best:best=score;selected[head]=models;lock[head]=dict(C=c,validation_macro_ap=score)
    def fit_mlp(width,seed):
        torch.manual_seed(seed);m=classifier(width);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
        tz=torch.tensor(z[tr]);vz=torch.tensor(z[va]);ty=torch.tensor(yt,dtype=torch.float32);observed=torch.isfinite(ty)
        best=-np.inf;best_epoch=0;hist=[]
        for epoch in range(201):
            if epoch:
                m.train();opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(m(tz)[observed],ty[observed]);loss.backward();opt.step()
            if epoch%5==0 or epoch==1:
                m.eval()
                with torch.no_grad():pv=torch.sigmoid(m(vz)).numpy()
                score=ap(yv,pv);hist.append(dict(epoch=epoch,validation_macro_ap=score))
                if score>best+1e-8:best=score;best_epoch=epoch;ms=copy.deepcopy(m.state_dict())
            if epoch>=50 and epoch-best_epoch>=40:break
        m.load_state_dict(ms);m.eval()
        with torch.no_grad():pv=torch.sigmoid(m(vz)).numpy()
        pd.DataFrame(hist).to_csv(HERE/f'MLP_w{width}_seed{seed}.tsv',sep='\t',index=False)
        return pv,dict(width=width,seed=seed,best_epoch=best_epoch,state=ms)
    best=-np.inf
    for width in [32,64]:
        fits=[fit_mlp(width,s) for s in SEEDS];score=ap(yv,np.mean([f[0] for f in fits],axis=0));trials.append(dict(head='MLP',width=width,validation_macro_ap=score))
        if score>best:best=score;selected['MLP']=[f[1] for f in fits];lock['MLP']=dict(width=width,seeds=SEEDS,validation_macro_ap=score)
    protocol=dict(representation='ordinary clean-input AE',architecture=[978,256,123,256,978],latent_activation='linear',AE_loss='MSE(clean_x_hat, clean_x)',AE_seed=11,AE_best_epoch=epochbest,AE_best_validation_MSE=float(min(h['valid_MSE'] for h in history)),AE_optimizer='Adam lr=0.001 weight_decay=0',AE_parameter_count=sum(p.numel() for p in net.parameters()),gene_scaler_fit_n=int(scaler.n_samples_seen_),latent_scaler_fit_n=int(latent_scaler.n_samples_seen_),encoder_frozen_for_classification=True,OOF=False,head_loss='unweighted BCE / penalized logistic likelihood',choices=lock,trials=trials,test_labels_used_for_selection=False,limitation='Single AE seed, fixed latent size123 and width256: exploratory sensitivity, not an exhaustive representation search.')
    (HERE/'selection_lock.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for head,m in selected.items():joblib.dump(m,HERE/f'AE123_{head}.joblib',compress=3)
    # Test evaluation starts only after all selections are serialized above.
    y=rows[tasks].to_numpy();records=[]
    for head,model in selected.items():
        if head=='MLP':
            outputs=[]
            for st in model:
                m=classifier(st['width']);m.load_state_dict(st['state']);m.eval()
                with torch.no_grad():outputs.append(torch.sigmoid(m(torch.tensor(z))).numpy())
            p=np.mean(outputs,axis=0)
        else:p=np.column_stack([m.predict_proba(z)[:,1] for m in model])
        predictions[head]=p
        r=dict(model=f'Bio_AE123_{head}',kind='bio',head=head,validation_macro_ap=ap(y[va],p[va]))
        for j,t in enumerate(tasks):
            mask=np.isfinite(y[te,j]);r[t]=average_precision_score(y[te,j][mask],p[te,j][mask])
        for scope in ['NR','SR']:r[scope+'_macro']=float(np.mean([r[t] for t in tasks if t.startswith(scope+'-')]))
        r['ALL_macro']=float(np.mean([r[t] for t in tasks]));records.append(r)
    np.savez_compressed(HERE/'predictions.npz',ids=d['ids'],tasks=tasks,**predictions)
    result=pd.DataFrame(records);result.to_csv(HERE/'AE_results.tsv',sep='\t',index=False)
    comparison=pd.concat([pd.read_table(COMPARISON).query("~model.str.contains('Shuffled')",engine='python'),result],ignore_index=True)
    comparison.to_csv(HERE/'comparison.tsv',sep='\t',index=False)
    # Reload saved encoder, scalers and heads; independently reproduce all scores.
    a=joblib.load(HERE/'AE123.joblib');reload_net=autoencoder();reload_net.load_state_dict(a['state']);reload_net.eval()
    with torch.no_grad():lz=reload_net[:3](torch.tensor(a['gene_scaler'].transform(raw).astype(np.float32))).numpy()
    zz=a['latent_scaler'].transform(lz).astype(np.float32);np.testing.assert_array_equal(zz,z)
    for head in ['L1','L2','MLP']:
        models=joblib.load(HERE/f'AE123_{head}.joblib')
        if head=='MLP':
            outputs=[]
            for st in models:
                m=classifier(st['width']);m.load_state_dict(st['state']);m.eval()
                with torch.no_grad():outputs.append(torch.sigmoid(m(torch.tensor(zz))).numpy())
            q=np.mean(outputs,axis=0)
        else:q=np.column_stack([m.predict_proba(zz)[:,1] for m in models])
        np.testing.assert_array_equal(q,predictions[head])
    verify=dict(status='PASS',split_sizes=[len(tr),len(va),len(te)],fit_partitions='train only; validation selects epoch and heads; test evaluation after selection lock',prediction_reload_max_abs_error=0.0,elapsed_seconds=time.perf_counter()-started,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'verification.json').write_text(json.dumps(verify,indent=2)+'\n')
    print(comparison[['model','validation_macro_ap','NR_macro','SR_macro','ALL_macro']].to_string(index=False),flush=True)
    print(json.dumps(verify),flush=True)
if __name__=='__main__':main()
