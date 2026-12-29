"""Compute standard GSEApy ssGSEA Hallmark scores and compare Bio-only heads."""
from pathlib import Path
import hashlib,json,time
import numpy as np,pandas as pd,joblib,torch,gseapy as gp
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[1]
H=ROOT/'work/experiments/bio/single/ssgsea'
H.mkdir(parents=True,exist_ok=True);BASE=ROOT/'data/bio';G=ROOT/'data/bio/hallmark.gmt';torch.set_num_threads(2);SEEDS=[11,22,33,44,55]
def macro(y,p):return float(np.mean([average_precision_score(y[np.isfinite(y[:,j]),j],p[np.isfinite(y[:,j]),j]) for j in range(12)]))
d=np.load(BASE/'single/fit_data.npz');rows=pd.read_csv(ROOT/'data/shared/single/compound_metadata.csv');np.testing.assert_array_equal(rows.inchikey,d['ids']);tr,va,te=(d[k] for k in ('train','valid','test'));geneids=pd.read_table(BASE/'gene_order.tsv').gene_id.astype(str).to_numpy();response=d['bio_original'];tasks=d['tasks'];assert len(geneids)==978
# GSEApy ssGSEA over each sample's 978-gene response ranks; no phenotype or labels are used.
expr=pd.DataFrame(response.T,index=geneids,columns=[str(v) for v in d['ids']]);res=gp.ssgsea(data=expr,gene_sets=str(G),outdir=None,sample_norm_method='rank',correl_norm_type='rank',min_size=1,max_size=1000,permutation_num=0,threads=1,seed=11, no_plot=True,verbose=False)
table=res.res2d
del res
# GSEApy returns long format keyed by Name; restore compound order through InChIKey.
sets=[line.split('\t',1)[0] for line in G.read_text().splitlines()]
keymap=dict(zip(map(str,d['ids']),rows.inchikey.astype(str)))
table['compound_id']=table.Name.map(keymap);assert table.compound_id.notna().all()
wide=table.pivot(index='compound_id',columns='Term',values='ES').reindex(index=rows.inchikey.astype(str),columns=sets)
assert wide.shape==(1510,50)
scores=wide.to_numpy(dtype=float);assert np.isfinite(scores).all();pd.DataFrame(scores,index=d['ids'],columns=sets).rename_axis('inchikey').to_csv(H/'ssGSEA_scores.tsv',sep='\t')
np.savez_compressed(H/'scores.npz',ids=d['ids'],pathways=np.array(sets),scores=scores)
y=d['y'][tr];yv=d['y'][va];selected={};lock={};trials=[];scaled={}
for head,pen in [('L1','l1'),('L2','l2')]:
 best=-1
 for c in [.0001,.001,.01,.1,1.]:
  scaler=StandardScaler().fit(scores[tr]);x=scaler.transform(scores).astype(np.float32);models=[];pv=[]
  for j in range(12):
   msk=np.isfinite(y[:,j]);m=LogisticRegression(C=c,penalty=pen,solver='liblinear',max_iter=5000,tol=1e-6,random_state=11).fit(x[tr][msk],y[msk,j]);models.append(m);pv.append(m.predict_proba(x[va])[:,1])
  a=macro(yv,np.column_stack(pv));trials.append(dict(head=head,C=c,validation_macro_ap=a))
  if a>best:best=a;selected[head]=(scaler,models);lock[head]=dict(C=c,validation_macro_ap=a)
scaler=StandardScaler().fit(scores[tr]);x=scaler.transform(scores).astype(np.float32);yt=rows[tasks].to_numpy();best=-1
def mlp(width,seed):
 from torch import nn
 torch.manual_seed(seed);net=nn.Sequential(nn.Linear(50,width),nn.ReLU(),nn.Dropout(.5),nn.Linear(width,12));nn.init.normal_(net[-1].weight,std=.001);nn.init.zeros_(net[-1].bias);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01);xt=torch.tensor(x[tr]);xv=torch.tensor(x[va]);labels=torch.tensor(y,dtype=torch.float32);obs=torch.isfinite(labels);bv=-1
 for ep in range(201):
  if ep:net.train();opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(net(xt)[obs],labels[obs]);loss.backward();opt.step()
  if ep%5==0 or ep==1:
   net.eval()
   with torch.no_grad():p=torch.sigmoid(net(xv)).numpy()
   sc=macro(yv,p)
   if sc>bv+1e-8:bv=sc;epoch=ep;state={k:v.detach().clone() for k,v in net.state_dict().items()}
  if ep>=50 and ep-epoch>=40:break
 return dict(width=width,seed=seed,epoch=epoch,state=state),bv
for w in [32,64]:
 models=[]
 for seed in SEEDS:m,_=mlp(w,seed);models.append(m)
 ps=[]
 for m in models:
  from torch import nn
  net=nn.Sequential(nn.Linear(50,w),nn.ReLU(),nn.Dropout(.5),nn.Linear(w,12));net.load_state_dict(m['state']);net.eval()
  with torch.no_grad():ps.append(torch.sigmoid(net(torch.tensor(x[va]))).numpy())
 a=macro(yv,np.mean(ps,axis=0));trials.append(dict(head='MLP',width=w,validation_macro_ap=a))
 if a>best:best=a;selected['MLP']=(scaler,models);lock['MLP']=dict(width=w,seeds=SEEDS,validation_macro_ap=a)
chosen=max(lock,key=lambda k:lock[k]['validation_macro_ap']);(H/'selection_lock.json').write_text(json.dumps(dict(method='GSEApy ssGSEA',version=gp.__version__,gmt_sha256=hashlib.sha256(G.read_bytes()).hexdigest(),n_pathways=50,split=[906,302,302],scaler_fit_n=906,choices=lock,selected=chosen,trials=trials,test_used_for_selection=False,score_stage='computed from archived matched-DMSO-centered train-only ComBat responses before gene-wise scaling'),indent=2)+'\n')
records=[];pred={}
for head,(sc,models) in selected.items():
 xx=sc.transform(scores).astype(np.float32)
 if head=='MLP':
  ps=[]
  for m in models:
   from torch import nn
   w=m['width'];net=nn.Sequential(nn.Linear(50,w),nn.ReLU(),nn.Dropout(.5),nn.Linear(w,12));net.load_state_dict(m['state']);net.eval()
   with torch.no_grad():ps.append(torch.sigmoid(net(torch.tensor(xx))).numpy())
  p=np.mean(ps,axis=0)
 else:p=np.column_stack([m.predict_proba(xx)[:,1] for m in models])
 pred[head]=p;r=dict(model='Bio_ssGSEA50_'+head,kind='bio',head=head,validation_macro_ap=macro(yt[va],p[va]))
 for j,t in enumerate(tasks):msk=np.isfinite(yt[te,j]);r[t]=average_precision_score(yt[te,j][msk],p[te,j][msk])
 for s in ['NR','SR']:r[s+'_macro']=float(np.mean([r[t] for t in tasks if t.startswith(s+'-')]))
 r['ALL_macro']=float(np.mean([r[t] for t in tasks]));records.append(r)
joblib.dump(selected,H/'ssGSEA_models.joblib',compress=3);pd.DataFrame(records).to_csv(H/'results.tsv',sep='\t',index=False);np.savez_compressed(H/'predictions.npz',ids=d['ids'],tasks=tasks,**pred)
print(pd.DataFrame(records)[['model','validation_macro_ap','NR_macro','SR_macro','ALL_macro']].to_string(index=False));print('selected',chosen)
