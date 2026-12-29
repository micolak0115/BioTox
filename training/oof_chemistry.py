"""Locked-model scaffold OOF; never reuse supervised single-split embeddings."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
os.environ['MPLCONFIGDIR']='/tmp/biotox_oof5_mpl'
import sys,json,time,importlib.util,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd,torch,joblib
from scipy.special import expit,logit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,precision_recall_curve
import pipeline as pipe
import finetune_shared as P
REPO=Path(__file__).resolve().parents[1]
ROOT=REPO/'work/experiments/chemical/oof'
ARCHIVE=REPO/'data/chem/oof'
CHEM=REPO/'data/chem'
from stage1.trainer import UndirectedMPNN
from torch_geometric.loader import DataLoader as GraphLoader
from torch.utils.data import DataLoader
MEMBERS=['GraphMVP','GCN','GIN','ECFP4','ChemBERTa']
torch.set_num_threads(2)
def dump(p,x):p.write_text(json.dumps(x,indent=2,default=str)+'\n')
def ap(y,p):
 return float(np.mean([average_precision_score(y[m,j],p[m,j]) for j in range(12) if len(np.unique(y[(m:=np.isfinite(y[:,j])),j]))==2]))
def fit_linear(x,y,c=.1):
 heads=[]
 for j in range(12):
  m=np.isfinite(y[:,j]);h=LogisticRegression(penalty='l2',C=c,solver='liblinear',max_iter=5000,tol=1e-6,random_state=1).fit(x[m],y[m,j]);assert h.n_iter_[0]<5000;heads.append(h)
 return heads
def hpredict(h,x):return np.column_stack([m.predict_proba(x)[:,1] for m in h])
def pretrained(name,folder,up,rows,va,ids,device):
 dest=folder/(name+'.npz')
 if dest.exists():return
 torch.manual_seed(11);np.random.seed(11)
 if name=='GraphMVP':Model,collate=P.graph_setup();model=Model();lr=.0001
 else:
  path=P.MODEL_ROOT/'ChemBERTa-100M-MLM';token=P.AutoTokenizer.from_pretrained(path,local_files_only=True);model=P.ChemModel(path);collate=P.chem_collate(token);lr=.00002
 model.to(device);opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':lr},{'params':model.head.parameters(),'lr':lr*10}],weight_decay=.0001)
 loaders=[DataLoader(P.SmilesDS(frame),batch_size=32,shuffle=(i==0),collate_fn=collate) for i,frame in enumerate([up,rows.iloc[va],rows])]
 best=-1;stale=0;hist=[];checkpoint=folder/(name+'_best.pt')
 for epoch in range(1,31):
  model.train();losses=[]
  for x,y in loaders[0]:
   x={k:v.to(device) for k,v in x.items()} if name=='ChemBERTa' else x.to(device)
   opt.zero_grad(set_to_none=True);loss=P.masked_bce(model(x),y.to(device));loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(float(loss.detach()))
  y,p=P.predict(model,loaders[1],device,name);score=ap(y,p);hist.append(dict(epoch=epoch,train_BCE=float(np.mean(losses)),valid_AP=score))
  pd.DataFrame(hist).to_csv(folder/(name+'_history.tsv'),sep='\t',index=False)
  print(folder.name,name,epoch,score,flush=True)
  if score>best:best=score;stale=0;torch.save(model.state_dict(),checkpoint)
  else:stale+=1
  if stale>=6:break
 model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True));model.eval();zs=[];ps=[]
 hook=model.head.register_forward_pre_hook(lambda mod,inputs:zs.append(inputs[0].detach().cpu().numpy()))
 with torch.inference_mode():
  for x,y in loaders[2]:
   x={k:v.to(device) for k,v in x.items()} if name=='ChemBERTa' else x.to(device);ps.append(torch.sigmoid(model(x)).cpu().numpy())
 hook.remove();np.savez_compressed(dest,ids=ids,embedding=np.concatenate(zs),probability=np.concatenate(ps));del model;torch.cuda.empty_cache()
def fold(f,device):
 folder=ROOT/f'fold_{f}';folder.mkdir(exist_ok=True,parents=True)
 if (folder/'predictions.npz').exists():return
 d=dict(np.load(ARCHIVE.parents[1]/f'bio/oof/fold_{f}/base.npz'));rows=pd.read_csv(ARCHIVE.parents[1]/'shared/oof/cohort.csv');up=pd.read_csv(ARCHIVE/f'fold_{f}/split_train.csv');tr,va,te=[d[k] for k in ['train','valid','test']];tasks=d['tasks'];ids=d['ids'];y=d['y']
 assert np.array_equal(rows.inchikey,ids)
 assert set(up.scaffold).isdisjoint(rows.iloc[np.r_[va,te]].scaffold)
 for a,b in [(tr,va),(tr,te),(va,te)]:assert set(rows.iloc[a].scaffold).isdisjoint(rows.iloc[b].scaffold)
 dump(folder/'split_audit.json',dict(train=tr.tolist(),valid=va.tolist(),test=te.tolist(),upstream_n=len(up),upstream_ids=up.inchikey.tolist(),held_scaffolds_excluded=True))
 settings=json.loads((CHEM/'manifest.json').read_text())['settings']
 # Original unweighted scratch GNN training and preprocessing; no test labels in training/selection.
 for name in ['GCN','GIN']:
  if (folder/(name+'.npz')).exists():continue
  pipe.seed_all(1);graphs={key:pipe.graph_dataset(frame,list(tasks)) for key,frame in [('train',up),('valid',rows.iloc[va]),('test',rows.iloc[va])]}
  model=pipe.GNN_ENCODERS[name](input_dim=2,output_dim=12,task_cols=list(tasks),seed=1,device=device,task_mode=pipe.TASK_MODE,**{k:v for k,v in settings.items() if k!='batch_size'})
  trainer=UndirectedMPNN(task_mode=pipe.TASK_MODE,lr=settings['lr'],epochs=settings['epochs'],seed=1,patience=settings['patience'],min_delta=settings['min_delta'],device=device,save_path=str(folder/(name+'_best.pt')))
  model=trainer.fit(pipe.loaders_for(graphs,settings['batch_size'],1),model,pos_weight=None);model.eval().requires_grad_(False);zs=[];ps=[]
  with torch.inference_mode():
   for batch in GraphLoader(pipe.graph_dataset(rows,list(tasks)),batch_size=64,shuffle=False):
    batch=batch.to(device);z=model.encode(batch);zs.append(z.cpu().numpy());ps.append(torch.sigmoid(model.project(z)).cpu().numpy())
  np.savez_compressed(folder/(name+'.npz'),ids=ids,embedding=np.concatenate(zs),probability=np.concatenate(ps));del model;torch.cuda.empty_cache()
 for name in ['GraphMVP','ChemBERTa']:pretrained(name,folder,up,rows,va,ids,device)
 if not (folder/'ECFP4.npz').exists():
  from rdkit.Chem import rdFingerprintGenerator
  from rdkit import Chem
  gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
  def bits(smiles):return np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles])
  h=fit_linear(bits(up.smiles_canon),up[list(tasks)].to_numpy(float),.1);x=bits(rows.smiles_canon);joblib.dump(h,folder/'ECFP4.joblib');np.savez_compressed(folder/'ECFP4.npz',ids=ids,embedding=x,probability=hpredict(h,x))
 views={n:dict(np.load(folder/(n+'.npz'))) for n in MEMBERS}
 for v in views.values():np.testing.assert_array_equal(v['ids'],ids)
 chem=np.mean([views[n]['probability'] for n in MEMBERS],axis=0)

 np.savez_compressed(folder/'predictions.npz',ids=ids,tasks=tasks,train=tr,valid=va,test=te,Chem=chem)
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--fold',type=int,choices=range(5),required=True)
 parser.add_argument('--device',default='cuda')
 args=parser.parse_args()
 fold(args.fold,args.device)
