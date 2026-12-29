from pathlib import Path
import sys, os, json, itertools, time
root=Path(__file__).resolve().parent
output=Path(os.getenv('RESULTS',root.parent/'work/chemical'))
output.mkdir(exist_ok=True,parents=True)
import pipeline
CHEM=root.parent/'data/chem'
import numpy as np,pandas as pd,torch
from stage1.trainer import UndirectedMPNN, primary_metric, MaskedBCELoss
from torch_geometric.loader import DataLoader
name=sys.argv[1]
folder=output/name
folder.mkdir(exist_ok=True)
torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','4')))
archive=json.loads((CHEM/'manifest.json').read_text())
settings=archive['settings']
if os.getenv('SMOKE')=='1':
    settings['epochs']=1
base=root.parent/'data/bio'
d=np.load(base/'single/fit_data.npz')
tasks=list(d['tasks'])
parts={}
for split in ('train','valid','test'):
    path=root.parent/'data'/('chem/single' if split == 'train' else 'shared/single')/f'split_{split}.csv'
    assert pipeline.digest(path)==archive['split_sha256'][split]
    frame=pd.read_csv(path)
    assert frame.inchikey.is_unique
    if split=='test':frame[tasks]=np.nan
    ix=frame.index[frame.inchikey.isin(d['ids'])]
    assert set(frame.loc[ix,'inchikey'])==set(d['ids'][d[split]])
    parts[split]=frame
assert [len(f) for f in parts.values()]==[6538,302,302]
groups=[set(f.smiles_canon.map(pipeline.get_scaffold)) for f in parts.values()]
assert all(not x.intersection(z) for x,z in itertools.combinations(groups,2))
pipeline.seed_all(1)
print('validated',name,settings,flush=True)
if name=='ECFP4':
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    import joblib
    from scipy.sparse import csr_matrix
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    def fp(s):return gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))
    x={k:csr_matrix(np.stack(f.smiles_canon.map(fp)).astype(float)) for k,f in parts.items()}
    results=[]
    best=-1
    for c in [.001,.01,.1,1.,10.,100.]:
        models=[];scores=[]
        for t in tasks:
            y=parts['train'][t].values
            m=np.isfinite(y)
            model=LogisticRegression(C=c,class_weight=None,solver='liblinear',max_iter=5000,tol=1e-6,random_state=1).fit(x['train'][m],y[m])
            assert model.n_iter_[0]<5000
            v=parts['valid'][t].values
            m=np.isfinite(v)
            scores.append(average_precision_score(v[m],model.predict_proba(x['valid'][m])[:,1]))
            models.append(model)
        score=float(np.mean(scores))
        results.append([c,score])
        if score>best:
            best=score
            joblib.dump(models,folder/'lr.joblib')
    pd.DataFrame(results,columns=['C','validation_AP']).to_csv(folder/'history.tsv',sep='\t',index=False)
    models=joblib.load(folder/'lr.joblib')
    keys=pd.Index(np.concatenate([f.inchikey.values for f in parts.values()]))
    pos=keys.get_indexer(d['ids'])
    assert (pos>=0).all()
    from scipy.sparse import vstack
    bits=vstack(list(x.values())).tocsr()[pos]
    np.savez_compressed(folder/'features.npz',ids=d['ids'],embedding=bits.toarray().astype('uint8'),logits=np.column_stack([m.decision_function(bits) for m in models]))
    print(results)
    sys.exit()
class Trace(UndirectedMPNN):
    def _train_epoch(self,model,loader,optimizer,criterion,device):
        assert criterion.pos_weight is None
        self.start=time.time()
        self.loss=super()._train_epoch(model,loader,optimizer,criterion,device)
        return self.loss
    @torch.no_grad()
    def _eval_epoch(self,model,loader,device):
        model.eval()
        z=[];y=[]
        for batch in loader:
            batch=batch.to(device)
            z.append(model(batch));y.append(batch.y.float())
        z,y=torch.cat(z),torch.cat(y)
        scores=pipeline.compute_metrics(torch.sigmoid(z).cpu().numpy(),y.cpu().numpy(),self.task_mode)
        ap=primary_metric(scores,self.task_mode)
        record=[len(history)+1,self.loss,MaskedBCELoss()(z,y).item(),ap,time.time()-self.start]
        history.append(record)
        pd.DataFrame(history,columns=['epoch','train_batch_BCE','valid_BCE','valid_AP','seconds']).to_csv(folder/'history.tsv',sep='\t',index=False)
        print(record,flush=True)
        return scores
history=[]
graphs={k:pipeline.graph_dataset(f,tasks) for k,f in parts.items()}
device=os.environ.get('DEVICE','cpu')
if device=='cuda':
    assert torch.cuda.is_available()
    print('GPU',torch.cuda.get_device_name(0))
model=pipeline.GNN_ENCODERS[name](input_dim=2,output_dim=12,task_cols=tasks,seed=1,device=device,task_mode=pipeline.TASK_MODE,**{k:v for k,v in settings.items() if k!='batch_size'})
checkpoint=folder/'best.pt'
trainer=Trace(task_mode=pipeline.TASK_MODE,lr=settings['lr'],epochs=settings['epochs'],seed=1,patience=settings['patience'],min_delta=settings['min_delta'],device=device,save_path=str(checkpoint))
model=trainer.fit(pipeline.loaders_for(graphs,settings['batch_size'],1),model,pos_weight=None)
ck=torch.load(checkpoint,map_location='cpu')
assert all(torch.equal(ck['model_state_dict'][k],v.cpu()) for k,v in model.state_dict().items())
model.eval().requires_grad_(False)
all_graphs=sum([list(g) for g in graphs.values()],[])
keys=pd.Index(np.concatenate([f.inchikey.values for f in parts.values()]))
pos=keys.get_indexer(d['ids'])
assert (pos>=0).all()
h=[];z=[]
with torch.no_grad():
    for batch in DataLoader([all_graphs[i] for i in pos],batch_size=64,shuffle=False):
        a=model.encode(batch.to(device))
        h.append(a.cpu().numpy())
        z.append(model.project(a).cpu().numpy())
assert np.vstack(h).shape==(1510,300)
assert next(model.parameters()).device.type==device
assert np.isfinite(np.vstack(z)).all() and np.isfinite(np.vstack(h)).all()
np.savez_compressed(folder/'features.npz',ids=d['ids'],embedding=np.vstack(h),logits=np.vstack(z))
print('locked',ck['epoch'],ck['best_score'])
