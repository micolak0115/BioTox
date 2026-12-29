"""Fine-tune pretrained chemical encoders on the shared 6,538/302/302 split."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, RobertaModel

HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE.parent/'models/pretrained'
SPLIT_DIR = HERE.parent/'data/chem/single'
TASKS = ['NR-AR','NR-AR-LBD','NR-AhR','NR-Aromatase','NR-ER','NR-ER-LBD','NR-PPAR-gamma','SR-ARE','SR-ATAD5','SR-HSE','SR-MMP','SR-p53']

def data_frames():
    return {s: pd.read_csv((SPLIT_DIR if s == 'train' else HERE.parent/'data/shared/single') / f'split_{s}.csv') for s in ('train','valid','test')}

def macro_ap(y, p):
    scores=[]
    for j in range(y.shape[1]):
        m=np.isfinite(y[:,j])
        if len(np.unique(y[m,j])) == 2: scores.append(average_precision_score(y[m,j],p[m,j]))
    return float(np.mean(scores))

class SmilesDS(Dataset):
    def __init__(self, frame): self.frame=frame.reset_index(drop=True)
    def __len__(self): return len(self.frame)
    def __getitem__(self,i):
        r=self.frame.iloc[i]
        return r.smiles_canon, r[TASKS].to_numpy(dtype=np.float32)

def chem_collate(tokenizer):
    def collate(items):
        smi, y=zip(*items)
        x=tokenizer(list(smi),padding=True,truncation=True,max_length=512,return_tensors='pt')
        return x,torch.tensor(np.stack(y),dtype=torch.float32)
    return collate

class ChemModel(nn.Module):
    def __init__(self,path):
        super().__init__(); self.encoder=RobertaModel.from_pretrained(path); self.head=nn.Linear(self.encoder.config.hidden_size,len(TASKS))
    def forward(self,x): return self.head(self.encoder(**x).last_hidden_state[:,0])

def graph_setup():
    sys.path.insert(0,str(HERE))
    from graphmvp import GNN
    from ogb.utils import smiles2graph
    from torch_geometric.data import Batch,Data
    from torch_geometric.nn import global_mean_pool
    gnn=GNN(5,300,JK='last',gnn_type='gin')
    ck=torch.load(MODEL_ROOT/'GraphMVP/model.pth',map_location='cpu',weights_only=True)
    gnn.atom_encoder.atom_embedding_list[1]=nn.Embedding(4,300)
    gnn.load_state_dict(ck,strict=True)
    class GraphModel(nn.Module):
        def __init__(self):
            super().__init__(); self.encoder=gnn; self.head=nn.Linear(300,len(TASKS))
        def forward(self,b): return self.head(global_mean_pool(self.encoder(b),b.batch))
    def collate(items):
        smiles,ys=zip(*items); graphs=[]
        for s in smiles:
            g=smiles2graph(s)
            if (g['node_feat'][:,1]>=4).any(): raise ValueError('GraphMVP checkpoint cannot encode chirality category')
            graphs.append(Data(x=torch.from_numpy(g['node_feat']),edge_index=torch.from_numpy(g['edge_index']),edge_attr=torch.from_numpy(g['edge_feat'])))
        return Batch.from_data_list(graphs),torch.tensor(np.stack(ys),dtype=torch.float32)
    return GraphModel,collate

def masked_bce(logits,y):
    mask=torch.isfinite(y)
    return nn.functional.binary_cross_entropy_with_logits(logits[mask],y[mask])

def predict(model,loader,device,kind):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,y in loader:
            if kind=='ChemBERTa': x={k:v.to(device) for k,v in x.items()}
            else: x=x.to(device)
            ps.append(torch.sigmoid(model(x)).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys),np.concatenate(ps)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',choices=['ChemBERTa','GraphMVP'],required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--device',default='cuda'); ap.add_argument('--epochs',type=int,default=30); ap.add_argument('--patience',type=int,default=6); ap.add_argument('--batch-size',type=int,default=32); ap.add_argument('--seed',type=int,default=1); args=ap.parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable in this Python environment; run with --device cpu or repair PyTorch CUDA.')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed) if torch.cuda.is_available() else None
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device(args.device)
    frames=data_frames(); assert [len(frames[s]) for s in ('train','valid','test')]==[6538,302,302]
    assert set(frames['train'].inchikey).isdisjoint(frames['valid'].inchikey) and set(frames['train'].inchikey).isdisjoint(frames['test'].inchikey)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.model=='ChemBERTa':
        path=MODEL_ROOT/'ChemBERTa-100M-MLM'; tok=AutoTokenizer.from_pretrained(path,local_files_only=True); model=ChemModel(path); collate=chem_collate(tok)
        lr_enc=2e-5
    else:
        GraphModel,collate=graph_setup(); model=GraphModel(); lr_enc=1e-4
    loaders={s:DataLoader(SmilesDS(frames[s]),batch_size=args.batch_size,shuffle=(s=='train'),collate_fn=collate,num_workers=0) for s in frames}
    model.to(device); opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':lr_enc},{'params':model.head.parameters(),'lr':lr_enc*10}],weight_decay=1e-4)
    best=-1; best_epoch=0; wait=0; history=[]
    for epoch in range(1,args.epochs+1):
        model.train(); losses=[]
        for x,y in loaders['train']:
            if args.model=='ChemBERTa': x={k:v.to(device) for k,v in x.items()}
            else: x=x.to(device)
            y=y.to(device); opt.zero_grad(set_to_none=True); loss=masked_bce(model(x),y); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); losses.append(float(loss.detach()))
        vy,vp=predict(model,loaders['valid'],device,args.model); score=macro_ap(vy,vp); history.append({'epoch':epoch,'train_bce':float(np.mean(losses)),'valid_macro_auprc':score})
        print(f'{args.model} epoch={epoch} train_bce={np.mean(losses):.5f} valid_macro_AUPRC={score:.5f}',flush=True)
        if score>best:
            best=score;best_epoch=epoch;wait=0;torch.save(model.state_dict(),args.out/'best.pt')
        else:
            wait+=1
            if wait>=args.patience: break
    pd.DataFrame(history).to_csv(args.out/'history.tsv',sep='\t',index=False)
    model.load_state_dict(torch.load(args.out/'best.pt',map_location=device,weights_only=True))
    result={}; predrows=[]
    for split in ('valid','test'):
        y,p=predict(model,loaders[split],device,args.model); result[split]={'macro_AUPRC':macro_ap(y,p)}
        for j,t in enumerate(TASKS):
            m=np.isfinite(y[:,j]); result[split].setdefault('endpoint',{})[t]={'AUPRC':float(average_precision_score(y[m,j],p[m,j])),'AUROC':float(roc_auc_score(y[m,j],p[m,j])) if len(np.unique(y[m,j]))==2 else None,'Brier':float(brier_score_loss(y[m,j],p[m,j])),'n':int(m.sum()),'active':int(y[m,j].sum())}
            for i in np.where(m)[0]: predrows.append((split,t,frames[split].iloc[i].inchikey,int(y[i,j]),float(p[i,j])))
    pd.DataFrame(predrows,columns=['split','task','inchikey','label','probability']).to_csv(args.out/'predictions.tsv',sep='\t',index=False)
    meta={'model':args.model,'train_n':6538,'valid_n':302,'test_n':302,'selection':'validation 12-task macro AUPRC; early stopping','best_epoch':best_epoch,'best_validation_macro_AUPRC':best,'seed':args.seed,'encoder_lr':lr_enc,'head_lr':lr_enc*10,'weighted_loss':False,'results':result}
    (args.out/'metrics.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2),flush=True)
if __name__=='__main__': main()
