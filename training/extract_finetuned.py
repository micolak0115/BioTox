import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'work/chemical'
HERE.mkdir(parents=True,exist_ok=True)
import finetune_shared as f
torch.set_num_threads(2)
rows=pd.read_csv(ROOT/'data/shared/single/compound_metadata.csv')
for name in ['GraphMVP','ChemBERTa']:
    out=HERE/(name+'_finetuned.npz')
    if out.exists():
        raise FileExistsError(out)
    if name=='GraphMVP':
        Model,collate=f.graph_setup();model=Model()
    else:
        from transformers import AutoTokenizer
        path=f.MODEL_ROOT/'ChemBERTa-100M-MLM'
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        model=f.ChemModel(path);collate=f.chem_collate(tokenizer)
    model.load_state_dict(torch.load(Path(os.getenv('FINETUNED_DIR',ROOT/'models/tox21_trained'))/name/'best.pt',map_location='cpu',weights_only=True))
    model.eval();features=[];probabilities=[]
    def hook(module,inputs):
        features.append(inputs[0].detach().numpy().copy())
    handle=model.head.register_forward_pre_hook(hook)
    with torch.inference_mode():
        for x,y in DataLoader(f.SmilesDS(rows),batch_size=16,collate_fn=collate):
            probabilities.append(torch.sigmoid(model(x)).numpy())
    handle.remove()
    np.savez_compressed(out,ids=rows.inchikey.to_numpy(dtype=str),embedding=np.concatenate(features),probability=np.concatenate(probabilities))
    print('Extracted',name,flush=True)
    del model
