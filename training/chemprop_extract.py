import os
import argparse
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'work/chemical'
HERE.mkdir(parents=True,exist_ok=True)
from chemprop.utils import load_checkpoint
from chemprop.data import MoleculeDataset, MoleculeDatapoint, MoleculeDataLoader

torch.set_num_threads(2)
rows=pd.read_csv(ROOT/'data/shared/single/compound_metadata.csv')
checkpoint=Path(os.getenv('CHEMPROP_DIR',ROOT/'models/tox21_trained/Chemprop'))/'fold_0/model_0/model.pt'
context = getattr(torch.serialization,'safe_globals',None)
with context([argparse.Namespace]) if context else nullcontext():
    model=load_checkpoint(str(checkpoint),device=torch.device('cpu')).eval()
data=MoleculeDataset([MoleculeDatapoint(smiles=[s]) for s in rows.smiles_canon])
features,probabilities=[],[]
with torch.inference_mode():
    for batch in MoleculeDataLoader(dataset=data,batch_size=64,num_workers=0):
        graph=batch.batch_graph()
        features.append(model.fingerprint(graph,fingerprint_type='MPN').numpy())
        probabilities.append(model(graph).numpy())
np.savez_compressed(HERE/'Chemprop_bio.npz',ids=rows.inchikey.to_numpy(dtype=str),embedding=np.concatenate(features),probability=np.concatenate(probabilities))
print('Saved Chemprop embeddings and probabilities',flush=True)
