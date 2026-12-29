"""Run the four original PyG checkpoints on bio molecules, using CPU."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader
import pipeline

root = Path(__file__).resolve().parents[1]
rows = pd.read_csv(root/'data/shared/single/compound_metadata.csv')
tasks = np.load(root/'data/bio/single/fit_data.npz')['tasks'].tolist()
graphs = pipeline.graph_dataset(rows,tasks)
cfg = json.loads((root/'data/chem/manifest.json').read_text())['settings']
cfg.pop('batch_size')
torch.set_num_threads(2)
for name in ['GCN','GAT','GIN','GraphSAGE']:
    folder = root/'models/tox21_trained'/name
    net = pipeline.GNN_ENCODERS[name](input_dim=2,output_dim=12,task_cols=tasks,
            seed=1,device='cpu',task_mode=pipeline.TASK_MODE,**cfg)
    net.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=False)['model_state_dict'])
    net.eval()
    with torch.inference_mode():
        z = torch.cat([net.encode(b) for b in DataLoader(graphs,batch_size=64)])
        logits = net.project(z).numpy()
    a = np.load(folder/'features.npz')
    np.testing.assert_array_equal(a['ids'],rows.inchikey)
    error = abs(logits-a['logits']).max()
    from scipy.special import expit
    probability_error = np.max(np.abs(expit(logits)-expit(a['logits'])))
    print(name,'maximum absolute probability error', probability_error,flush=True)
    assert probability_error < 1e-4
    print(name,'maximum absolute logit error',error,flush=True)
    np.testing.assert_allclose(logits,a['logits'],atol=5e-4,rtol=1e-5)
    np.testing.assert_allclose(z.numpy(),a['embedding'],atol=5e-4,rtol=1e-5)
