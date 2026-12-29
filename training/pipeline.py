import hashlib
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from stage1 import splitter
from stage1.splitter import get_scaffold
from stage1.utils import seed_all
from stage1.trainer import compute_metrics
from stage1.model import GNN_ENCODERS
from stage1.loader import smiles_to_graph
TASK_MODE = 'multilabel_classification'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def graph_dataset(frame, tasks):
    graphs = []
    for smiles, targets in zip(frame["smiles_canon"], frame[tasks].to_numpy(dtype=np.float32)):
        graph = smiles_to_graph(smiles)
        if graph is None:
            raise ValueError(f"Could not construct graph for {smiles!r}")
        graph.y = torch.from_numpy(targets).unsqueeze(0)
        graphs.append(graph)
    return graphs

def loaders_for(graphs, batch_size, seed):
    return splitter.DataSplit(**{
        name: DataLoader(
            entries, batch_size=batch_size, shuffle=name == "train",
            generator=torch.Generator().manual_seed(seed),
        )
        for name, entries in graphs.items()
    })
