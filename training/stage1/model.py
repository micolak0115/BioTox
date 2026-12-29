"""Edge-aware molecular GNNs compatible with the SNAP convolution layout."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.utils import add_self_loops, degree, softmax

sys.path.append(str(Path(__file__).parents[1]))
from stage1.featurizer import NUM_ATOMIC_NUM, NUM_BOND_DIR, NUM_BOND_TYPE, NUM_CHIRALITY


# SNAP/Pretrain-GNN reserves extra embedding rows beyond atomic numbers 1..118
# for special tokens, while molecule featurization itself emits indices 0..117.
NUM_ATOM_TYPE = NUM_ATOMIC_NUM + 2
NUM_CHIRALITY_TAG = NUM_CHIRALITY
NUM_BOND_TYPE_EMBED = NUM_BOND_TYPE + 2
NUM_BOND_DIRECTION = NUM_BOND_DIR
SELF_LOOP_BOND_TYPE_INDEX = NUM_BOND_TYPE


def _self_loop_edge_attr(x, edge_attr):
    self_loop_attr = torch.zeros((x.size(0), 2), dtype=edge_attr.dtype, device=edge_attr.device)
    self_loop_attr[:, 0] = SELF_LOOP_BOND_TYPE_INDEX
    return self_loop_attr


class PretrainGINConv(MessagePassing):
    def __init__(self, emb_dim, aggr="add"):
        super().__init__(aggr=aggr)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim),
        )
        self.edge_embedding1 = nn.Embedding(NUM_BOND_TYPE_EMBED, emb_dim)
        self.edge_embedding2 = nn.Embedding(NUM_BOND_DIRECTION, emb_dim)
        nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

    def forward(self, x, edge_index, edge_attr):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        edge_attr = torch.cat((edge_attr, _self_loop_edge_attr(x, edge_attr)), dim=0)
        edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)

    def message(self, x_j, edge_attr):
        return x_j + edge_attr

    def update(self, aggr_out):
        return self.mlp(aggr_out)


class PretrainGCNConv(MessagePassing):
    def __init__(self, emb_dim, aggr="add"):
        super().__init__(aggr=aggr)
        self.linear = nn.Linear(emb_dim, emb_dim)
        self.edge_embedding1 = nn.Embedding(NUM_BOND_TYPE_EMBED, emb_dim)
        self.edge_embedding2 = nn.Embedding(NUM_BOND_DIRECTION, emb_dim)
        nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

    def forward(self, x, edge_index, edge_attr):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        edge_attr = torch.cat((edge_attr, _self_loop_edge_attr(x, edge_attr)), dim=0)
        edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        row, col = edge_index
        deg = degree(row, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        x = self.linear(x)
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings, norm=norm)

    def message(self, x_j, edge_attr, norm):
        return norm.view(-1, 1) * (x_j + edge_attr)


class PretrainGATConv(MessagePassing):
    def __init__(self, emb_dim, heads=2, negative_slope=0.2, aggr="add"):
        super().__init__(aggr=aggr, node_dim=0)
        self.emb_dim = emb_dim
        self.heads = heads
        self.negative_slope = negative_slope
        self.weight_linear = nn.Linear(emb_dim, heads * emb_dim)
        self.att = nn.Parameter(torch.Tensor(1, heads, 2 * emb_dim))
        self.bias = nn.Parameter(torch.Tensor(emb_dim))
        self.edge_embedding1 = nn.Embedding(NUM_BOND_TYPE_EMBED, heads * emb_dim)
        self.edge_embedding2 = nn.Embedding(NUM_BOND_DIRECTION, heads * emb_dim)
        nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        nn.init.xavier_uniform_(self.edge_embedding2.weight.data)
        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.att)
        zeros(self.bias)

    def forward(self, x, edge_index, edge_attr):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        edge_attr = torch.cat((edge_attr, _self_loop_edge_attr(x, edge_attr)), dim=0)
        edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        x = self.weight_linear(x).view(-1, self.heads, self.emb_dim)
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)

    def message(self, edge_index, x_i, x_j, edge_attr):
        edge_attr = edge_attr.view(-1, self.heads, self.emb_dim)
        x_j = x_j + edge_attr
        alpha = (torch.cat([x_i, x_j], dim=-1) * self.att).sum(dim=-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)
        # Group by source to match the published SNAP/TopExpert operator.
        alpha = softmax(alpha, edge_index[0])
        return x_j * alpha.view(-1, self.heads, 1)

    def update(self, aggr_out):
        return aggr_out.mean(dim=1) + self.bias

class PretrainGraphSAGEConv(MessagePassing):
    def __init__(self, emb_dim, aggr="mean"):
        super().__init__(aggr=aggr)
        self.linear = nn.Linear(emb_dim, emb_dim)
        self.edge_embedding1 = nn.Embedding(NUM_BOND_TYPE_EMBED, emb_dim)
        self.edge_embedding2 = nn.Embedding(NUM_BOND_DIRECTION, emb_dim)
        nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

    def forward(self, x, edge_index, edge_attr):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        edge_attr = torch.cat((edge_attr, _self_loop_edge_attr(x, edge_attr)), dim=0)
        edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        x = self.linear(x)
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)

    def message(self, x_j, edge_attr):
        return x_j + edge_attr

    def update(self, aggr_out):
        return F.normalize(aggr_out, p=2, dim=-1)

class UndirectedMPNN(nn.Module):

    def __init__(
        self,
        input_dim=None,
        hidden_dim=None,
        output_dim=None,
        n_layers=None,
        gnn_type=None,
        dropout=0.2,
        graph_pooling="mean",
        JK="last",
        task_cols=None,
        task_family_heads=False,
        task_family_head_type="linear",
        task_family_hidden_dim=256,
        task_family_dropout=0.1,
        task_mode="binary_classification",
        lr=1e-3,
        epochs=100,
        seed=42,
        save_path=None,
        patience=None,
        min_delta=0.0,
        residual=False,
        **kwargs,
    ):
        super().__init__()

        self.gnns = None
        self.batch_norms = None
        self.project = None

        self.dropout = dropout
        self.graph_pooling = graph_pooling
        self.JK = JK
        self.residual = bool(residual)
        self.task_cols = list(task_cols or [])
        self.task_family_heads = bool(task_family_heads)
        self.task_family_head_type = task_family_head_type
        self.task_family_hidden_dim = int(task_family_hidden_dim)
        self.task_family_dropout = float(task_family_dropout)

        self.task_mode = task_mode
        self.lr = lr
        self.epochs = epochs

        self.seed = seed

        self.save_path = save_path

        self.patience = patience
        self.min_delta = min_delta
        self.device = kwargs.get("device")

        if gnn_type is not None:
            if hidden_dim is None or output_dim is None or n_layers is None:
                raise ValueError(
                    "UndirectedMPNN requires hidden_dim, output_dim, and n_layers "
                    "when gnn_type is provided."
                )
            self._build_pretrain_gnn(n_layers, hidden_dim, gnn_type)
            self.project = self._make_prediction_head(
                self.graph_output_dim,
                output_dim,
            )

    def _make_prediction_head(self, input_dim, output_dim):
        if self.task_family_heads:
            from stage1.model_archive import TaskFamilyHead

            return TaskFamilyHead(
                input_dim=input_dim,
                task_cols=self.task_cols,
                task_dim=output_dim,
                head_type=self.task_family_head_type,
                hidden_dim=self.task_family_hidden_dim,
                dropout=self.task_family_dropout,
            )
        return nn.Linear(input_dim, output_dim)

    def _build_pretrain_gnn(self, n_layers, hidden_dim, gnn_type):
        if n_layers < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        self.num_layer = int(n_layers)
        self.emb_dim = int(hidden_dim)
        self.x_embedding1 = nn.Embedding(NUM_ATOM_TYPE, hidden_dim)
        self.x_embedding2 = nn.Embedding(NUM_CHIRALITY_TAG, hidden_dim)
        nn.init.xavier_uniform_(self.x_embedding1.weight.data)
        nn.init.xavier_uniform_(self.x_embedding2.weight.data)

        conv_map = {
            "gin": PretrainGINConv,
            "gcn": PretrainGCNConv,
            "gat": PretrainGATConv,
            "graphsage": PretrainGraphSAGEConv,
        }
        if gnn_type not in conv_map:
            raise ValueError(f"Unsupported gnn_type={gnn_type!r}")
        self.gnns = nn.ModuleList([conv_map[gnn_type](hidden_dim) for _ in range(n_layers)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(n_layers)])

    @property
    def graph_output_dim(self):
        if self.JK == "concat":
            return (self.num_layer + 1) * self.emb_dim
        return self.emb_dim

    def _train_params(self):

        return dict(
            task_mode=self.task_mode,
            lr=self.lr,
            epochs=self.epochs,
            seed=self.seed,
            save_path=self.save_path,
            patience=self.patience,
            min_delta=self.min_delta,
            device=self.device,
        )

    def _predict_params(self):

        return dict(
            task_mode=self.task_mode,
            device=self.device,
        )

    def _pool(self, x, batch):
        if self.graph_pooling == "sum":
            return global_add_pool(x, batch)
        if self.graph_pooling == "mean":
            return global_mean_pool(x, batch)
        if self.graph_pooling == "max":
            return global_max_pool(x, batch)
        raise ValueError(f"Unsupported graph_pooling={self.graph_pooling!r}")

    def _encode_nodes(self, data):
        x = data.x.long()
        x = torch.stack([
            x[:, 0].clamp(min=0, max=NUM_ATOM_TYPE - 1),
            x[:, 1].clamp(min=0, max=NUM_CHIRALITY_TAG - 1),
        ], dim=1)
        x = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])
        h_list = [x]
        for layer in range(self.num_layer):
            h = self.gnns[layer](h_list[layer], data.edge_index, data.edge_attr.long())
            norm = self.batch_norms[layer]
            if self.training and h.size(0) == 1:
                # BatchNorm cannot estimate variance from a single atom.
                h = F.batch_norm(
                    h, norm.running_mean, norm.running_var,
                    norm.weight, norm.bias, training=False, eps=norm.eps,
                )
            else:
                h = norm(h)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.dropout, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.dropout, training=self.training)
            h_list.append(h_list[layer] + h if self.residual else h)

        if self.JK == "concat":
            return torch.cat(h_list, dim=1)
        if self.JK == "last":
            return h_list[-1]
        if self.JK == "max":
            return torch.max(torch.stack(h_list, dim=0), dim=0)[0]
        if self.JK == "sum":
            return torch.sum(torch.stack(h_list, dim=0), dim=0)
        raise ValueError(f"Unsupported JK={self.JK!r}")

    def encode(self, data):
        x = self._encode_nodes(data)
        g = self._pool(x, data.batch)
        return g

    def forward(self, data):
        g = self.encode(data)
        out = self.project(g)
        return out.squeeze(-1) if out.shape[-1] == 1 else out

    def fit(self, split, pos_weight=None, **kwargs):

        from stage1.trainer import UndirectedMPNN as Trainer

        trainer = Trainer(
            **self._train_params(),
            **kwargs,
        )

        return trainer.fit(
            split,
            self,
            pos_weight=pos_weight,
        )

    def predict(self, split, **kwargs):

        from stage1.trainer import UndirectedMPNN as Trainer

        trainer = Trainer(
            **self._predict_params(),
            **kwargs,
        )

        return trainer.predict(self, split)

    def _embed_df(self, df, smiles_col: str, device):
        """Convert a DataFrame of SMILES to frozen GNN graph embeddings [N, emb_dim]."""
        from stage1.loader import smiles_to_pyg
        from torch_geometric.data import Batch as PyGBatch

        smiles_list = df[smiles_col].astype(str).tolist()
        graphs = [smiles_to_pyg(s) for s in smiles_list]
        self.eval()
        with torch.no_grad():
            batch = PyGBatch.from_data_list(graphs).to(device)
            return self.encode(batch).cpu()   # [N, graph_output_dim]

    def fit_probe(
        self,
        df_split,
        smiles_col: str,
        task_cols: list,
        task_mode: str,
        probe_type: str = "linear",
        hidden_dim: int = 256,
        dropout: float = 0.1,
        lr: float = 1e-3,
        epochs: int = 10,
        batch_size: int = 256,
        patience: int = None,
        min_delta: float = 0.0,
        pos_weight=None,
        save_path: str = None,
        seed: int = 42,
        chem_proj_dim: int = None,  # accepted for API compat; no longer used (projection folded into first MLP layer)
        device=None,
    ):
        """
        Freeze backbone; train a linear/MLP probe head on pre-computed GNN
        embeddings from the matched train split.  Evaluates early stopping
        on matched valid.  Saves head to save_path/gnn_probe_head.pt.
        """
        import copy
        from stage1.trainer import get_loss_fn, compute_metrics, init_best_score, is_better, primary_metric

        torch.manual_seed(seed)
        np.random.seed(seed)

        device = device or next(self.parameters()).device
        for p in self.parameters():
            p.requires_grad_(False)

        # Pre-compute embeddings (one pass, no grad)
        train_emb  = self._embed_df(df_split.train, smiles_col, device)  # [N_train, D]
        valid_emb  = self._embed_df(df_split.valid, smiles_col, device)

        def _labels(df):
            arr = df[task_cols].to_numpy(dtype=float)
            return torch.tensor(arr, dtype=torch.float32)

        train_lbl = _labels(df_split.train)
        valid_lbl = _labels(df_split.valid)

        in_dim = self.graph_output_dim
        n_tasks = len(task_cols)

        # No separate projection: proj + Linear compose to one linear map (LN between
        # them is not a non-linearity). The first head layer projects directly from
        # in_dim to hidden_dim, matching ProjectionMLP in bio+stage1/model.py.
        if probe_type == "linear" or hidden_dim <= 0:
            task_net = nn.Linear(in_dim, n_tasks)
        else:
            task_net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_tasks),
            )
        head = task_net
        head = head.to(device)

        if pos_weight is not None:
            pos_weight = pos_weight.to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr)

        import torch.nn.functional as _F

        def _masked_bce_loss(logits, y, pw):
            # Per-task masking: avoids flattening [N,T]→[K] which breaks pos_weight[T].
            mask = ~y.isnan()
            y_filled = y.nan_to_num(0.0)
            task_losses = []
            for t in range(logits.shape[1]):
                tm = mask[:, t]
                if not tm.any():
                    continue
                pw_t = pw[t].unsqueeze(0) if pw is not None else None
                task_losses.append(
                    _F.binary_cross_entropy_with_logits(
                        logits[tm, t], y_filled[tm, t], pos_weight=pw_t
                    )
                )
            return torch.stack(task_losses).mean() if task_losses else logits.sum() * 0.0

        best_score = init_best_score(task_mode)
        best_state = None
        no_improve = 0

        for epoch in range(1, epochs + 1):
            head.train()
            # mini-batch over pre-computed embeddings
            idx = torch.randperm(len(train_emb))
            train_loss_sum, n_batches = 0.0, 0
            for start in range(0, len(train_emb), batch_size):
                batch_idx = idx[start:start + batch_size]
                x = train_emb[batch_idx].to(device)
                y = train_lbl[batch_idx].to(device)
                if not (~y.isnan()).any():
                    continue
                optimizer.zero_grad()
                logits = head(x)
                loss = _masked_bce_loss(logits, y, pos_weight)
                loss.backward()
                optimizer.step()
                train_loss_sum += loss.item()
                n_batches += 1

            # validation
            head.eval()
            with torch.no_grad():
                valid_logits = head(valid_emb.to(device))
            valid_probs = torch.sigmoid(valid_logits).cpu()
            val_metrics = compute_metrics(
                valid_probs.numpy(), valid_lbl.numpy(), task_mode,
            )
            score = primary_metric(val_metrics, task_mode)
            train_loss = train_loss_sum / max(n_batches, 1)

            auroc = val_metrics.get("auroc", float("nan"))
            auprc = val_metrics.get("auprc", float("nan"))
            print(
                f"[GNN-probe] epoch {epoch:3d} | loss={train_loss:.4f} | "
                f"val_auroc={auroc:.4f} | val_auprc={auprc:.4f}"
            )

            if is_better(score, best_score, task_mode, min_delta):
                best_score = score
                best_state = copy.deepcopy(head.state_dict())
                no_improve = 0
            else:
                no_improve += 1
            if patience and no_improve >= patience:
                print(f"[GNN-probe] early stopping at epoch {epoch}")
                break

        if best_state is not None:
            head.load_state_dict(best_state)

        self.probe_head = head
        self._probe_meta = {
            "smiles_col":    smiles_col,
            "task_cols":     task_cols,
            "task_mode":     task_mode,
            "chem_proj_dim": chem_proj_dim,
        }

        if save_path:
            os.makedirs(save_path, exist_ok=True)
            torch.save(
                {"head_state_dict": best_state or head.state_dict(), "meta": self._probe_meta},
                os.path.join(save_path, "gnn_probe_head.pt"),
            )
            print(f"[GNN-probe] saved → {save_path}/gnn_probe_head.pt")

        return self

    def predict_probe(self, test_df, smiles_col: str = None, task_cols: list = None,
                      task_mode: str = None, device=None):
        """Embed test_df via frozen backbone + probe head → metrics dict."""
        from stage1.trainer import compute_metrics

        meta = getattr(self, "_probe_meta", {})
        smiles_col = smiles_col or meta.get("smiles_col")
        task_cols  = task_cols  or meta.get("task_cols")
        task_mode  = task_mode  or meta.get("task_mode")
        device     = device or next(self.parameters()).device

        test_emb = self._embed_df(test_df, smiles_col, device)
        with torch.no_grad():
            logits = self.probe_head(test_emb.to(device)).cpu()
        probs  = torch.sigmoid(logits).numpy()
        labels = test_df[task_cols].to_numpy(dtype=float)
        return compute_metrics(probs, labels, task_mode)


class GCN(UndirectedMPNN):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        n_layers,
        dropout=0.2,
        **kwargs,
    ):

        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            n_layers=n_layers,
            gnn_type="gcn",
            dropout=dropout,
            **kwargs,
        )


class GAT(UndirectedMPNN):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        n_layers,
        heads=4,
        dropout=0.2,
        **kwargs,
    ):

        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            n_layers=n_layers,
            gnn_type="gat",
            dropout=dropout,
            **kwargs,
        )


class GIN(UndirectedMPNN):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        n_layers,
        dropout=0.0,
        mlp_dropout=0.2,
        **kwargs,
    ):

        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            n_layers=n_layers,
            gnn_type="gin",
            dropout=dropout,
            **kwargs,
        )


class GraphSAGE(UndirectedMPNN):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        n_layers,
        dropout=0.2,
        **kwargs,
    ):

        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            n_layers=n_layers,
            gnn_type="graphsage",
            dropout=dropout,
            **kwargs,
        )


GNN_ENCODERS = {
    "GCN": GCN,
    "GAT": GAT,
    "GIN": GIN,
    "GraphSAGE": GraphSAGE,
}


def __getattr__(name):
    """Resolve legacy components only when a legacy caller asks for them."""
    if name == "CHEM_ENCODERS":
        return {"Fingerprint": __getattr__("Fingerprint"), **GNN_ENCODERS, **__getattr__("TF_ENCODERS")}
    if name in {
        "Fingerprint", "FeatureProbeModel", "TaskFamilyHead", "TaskFamilySequenceClassifier",
        "Transformer", "ChemBerta", "MoLFormer", "TF_ENCODERS",
    }:
        from stage1 import model_archive

        return getattr(model_archive, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
