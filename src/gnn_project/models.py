"""The three architectures used in the empirical comparison."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, MessagePassing, SAGEConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm


class GCN(nn.Module):
    """GCN with optional residual hidden layers."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 dropout: float, num_layers: int = 2, residual: bool = False):
        super().__init__()
        if num_layers < 2:
            raise ValueError("GCN requires at least two layers")
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.hidden_convs = nn.ModuleList(
            GCNConv(hidden_channels, hidden_channels) for _ in range(num_layers - 2)
        )
        self.hidden_norms = nn.ModuleList(
            nn.LayerNorm(hidden_channels) for _ in range(num_layers - 2)
        ) if residual else nn.ModuleList()
        self.dropout = dropout
        self.residual = residual

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        for index, conv in enumerate(self.hidden_convs):
            update = conv(x, edge_index)
            if self.residual:
                update = self.hidden_norms[index](update)
                x = F.relu(x + update)
            else:
                x = F.relu(update)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GraphSAGE(nn.Module):
    """Full-batch GraphSAGE with optional residual hidden layers."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 dropout: float, num_layers: int = 2, residual: bool = False):
        super().__init__()
        if num_layers < 2:
            raise ValueError("GraphSAGE requires at least two layers")
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.hidden_convs = nn.ModuleList(
            SAGEConv(hidden_channels, hidden_channels) for _ in range(num_layers - 2)
        )
        self.hidden_norms = nn.ModuleList(
            nn.LayerNorm(hidden_channels) for _ in range(num_layers - 2)
        ) if residual else nn.ModuleList()
        self.dropout = dropout
        self.residual = residual

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        for index, conv in enumerate(self.hidden_convs):
            update = conv(x, edge_index)
            if self.residual:
                update = self.hidden_norms[index](update)
                x = F.relu(x + update)
            else:
                x = F.relu(update)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GPRPropagation(MessagePassing):
    """Learnable Generalized PageRank propagation with symmetric normalization."""

    def __init__(self, hops: int = 10, alpha: float = 0.1):
        super().__init__(aggr="add", flow="source_to_target")
        self.hops = hops
        coeffs = [alpha * (1.0 - alpha) ** k for k in range(hops)]
        coeffs.append((1.0 - alpha) ** hops)
        self.temp = nn.Parameter(torch.tensor(coeffs, dtype=torch.float))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        norm_edge, norm_weight = gcn_norm(
            edge_index, num_nodes=x.size(0), add_self_loops=True, dtype=x.dtype
        )
        result = self.temp[0] * x
        state = x
        for hop in range(1, self.hops + 1):
            state = self.propagate(norm_edge, x=state, norm=norm_weight, size=None)
            result = result + self.temp[hop] * state
        return result

    def message(self, x_j: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        return norm.view(-1, 1) * x_j


class GPRGNN(nn.Module):
    """Feature MLP followed by trainable multi-hop GPR propagation."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float,
        hops: int = 10,
        alpha: float = 0.1,
        num_layers: int = 2,
        residual: bool = False,
    ):
        super().__init__()
        if num_layers < 2:
            raise ValueError("GPR-GNN requires at least two feature layers")
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, out_channels)
        self.hidden_lins = nn.ModuleList(
            nn.Linear(hidden_channels, hidden_channels) for _ in range(num_layers - 2)
        )
        self.hidden_norms = nn.ModuleList(
            nn.LayerNorm(hidden_channels) for _ in range(num_layers - 2)
        ) if residual else nn.ModuleList()
        self.propagation = GPRPropagation(hops=hops, alpha=alpha)
        self.dropout = dropout
        self.residual = residual

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        for index, linear in enumerate(self.hidden_lins):
            update = linear(x)
            if self.residual:
                update = self.hidden_norms[index](update)
                x = F.relu(x + update)
            else:
                x = F.relu(update)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        return self.propagation(x, edge_index)


MODEL_REGISTRY = {"GCN": GCN, "GraphSAGE": GraphSAGE, "GPR-GNN": GPRGNN}


def build_model(name: str, in_channels: int, hidden_channels: int, out_channels: int,
                dropout: float, gpr_hops: int = 10, gpr_alpha: float = 0.1,
                num_layers: int = 2, residual: bool = False) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}; choose from {', '.join(MODEL_REGISTRY)}")
    kwargs = dict(in_channels=in_channels, hidden_channels=hidden_channels,
                  out_channels=out_channels, dropout=dropout,
                  num_layers=num_layers, residual=residual)
    if name == "GPR-GNN":
        kwargs.update(hops=gpr_hops, alpha=gpr_alpha)
    return MODEL_REGISTRY[name](**kwargs)
