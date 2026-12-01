"""Coalition-hyperedge HGNN (doc section 7.3, the proposed representation).

Nodes are the candidate agents plus the task node; every admissible coalition
is a hyperedge.  The layer implements the standard symmetric hypergraph
convolution ``D_v^-1/2 H D_e^-1 H^T D_v^-1/2 X Theta`` with identity hyperedge
weights, which lets information flow inside a whole collaboration group at
once -- something a pairwise GAT can only approximate through clique expansion.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mlp import make_mlp
from .readout import make_readout


class DenseHGNNLayer(nn.Module):
    """One symmetrically normalised hypergraph convolution + residual."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.w = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, incidence: torch.Tensor) -> torch.Tensor:
        de = incidence.sum(dim=1).clamp(min=1.0)              # [B, M]
        dv = incidence.sum(dim=2).clamp(min=1.0)              # [B, N]
        x_n = x / dv.sqrt().unsqueeze(-1)
        he = torch.einsum("bnm,bnd->bmd", incidence / de.unsqueeze(1), x_n)
        out = torch.einsum("bnm,bmd->bnd", incidence / dv.sqrt().unsqueeze(-1), he)
        out = self.w(out)
        out = F.dropout(out, self.dropout, training=self.training)
        return self.norm(x + F.gelu(out))


class HGNNCoalitionScorer(nn.Module):
    """Hypergraph encoder + the same coalition readout head used by the GAT."""

    def __init__(self, node_dim: int, feat_dim: int, hidden: int = 64,
                 layers: int = 2, heads: int = 4, head_layers: int = 2,
                 dropout: float = 0.1, readout: str = "mean"):
        super().__init__()
        self.inp = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList([DenseHGNNLayer(hidden, dropout) for _ in range(layers)])
        self.readout = make_readout(readout, hidden, dropout)
        self.head = make_mlp(hidden + feat_dim, hidden, 1, head_layers, dropout)

    def encode(self, node_feat: torch.Tensor, incidence: torch.Tensor) -> torch.Tensor:
        x = self.inp(node_feat)
        for layer in self.layers:
            x = layer(x, incidence)
        return x

    def forward(self, node_feat: torch.Tensor, adj: torch.Tensor,
                incidence: torch.Tensor, cand_feat: torch.Tensor) -> torch.Tensor:
        emb = self.encode(node_feat, incidence)
        pooled = self.readout(emb, incidence)
        return self.head(torch.cat([pooled, cand_feat], dim=-1)).squeeze(-1)
