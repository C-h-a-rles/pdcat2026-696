"""Dense multi-head graph attention over the Agent-Task pairwise graph.

This is the pairwise baseline of doc section 7.2: the task node is connected to
every agent that covers at least one required skill, and agents are connected
through cheap communication links or complementary capabilities.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mlp import make_mlp
from .readout import make_readout


class DenseGATLayer(nn.Module):
    """One multi-head attention layer with dense boolean masking."""

    def __init__(self, dim: int, heads: int, dropout: float,
                 negative_slope: float = 0.2):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("hidden dim must be divisible by the number of heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout
        self.slope = negative_slope

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        h, hd = self.heads, self.head_dim
        q = self.q(x).view(b, n, h, hd)
        k = self.k(x).view(b, n, h, hd)
        v = self.v(x).view(b, n, h, hd)
        e = torch.einsum("bnhd,bmhd->bnmh", q, k) / math.sqrt(hd)
        e = F.leaky_relu(e, self.slope)
        e = e.masked_fill(~adj.unsqueeze(-1), -1e9)
        a = torch.softmax(e, dim=2)
        a = F.dropout(a, self.dropout, training=self.training)
        out = torch.einsum("bnmh,bmhd->bnhd", a, v).reshape(b, n, h * hd)
        return self.norm(x + self.proj(out))


def member_readout(node_emb: torch.Tensor, incidence: torch.Tensor) -> torch.Tensor:
    """Mean-pool the agent embeddings of every candidate coalition.

    ``node_emb``: [B, K + 1, H] (row 0 is the task node)
    ``incidence``: [B, K + 1, M]
    """

    agent_emb = node_emb[:, 1:, :]
    agent_inc = incidence[:, 1:, :]
    pooled = torch.einsum("bkm,bkh->bmh", agent_inc, agent_emb)
    degree = agent_inc.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
    return pooled / degree


class GATCoalitionScorer(nn.Module):
    """GAT encoder + the same coalition readout head used by the HGNN."""

    def __init__(self, node_dim: int, feat_dim: int, hidden: int = 64,
                 layers: int = 2, heads: int = 4, head_layers: int = 2,
                 dropout: float = 0.1, readout: str = "mean"):
        super().__init__()
        self.inp = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList(
            [DenseGATLayer(hidden, heads, dropout) for _ in range(layers)]
        )
        self.readout = make_readout(readout, hidden, dropout)
        self.head = make_mlp(hidden + feat_dim, hidden, 1, head_layers, dropout)

    def encode(self, node_feat: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = self.inp(node_feat)
        for layer in self.layers:
            x = layer(x, adj)
        return x

    def forward(self, node_feat: torch.Tensor, adj: torch.Tensor,
                incidence: torch.Tensor, cand_feat: torch.Tensor) -> torch.Tensor:
        emb = self.encode(node_feat, adj)
        pooled = self.readout(emb, incidence)
        return self.head(torch.cat([pooled, cand_feat], dim=-1)).squeeze(-1)
