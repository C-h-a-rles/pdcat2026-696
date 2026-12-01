"""Candidate (hyperedge) representation heads.

The E2-A / E2-C comparison originally represented a candidate coalition by the
mean of its member node embeddings.  That is a linear, first-order summary of
the member *set*: it hands every encoder the member set directly, so the graph
operator cannot add set information and HGNN ties with Clique-GAT by
construction (H3 design A, ``results_h3/H3_ENV_A_RESULTS.md``).

This module keeps that mean as the default readout and adds a nonlinear,
permutation-invariant hyperedge encoder that can express member interactions the
mean pools away.  ``mean`` is the uniform-attention, identity-MLP special case
of ``attn``, so switching the readout never changes the interface.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def member_embeddings(node_emb: torch.Tensor, incidence: torch.Tensor):
    """Member embeddings and validity mask of every candidate hyperedge.

    ``node_emb``: ``[B, K + 1, H]`` (row 0 is the task node)
    ``incidence``: ``[B, K + 1, M]``
    Returns ``([B, M, K, H], [B, M, K])``: one row per candidate, one entry per
    pool agent, zero where the agent is not a member of that hyperedge.
    """
    emb = node_emb[:, 1:, :]
    inc = incidence[:, 1:, :]
    members = torch.einsum("bkm,bkh->bmkh", inc, emb)
    mask = inc.transpose(1, 2) > 0
    return members, mask


class MemberMean(nn.Module):
    """Original readout: mean of the member node embeddings (no parameters)."""

    def forward(self, node_emb: torch.Tensor,
                incidence: torch.Tensor) -> torch.Tensor:
        inc = incidence[:, 1:, :]
        pooled = torch.einsum("bkm,bkh->bmh", inc, node_emb[:, 1:, :])
        degree = inc.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        return pooled / degree


class HyperedgeAttention(nn.Module):
    """Nonlinear hyperedge encoder: attention pooling over the member set.

    Each candidate forms its own permutation-invariant summary by scoring its
    members with a learned query and mixing per-member MLP features.  Uniform
    attention with an identity member MLP recovers the mean readout, so this
    strictly generalises it; the extra capacity is what lets a hyperedge-level
    representation express interactions a linear mean cannot.
    """

    def __init__(self, dim: int, dropout: float = 0.1, bottleneck: int = 2):
        super().__init__()
        hidden = max(dim // max(bottleneck, 1), 8)
        self.member = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.query = nn.Linear(dim, 1)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, node_emb: torch.Tensor,
                incidence: torch.Tensor) -> torch.Tensor:
        members, mask = member_embeddings(node_emb, incidence)
        h = self.member(members)
        score = self.query(h).squeeze(-1)
        score = score.masked_fill(~mask, -1e9)
        alpha = torch.softmax(score, dim=-1)
        alpha = alpha * mask.to(alpha.dtype)          # empty candidates -> zeros
        alpha = F.dropout(alpha, self.dropout, training=self.training)
        pooled = torch.einsum("bmk,bmkh->bmh", alpha, h)
        return self.norm(pooled)


class NodeSum(nn.Module):
    """First-order readout: per-node nonlinear scores, averaged over members.

    Unlike ``member_readout`` this puts no learned joint pooling on top of the
    member set: the candidate representation is a *linear* aggregate of per-node
    features.  Any member--member interaction therefore has to be produced by the
    encoder.  Used to test whether a model's advantage comes from the encoder or
    from the readout being able to recombine raw member information.
    """

    def __init__(self, dim: int, dropout: float = 0.1, bottleneck: int = 2):
        super().__init__()
        hidden = max(dim // max(bottleneck, 1), 8)
        self.node = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, node_emb: torch.Tensor,
                incidence: torch.Tensor) -> torch.Tensor:
        inc = incidence[:, 1:, :]
        h = self.node(node_emb[:, 1:, :])
        h = F.dropout(h, self.dropout, training=self.training)
        pooled = torch.einsum("bkm,bkh->bmh", inc, h)
        degree = inc.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        return self.norm(pooled / degree)


#: Registered candidate readouts.  ``mean`` reproduces the frozen E2-A/E2-C
#: behaviour; ``attn`` is the hyperedge-level nonlinear encoder.
READOUTS = ("mean", "attn", "nodesum")


def make_readout(name: str, dim: int, dropout: float = 0.1) -> nn.Module:
    if name == "mean":
        return MemberMean()
    if name == "attn":
        return HyperedgeAttention(dim, dropout)
    if name == "nodesum":
        return NodeSum(dim, dropout)
    raise ValueError(f"unknown readout: {name!r}")
