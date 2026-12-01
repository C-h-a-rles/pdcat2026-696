"""MLP coalition scorer: the no-topology baseline (doc section 7.1)."""
from __future__ import annotations

import torch
import torch.nn as nn


def make_mlp(in_dim: int, hidden: int, out_dim: int, layers: int,
             dropout: float) -> nn.Sequential:
    """Plain ReLU/GELU MLP used as regression head everywhere."""

    mods: list[nn.Module] = []
    d = in_dim
    for _ in range(max(int(layers) - 1, 0)):
        mods += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class CoalitionMLP(nn.Module):
    """Scores one coalition from its flat hand-crafted statistics only."""

    def __init__(self, feat_dim: int, hidden: int, head_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.net = make_mlp(feat_dim, hidden, 1, head_layers, dropout)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """``feat``: [num_coalitions, feat_dim] -> scores [num_coalitions]."""

        return self.net(feat).squeeze(-1)
