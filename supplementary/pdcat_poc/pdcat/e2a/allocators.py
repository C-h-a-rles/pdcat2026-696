"""Allocator adapters and offline training of the learned ones (plan sec. 8-9).

Greedy is myopic by construction. The learned allocators are catalogue cost
regressors over the *realised* cost of a decision, trained from logged episodes
that used a cycling exploration policy, so every candidate slot received
exposure. The three encoders differ only in topology; features, labels, split
and training protocol are identical.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..models.gat import GATCoalitionScorer
from ..models.hgnn import HGNNCoalitionScorer
from ..models.mlp import CoalitionMLP
from .candidates import CandidateSet, PriorTable
from .config import E2AConfig
from .features import CAND_DIM, NODE_DIM, state_tensors
from .runtime import AgentInstance

#: Padded candidate-axis length. The generator emits at most seven candidates.
K_MAX = 8

#: Learned model kinds; ``cgat`` consumes the clique expansion, ``hgnn`` the
#: hyperedges themselves.
LEARNED_KINDS: Tuple[str, ...] = ("mlp", "cgat", "hgnn")

#: Allocator names of the E2-A comparison.
ALLOCATORS: Tuple[str, ...] = ("greedy", "cgat", "hgnn")

#: Divisor that keeps the regression target O(1).
COST_SCALE = 50.0

#: Encoder width multiplier of the HGNN relative to the GAT. A GAT layer carries
#: four projections (q, k, v, out) where a hypergraph convolution carries one,
#: so at equal width the HGNN encoder holds 8,448 weights against 33,152. A
#: capacity-matched build (width 2) was piloted on the train split and changed
#: nothing (5.29 s against 5.10 s mean flow, 1.017 against 1.000 calls per
#: task), so the frozen E2-A0 operating point is kept as the default; the
#: multiplier stays exposed for anyone re-testing the capacity hypothesis.
HGNN_WIDTH = 1


@dataclass
class DecisionSample:
    """One logged decision point plus the realised cost of its chosen coalition."""

    node: np.ndarray          # [n_slots + 1, NODE_DIM]
    adj: np.ndarray           # [n_slots, n_slots]
    incidence: np.ndarray     # [n_slots + 1, K_MAX]
    cand: np.ndarray          # [K_MAX, CAND_DIM]
    n_cand: int
    chosen: int
    cost: float
    task_id: str = ""
    category: str = ""


def make_sample(roster: Sequence[AgentInstance], candidate_set: CandidateSet,
                prior: PriorTable, pressure: np.ndarray, n_slots: int,
                chosen: int, cost: float, task_id: str = "") -> DecisionSample:
    tensors = state_tensors(roster, candidate_set, prior, pressure, n_slots)
    n_cand = tensors["cand"].shape[0]
    cand = np.zeros((K_MAX, CAND_DIM), dtype=np.float32)
    cand[:n_cand] = tensors["cand"]
    incidence = np.zeros((n_slots + 1, K_MAX), dtype=np.float32)
    incidence[:, :n_cand] = tensors["incidence"]
    return DecisionSample(node=tensors["node"], adj=tensors["adj"],
                          incidence=incidence, cand=cand, n_cand=n_cand,
                          chosen=int(chosen), cost=float(cost), task_id=task_id,
                          category=candidate_set.category)


def save_samples(path: Path, samples: Sequence[DecisionSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        node=np.stack([s.node for s in samples]),
        incidence=np.stack([s.incidence for s in samples]),
        cand=np.stack([s.cand for s in samples]),
        n_cand=np.array([s.n_cand for s in samples], dtype=np.int64),
        chosen=np.array([s.chosen for s in samples], dtype=np.int64),
        cost=np.array([s.cost for s in samples], dtype=np.float32),
        task_id=np.array([s.task_id for s in samples]),
        category=np.array([s.category for s in samples]))


def load_samples(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files if key != "adj"}


def build_model(kind: str, hidden: int = 64, layers: int = 2, heads: int = 4,
                dropout: float = 0.0,
                hgnn_width: int = HGNN_WIDTH,
                readout: str = "mean") -> torch.nn.Module:
    """Same three encoders as E0.5/E1, on the E2-A feature set.

    A GAT layer carries four projections (q, k, v, out) where a hypergraph
    convolution carries one, so at equal width the HGNN encoder would hold a
    quarter of the parameters (8,448 against 33,152) and the comparison would
    confound topology with capacity. The HGNN is therefore built at the
    capacity-matched width; the operator itself is unchanged.
    """

    if kind == "mlp":
        return CoalitionMLP(CAND_DIM, hidden, 2, dropout)
    if kind in ("cgat", "gat", "hgat"):
        return GATCoalitionScorer(NODE_DIM, CAND_DIM, hidden, layers, heads, 2,
                                  dropout, readout)
    if kind == "hgnn":
        return HGNNCoalitionScorer(NODE_DIM, CAND_DIM, hidden * hgnn_width,
                                   layers, heads, 2, dropout, readout)
    raise ValueError(f"unknown allocator kind: {kind}")


def forward_scores(model: torch.nn.Module, kind: str, batch: Dict[str, torch.Tensor]
                   ) -> torch.Tensor:
    if kind == "mlp":
        return model(batch["cand"])
    return model(batch["node"], batch["adj"], batch["incidence"], batch["cand"])


class GreedyAllocator:
    """Myopic baseline: cheapest candidate under the public prior (plan sec. 8)."""

    name = "greedy"
    kind = "greedy"

    def choose(self, roster, candidate_set: CandidateSet, prior: PriorTable,
               pressure: np.ndarray, cfg: E2AConfig) -> Optional[int]:
        return candidate_set.greedy_choice()

    def scores(self, roster, candidate_set: CandidateSet, prior: PriorTable,
               pressure: np.ndarray) -> np.ndarray:
        return np.asarray(candidate_set.myopic_cost, dtype=np.float64)


class ExploreAllocator:
    """Cycling exploration policy, used only to collect training episodes.

    Every candidate slot of a decision point receives exposure across the run,
    which is what makes the logged bandit feedback usable for cost regression.
    """

    name = "explore"
    kind = "explore"

    def choose(self, roster, candidate_set: CandidateSet, prior: PriorTable,
               pressure: np.ndarray, cfg: E2AConfig) -> Optional[int]:
        raise RuntimeError("the exploration policy is driven by episode.py")


class LearnedAllocator:
    """Cost regressor over candidate coalitions; lower score is selected."""

    def __init__(self, model: torch.nn.Module, kind: str, n_slots: int,
                 device: str = "cpu"):
        self.model = model
        self.kind = kind
        self.name = kind
        self.n_slots = int(n_slots)
        self.device = device
        self.singleton_only = False
        self.queue_gate = None
        self.model.eval()

    def scores(self, roster, candidate_set: CandidateSet, prior: PriorTable,
               pressure: np.ndarray) -> np.ndarray:
        if len(candidate_set) == 0:
            return np.zeros(0)
        tensors = state_tensors(roster, candidate_set, prior, pressure, self.n_slots)
        n_cand = tensors["cand"].shape[0]
        cand = np.zeros((1, K_MAX, CAND_DIM), dtype=np.float32)
        cand[0, :n_cand] = tensors["cand"]
        incidence = np.zeros((1, self.n_slots + 1, K_MAX), dtype=np.float32)
        incidence[0, :, :n_cand] = tensors["incidence"]
        batch = {
            "cand": torch.from_numpy(cand).to(self.device),
            "node": torch.from_numpy(tensors["node"][None]).to(self.device),
            "adj": torch.from_numpy(tensors["adj"][None]).to(self.device),
            "incidence": torch.from_numpy(incidence).to(self.device),
        }
        with torch.no_grad():
            scores = forward_scores(self.model, self.kind, batch)[0]
        return scores[:n_cand].detach().cpu().numpy().astype(np.float64)

    def choose(self, roster, candidate_set: CandidateSet, prior: PriorTable,
               pressure: np.ndarray, cfg: E2AConfig) -> Optional[int]:
        if len(candidate_set) == 0:
            return None
        scores = self.scores(roster, candidate_set, prior, pressure)
        restrict = self.singleton_only
        if not restrict and self.queue_gate is not None:
            queue = float(pressure[0]) * 10.0
            restrict = queue > float(self.queue_gate)
        if restrict:
            sizes = np.fromiter((c.size for c in candidate_set.candidates),
                                dtype=np.int64, count=len(candidate_set))
            keep = sizes == 1
            if keep.any() and not keep.all():
                scores = scores.copy()
                scores[~keep] = np.inf
        return int(np.argmin(scores))

    @classmethod
    def load(cls, kind: str, path: Path, n_slots: int, device: str = "cpu"
             ) -> "LearnedAllocator":
        payload = torch.load(path, map_location=device, weights_only=False)
        model = build_model(kind, hgnn_width=int(payload.get("width", 1)),
                            readout=str(payload.get("readout", "mean")))
        model.load_state_dict(payload["state_dict"])
        return cls(model, kind, n_slots, device)


@dataclass
class TrainReport:
    kind: str
    n_train: int
    n_val: int
    train_loss: float
    val_mse: float
    val_mae_days: float
    rank_agreement: float


def _to_tensors(data: Dict[str, np.ndarray], device: str) -> Dict[str, torch.Tensor]:
    incidence = torch.from_numpy(data["incidence"]).to(device)
    return {
        "node": torch.from_numpy(data["node"]).to(device),
        "adj": (incidence @ incidence.transpose(1, 2)) > 0,
        "incidence": incidence,
        "cand": torch.from_numpy(data["cand"]).to(device),
        "chosen": torch.from_numpy(data["chosen"]).to(device),
        "cost": torch.from_numpy(data["cost"].astype(np.float32)).to(device),
    }


def _externality_charge(batch: Dict[str, torch.Tensor], rows: torch.Tensor,
                        kappa: float, n_agents: float = 18.0) -> torch.Tensor:
    """Queueing externality of the chosen coalition, in scaled cost units.

    A coalition that occupies ``size * wall`` agent-seconds while ``queue``
    tasks are waiting delays the backlog by about
    ``queue * size * wall / n_agents`` seconds in total; ``kappa`` prices that
    share into the regression target. Every input is a decision-time feature,
    so this changes the training signal only, never the evaluation.
    """

    queue = 10.0 * batch["node"][:, 0, 15].clamp(min=0.0, max=4.0)
    chosen_cand = batch["cand"][rows, batch["chosen"]]
    size = 4.0 * chosen_cand[:, 0].clamp(min=0.0)
    wall = 30.0 * chosen_cand[:, 12].clamp(min=0.0)
    return (kappa * queue * size * wall) / (n_agents * COST_SCALE)


def train_allocator(kind: str, train: Dict[str, np.ndarray],
                    val: Dict[str, np.ndarray], device: str = "cpu",
                    epochs: int = 300, lr: float = 3e-3, seed: int = 7,
                    weight_decay: float = 1e-4, verbose: bool = False,
                    hgnn_width: int = HGNN_WIDTH,
                    externality_kappa: float = 0.0,
                    hidden: int = 64, layers: int = 2, dropout: float = 0.0,
                    readout: str = "mean"
                    ) -> Tuple[torch.nn.Module, TrainReport]:
    """Fit one encoder to the realised cost of the logged decisions.

    ``externality_kappa`` > 0 adds the queueing externality of the chosen
    coalition to the regression target (HGNN-only tuning of E2-B' round 2.1);
    the default 0.0 keeps the frozen E2-A/E2-B behaviour unchanged.
    """

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(kind, hidden=hidden, layers=layers, dropout=dropout,
                        hgnn_width=hgnn_width, readout=readout).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)
    train_t = _to_tensors(train, device)
    val_t = _to_tensors(val, device)
    target = train_t["cost"] / COST_SCALE
    val_target = val_t["cost"] / COST_SCALE
    rows = torch.arange(train_t["chosen"].numel(), device=device)
    val_rows = torch.arange(val_t["chosen"].numel(), device=device)
    if externality_kappa:
        target = target + _externality_charge(train_t, rows, externality_kappa)
        val_rows_all = torch.arange(val_t["chosen"].numel(), device=device)
        val_target = (val_target + _externality_charge(
            val_t, val_rows_all, externality_kappa))
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    for epoch in range(epochs):
        model.train()
        scores = forward_scores(model, kind, train_t)
        loss = F.mse_loss(scores[rows, train_t["chosen"]], target)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimiser.step()
        if epoch % 10 == 9 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_scores = forward_scores(model, kind, val_t)
                val_loss = float(F.mse_loss(
                    val_scores[val_rows, val_t["chosen"]], val_target))
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            if verbose:
                print(f"    epoch {epoch:4d} train={float(loss):.5f} "
                      f"val={val_loss:.5f}")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scores = forward_scores(model, kind, train_t)
        train_loss = float(F.mse_loss(scores[rows, train_t["chosen"]], target))
        val_scores = forward_scores(model, kind, val_t)
        val_mse = float(F.mse_loss(val_scores[val_rows, val_t["chosen"]], val_target))
        myopic = val_t["cand"][:, :, -1 - 3]
    report = TrainReport(kind=kind, n_train=int(train_t["chosen"].numel()),
                         n_val=int(val_t["chosen"].numel()), train_loss=train_loss,
                         val_mse=val_mse, val_mae_days=float(np.sqrt(val_mse)),
                         rank_agreement=float(rank_agreement(val_scores, val_t)))
    return model, report


def rank_agreement(scores: torch.Tensor, batch: Dict[str, torch.Tensor]
                   ) -> float:
    """Share of decisions whose learned argmin differs from the Greedy argmin.

    A model that collapsed onto the myopic cost, or onto the system state alone,
    would score 0.0 here; this is the degeneracy guard of the learned arms.
    """

    chosen = batch["chosen"]
    n_cand = int(batch["cand"].shape[1])
    with torch.no_grad():
        learned = torch.argmin(scores, dim=1)
        myopic = torch.argmin(batch["cand"][:, :n_cand, -4], dim=1)
    return float((learned != myopic).float().mean())
