"""Real-state features of one E2-A decision point (plan section 9).

The E1 features describe simulated skills, speeds and communication latency.
None of that exists here, so the E2-A encoder sees what a real operator can
actually observe: the role of every free agent, its recent service latency and
token usage, its historical success rate, and the current system pressure.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .candidates import CandidateSet, candidate_tier
from .config import CATEGORIES, CATEGORY_PRIMARY, ROLES, E2AConfig
from .runtime import LATENCY_PRIOR, TOKENS_PRIOR, AgentInstance

ROLE_INDEX: Dict[str, int] = {role: i for i, role in enumerate(ROLES)}
CATEGORY_INDEX: Dict[str, int] = {name: i for i, name in enumerate(CATEGORIES)}

#: is_task_node(1) + category(3) + role(6) + is_primary(1) + latency(1) +
#: tokens(1) + call count(1) + success rate(1) + pressure(3)
NODE_DIM = 18

#: size(1) + role presence(6) + mean latency(1) + mean tokens(1) +
#: mean calls(1) + mean success(1) + prior(3) + myopic cost(1) + pressure(3)
CAND_DIM = 18

#: Number of pressure scalars appended to every node and candidate row.
PRESSURE_DIM = 3


def pressure_vector(queue_len: int, n_free: int, n_agents: int,
                    elapsed: float) -> np.ndarray:
    """System-wide load indicators; identical for every candidate of a decision."""

    return np.array([
        min(queue_len / 10.0, 4.0),
        1.0 - min(n_free / max(n_agents, 1), 1.0),
        min(elapsed / 600.0, 4.0),
    ], dtype=np.float32)


def _category_onehot(category: str) -> np.ndarray:
    row = np.zeros(len(CATEGORIES), dtype=np.float32)
    row[CATEGORY_INDEX[category]] = 1.0
    return row


def node_features(roster: Sequence[AgentInstance], candidate_set: CandidateSet,
                  pressure: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """``[n_pool + 1, NODE_DIM]`` with row 0 the task node.

    The pool is the free agents, in ascending agent-id order, so a node row
    always has the same meaning across decision points.
    """

    free = sorted(candidate_set.free)
    category = candidate_set.category
    primary = CATEGORY_PRIMARY[category]
    task_tail = np.zeros(len(ROLES) + 5, dtype=np.float32)
    # Reserved slot after the role block: task-level flags of the decision
    # (E2-C sets "partitioned" for evidence-split tasks). NODE_DIM is
    # unchanged, so old and new checkpoints share the same tensor layout.
    task_tail[len(ROLES)] = float(candidate_set.task_flags.get("partitioned", 0.0))
    rows: List[np.ndarray] = [np.concatenate([
        np.array([1.0], dtype=np.float32), _category_onehot(category),
        task_tail, pressure])]
    for agent_id in free:
        agent = roster[agent_id]
        role = np.zeros(len(ROLES), dtype=np.float32)
        role[ROLE_INDEX[agent.role]] = 1.0
        rows.append(np.concatenate([
            np.array([0.0], dtype=np.float32), _category_onehot(category), role,
            np.array([
                1.0 if agent.role == primary else 0.0,
                min(agent.latency_ema / LATENCY_PRIOR, 4.0),
                min(agent.tokens_ema / TOKENS_PRIOR, 4.0),
                min(agent.n_calls / 10.0, 4.0),
                agent.success_rate,
            ], dtype=np.float32), pressure]))
    return np.stack(rows), tuple(free)


def candidate_features(roster: Sequence[AgentInstance], candidate_set: CandidateSet,
                       prior: "object", pressure: np.ndarray) -> np.ndarray:
    """``[n_candidates, CAND_DIM]`` of the same decision point."""

    category = candidate_set.category
    rows: List[np.ndarray] = []
    for candidate, cost in zip(candidate_set.candidates, candidate_set.myopic_cost):
        presence = np.zeros(len(ROLES), dtype=np.float32)
        for role in candidate.roles:
            presence[ROLE_INDEX[role]] = 1.0
        members = [roster[m] for m in candidate.members]
        success, wall, tokens = prior.get(category, candidate.roles,
                                          tier=candidate_tier(roster, candidate))
        rows.append(np.concatenate([
            np.array([candidate.size / 4.0], dtype=np.float32), presence,
            np.array([
                float(np.mean([m.latency_ema for m in members])) / LATENCY_PRIOR,
                float(np.mean([m.tokens_ema for m in members])) / TOKENS_PRIOR,
                float(np.mean([m.n_calls for m in members])) / 10.0,
                float(np.mean([m.success_rate for m in members])),
                success, min(wall / 30.0, 4.0), min(tokens / 5000.0, 4.0),
                min(cost / 100.0, 4.0),
            ], dtype=np.float32), pressure]))
    return np.stack(rows) if rows else np.zeros((0, CAND_DIM), dtype=np.float32)


def incidence_matrix(candidate_set: CandidateSet) -> np.ndarray:
    """``[n_pool + 1, n_candidates]``; row 0 is the task node."""

    free = sorted(candidate_set.free)
    position = {agent_id: i + 1 for i, agent_id in enumerate(free)}
    matrix = np.zeros((len(free) + 1, len(candidate_set.candidates)),
                      dtype=np.float32)
    matrix[0, :] = 1.0
    for column, candidate in enumerate(candidate_set.candidates):
        for member in candidate.members:
            matrix[position[member], column] = 1.0
    return matrix


def clique_adjacency(incidence: np.ndarray) -> np.ndarray:
    """Pairwise view of hyperedges: two nodes are linked iff they co-occur.

    ``adj`` is a pure function of ``incidence``, so it is never stored or passed
    around on its own: deriving it on demand is what keeps the Clique-GAT view
    and the HGNN view provably the same hypergraph and makes a dimension drift
    between the two impossible. Accepts ``[N, K]`` or ``[B, N, K]``.
    """

    batch = incidence[None] if incidence.ndim == 2 else incidence
    adjacency = np.matmul(batch, np.swapaxes(batch, -1, -2)) > 0
    eye = np.eye(batch.shape[1], dtype=bool)
    adjacency = adjacency | (eye[None] if incidence.ndim == 3 else eye)
    # Rank must be preserved exactly: an unbatched input has to come back
    # unbatched. Leaving the temporary leading axis in place makes a later
    # ``adj[None]`` a 4-D mask, which broadcasts the attention tensor to 5-D.
    return adjacency if incidence.ndim == 3 else adjacency[0]


def state_tensors(roster: Sequence[AgentInstance], candidate_set: CandidateSet,
                  prior, pressure: np.ndarray, n_slots: int) -> Dict[str, np.ndarray]:
    """Padded dense tensors of one decision point, ready for the encoders."""

    node, free = node_features(roster, candidate_set, pressure)
    incidence = incidence_matrix(candidate_set)
    n_pool = len(free)
    padded_node = np.zeros((n_slots + 1, NODE_DIM), dtype=np.float32)
    padded_node[:n_pool + 1] = node
    padded_inc = np.zeros((n_slots + 1, max(incidence.shape[1], 1)),
                          dtype=np.float32)
    padded_inc[:n_pool + 1, :incidence.shape[1]] = incidence
    # Row 0 is the task node, so the adjacency spans n_slots + 1 rows to match
    # ``node``; building it on ``incidence[1:]`` would yield (n_slots, n_slots)
    # and the attention layer fails on the shape mismatch.
    adjacency = clique_adjacency(padded_inc)
    return {
        "node": padded_node,
        "adj": adjacency,
        "incidence": padded_inc,
        "cand": candidate_features(roster, candidate_set, prior, pressure),
        "free": free,
    }


def slots(cfg: E2AConfig) -> int:
    """Fixed agent-slot count of the padded tensors."""

    return cfg.n_agents()
