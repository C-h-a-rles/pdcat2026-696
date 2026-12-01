"""Shared feature extraction and graph construction for the three models.

All models consume exactly the same candidate pool and the same flat coalition
statistics.  ``coalition_features`` intentionally exposes *ingredients* of the
cost model (speeds, loads, pairwise communication statistics, coverage) but
never the cost itself or its final components, otherwise the MLP head could
invert ``J`` with a single linear layer and the comparison would be vacuous.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from ..config import SimConfig


def feature_dim(skill_dim: int) -> int:
    """Dimension of the flat coalition feature vector (doc section 7.1)."""

    return 3 * skill_dim + 23


def node_feature_dim(skill_dim: int) -> int:
    """Dimension of one agent/task node feature vector."""

    return 2 * skill_dim + 6


def coalition_features(agent_set, task, members: Sequence[int], pool: Sequence[int],
                       cfg: SimConfig) -> np.ndarray:
    """Flat, hand-crafted statistics describing one coalition (MLP input)."""

    d = agent_set.skill_dim
    idx = np.asarray(members, dtype=int)
    skills = agent_set.skills[idx]
    speed = agent_set.speed[idx]
    load = agent_set.load[idx]
    req = task.req
    need = req > 0
    n_req = max(float(need.sum()), 1.0)
    union = skills.max(axis=0)
    covered = union[need] > 0
    cover_ratio = float(covered.mean()) if need.any() else 1.0
    missing = float((~covered).sum())
    over = union.copy()
    over[need] = 0.0
    over_cap = float(over.sum()) / d
    redundant = float(((skills[:, need] > 0).sum(axis=0) >= 2).sum())
    member_cover = (skills * req[None, :]).sum(axis=1)

    m = len(idx)
    if m > 1:
        iu = np.triu_indices(m, 1)
        pair = agent_set.comm[np.ix_(idx, idx)][iu]
        comm_stats = np.array([pair.mean(), pair.max(), pair.min(), pair.std()])
    else:
        comm_stats = np.zeros(4)
    others = np.setdiff1d(np.asarray(pool, dtype=int), idx)
    if idx.size and others.size:
        cross = float(agent_set.comm[np.ix_(idx, others)].mean())
    else:
        cross = 0.0

    parts = [
        req,
        np.array([task.work, float(task.max_coalition), n_req, task.work / n_req]),
        union,
        np.array([cover_ratio, missing, over_cap, redundant]),
        np.array([
            float(m),
            float(speed.sum()),
            float(speed.mean()),
            float(speed.max()),
            float(speed.min()),
            float(load.mean()),
            float(load.max()),
            float(load.std()) if m > 1 else 0.0,
            float(member_cover.sum()),
            float(member_cover.max()),
        ]),
        comm_stats,
        skills.mean(axis=0),
        np.array([cross]),
    ]
    return np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in parts])


def node_features(agent_set, task, pool: np.ndarray,
                  n_slots: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Node features for one sample: row 0 is the task node, rows 1.. are agents.

    ``pool`` holds the agent indices occupying the agent slots (shorter pools are
    zero padded).  Returns ``(node_feat [n_slots + 1, node_dim], cover
    [n_slots], valid [n_slots])``.  The layout is shared by the E0 offline
    dataset and the E1 online simulator so that both feed the same encoders.
    """

    d = agent_set.skill_dim
    fn = node_feature_dim(d)
    node = np.zeros((n_slots + 1, fn), dtype=np.float32)
    cover = np.zeros(n_slots, dtype=np.float32)
    req = task.req
    need = req > 0
    n_req = max(float(need.sum()), 1.0)

    node[0, :d] = req
    node[0, 2 * d + 0] = task.work
    node[0, 2 * d + 1] = float(task.max_coalition)
    node[0, 2 * d + 2] = n_req
    node[0, 2 * d + 3] = task.work / n_req
    node[0, 2 * d + 4] = 1.0

    valid = np.zeros(n_slots, dtype=bool)
    for j, a in enumerate(np.asarray(pool, dtype=int)[:n_slots]):
        skills = agent_set.skills[a]
        cov = float((skills * req).sum())
        cover[j] = cov
        node[j + 1, :d] = skills
        node[j + 1, d:2 * d] = skills * req
        node[j + 1, 2 * d + 0] = agent_set.speed[a]
        node[j + 1, 2 * d + 1] = agent_set.load[a]
        node[j + 1, 2 * d + 2] = cov
        node[j + 1, 2 * d + 3] = n_req - cov
        valid[j] = True

    pool_idx = np.asarray(pool, dtype=int)[:n_slots]
    for j in range(len(pool_idx)):
        if not valid[j]:
            continue
        others = [t for t in range(n_slots) if valid[t] and t != j]
        if others:
            node[j + 1, 2 * d + 5] = float(agent_set.comm[pool_idx[j], pool_idx[others]].mean())
    return node, cover, valid


def graph_inputs(agent_set, task, pool: np.ndarray,
                 cfg: SimConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Node features plus the hand-crafted GAT adjacency mask for one sample.

    Returns ``(node_feat, adj_mask, agent_cover)`` where ``adj_mask`` is the
    boolean ``[K + 1, K + 1]`` heuristic pairwise graph of doc section 7.2.
    """

    d = agent_set.skill_dim
    k = cfg.candidate_pool
    node, cover, valid = node_features(agent_set, task, pool, k)
    # every node keeps a self-loop so that padded / isolated nodes never
    # produce an all-masked softmax row in the dense GAT
    adj = np.eye(k + 1, dtype=bool)
    pool_idx = np.asarray(pool, dtype=int)[:k]
    for j in range(len(pool_idx)):
        if not valid[j]:
            continue
        adj[0, j + 1] = adj[j + 1, 0] = cover[j] > 0
        others = [t for t in range(k) if valid[t] and t != j]
        for t in others:
            a, b = pool_idx[j], pool_idx[t]
            close = agent_set.comm[a, b] <= 0.5 * cfg.comm_scale
            sr = agent_set.skills[a] * req
            st = agent_set.skills[b] * req
            complementary = float(np.logical_xor(sr > 0, st > 0).sum()) >= 2.0
            if close or complementary:
                adj[j + 1, t + 1] = adj[t + 1, j + 1] = True
    return node, adj, cover


def coalition_masks(cand_members: np.ndarray, cand_size: np.ndarray,
                    pool_agents: np.ndarray, node_count: int) -> np.ndarray:
    """Incidence matrix ``[node_count, M]`` of candidate coalitions.

    Row 0 is the task node and is a member of every hyperedge (a coalition is
    always formed *for* the task), the remaining rows are pool agents.
    """

    m = cand_members.shape[0]
    inc = np.zeros((node_count, m), dtype=np.float32)
    inc[0, :] = 1.0
    for c in range(m):
        size = int(cand_size[c])
        for slot in range(size):
            local = int(cand_members[c, slot])
            if local < 0:
                continue
            inc[local + 1, c] = 1.0
    return inc


def clique_adjacency(inc_agent: np.ndarray, node_count: int) -> np.ndarray:
    """Pairwise clique expansion of the candidate hyperedges (doc section 13).

    ``inc_agent`` is the ``[K, M]`` incidence of the candidate coalitions
    restricted to the pool agents.  Two agents become adjacent as soon as they
    co-occur in at least one candidate coalition; the task node (row 0) is
    adjacent to every agent that appears in some coalition, because it is a
    member of every hyperedge.

    This produces exactly the same information as the HGNN input -- identical
    node features and identical hyperedges -- so that HGNN vs Clique-GAT
    isolates the aggregation operator, not the topology source.
    """

    co = (inc_agent @ inc_agent.T) > 0
    adj = np.eye(node_count, dtype=bool)
    adj[1:, 1:] = co
    present = inc_agent.any(axis=1)
    adj[0, 1:] = present
    adj[1:, 0] = present
    return adj


def clique_density(inc_agent: np.ndarray) -> float:
    """Fraction of agent pairs that the clique expansion connects."""

    k = inc_agent.shape[0]
    if k < 2:
        return 0.0
    co = (inc_agent @ inc_agent.T) > 0
    iu = np.triu_indices(k, 1)
    return float(co[iu].mean())
