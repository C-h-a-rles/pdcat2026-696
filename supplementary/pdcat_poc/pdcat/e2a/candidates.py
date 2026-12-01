"""Shared deterministic candidate coalition generator (plan section 6).

Every allocator consumes exactly this candidate set: it is a pure function of
the task category, the roster state and the frozen calibration priors, so HGNN
can never see a different or larger candidate space than Greedy (plan sanity
check 2). The allocator chooses *which* coalition runs, never *how* it runs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import CATEGORIES, CATEGORY_PRIMARY, E2AConfig
from .roles import protocol_order
from .runtime import LATENCY_PRIOR, TOKENS_PRIOR, AgentInstance

#: Role sets offered per category. Each list contains, as plan section 6
#: requires, a single-agent plan, a minimal-coverage plan, a plan with a
#: reviewer, and one deliberately more expensive redundant plan.
CANDIDATE_TEMPLATES: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    "reasoning": (
        ("reasoner",),
        ("reasoner", "critic"),
        ("planner", "reasoner"),
        ("planner", "reasoner", "critic"),
        ("planner", "reasoner", "critic", "verifier"),
    ),
    "coding": (
        ("coder",),
        ("coder", "verifier"),
        ("planner", "coder"),
        ("planner", "coder", "critic"),
        ("planner", "coder", "critic", "verifier"),
    ),
    "synthesis": (
        ("researcher",),
        ("researcher", "critic"),
        ("researcher", "reasoner"),
        ("planner", "researcher", "verifier"),
        ("planner", "researcher", "reasoner", "critic"),
    ),
}

#: Templates that additionally get a load-balancing instance assignment.
ROTATED_TEMPLATE_IDS: Tuple[int, ...] = (0, 4)

#: Templates that additionally get a lowest-tier bind in a heterogeneous fleet
#: (E2-C3): the singleton and the binding pair (index 2 of every category:
#: planner + category primary) are the two shapes the E2-C results depended on.
TIER_VARIANT_TEMPLATE_IDS: Tuple[int, ...] = (0, 2)

#: Fallback prior of a role set never measured during calibration.
DEFAULT_PRIOR: Tuple[float, float, float] = (0.5, 3.0, 1200.0)


def roleset_key(roles: Sequence[str]) -> str:
    return "+".join(protocol_order(roles))


@dataclass(frozen=True)
class Candidate:
    """One admissible coalition: a role set bound to concrete agent slots."""

    roles: Tuple[str, ...]
    members: Tuple[int, ...]
    rotated: bool = False

    @property
    def size(self) -> int:
        return len(self.members)


def candidate_tier(roster: Sequence[AgentInstance],
                   candidate: Candidate) -> Optional[int]:
    """Backbone tier a candidate binds: the common tier when every member has
    the same one, ``None`` for a mixed bind or a homogeneous fleet."""

    tiers = {int(roster[m].tier) for m in candidate.members}
    return next(iter(tiers)) if len(tiers) == 1 else None


@dataclass
class CandidateSet:
    """The ranked candidate space of one decision point."""

    task_id: str
    category: str
    free: Tuple[int, ...]
    candidates: List[Candidate] = field(default_factory=list)
    myopic_cost: List[float] = field(default_factory=list)
    #: Task-level flags the allocator may observe (e.g. "partitioned": 1.0 for
    #: E2-C evidence-partitioned tasks). Carried into the task-node features.
    task_flags: Dict[str, float] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.candidates)

    def greedy_choice(self) -> Optional[int]:
        """The myopic allocator always takes the cheapest candidate."""

        if not self.candidates:
            return None
        return int(min(range(len(self.candidates)), key=lambda i: self.myopic_cost[i]))


class PriorTable:
    """Measured outcome prior of a (category, role set) pair.

    Filled by the calibration stage from real executions and frozen before any
    allocator comparison: it is public information every allocator may read,
    which is what keeps Greedy a fair baseline rather than a straw man.
    """

    def __init__(self, data: Optional[Dict[str, Dict[str, List[float]]]] = None):
        self.data = data or {}

    @classmethod
    def from_json(cls, payload: Optional[Dict]) -> "PriorTable":
        return cls(dict((payload or {}).get("prior", {})))

    def get(self, category: str, roles: Sequence[str],
            tier: Optional[int] = None) -> Tuple[float, float, float]:
        """Measured prior of a role set, optionally of one backbone tier.

        A heterogeneous fleet measures every tier separately (key
        ``roleset|tier``); a mixed-tier bind or a homogeneous fleet falls back
        to the plain role-set row.
        """

        key = roleset_key(roles)
        row = None
        if tier is not None:
            row = self.data.get(category, {}).get(f"{key}|{int(tier)}")
        if row is None:
            row = self.data.get(category, {}).get(key)
        if row is None:
            size = max(len(protocol_order(roles)), 1)
            success, wall, tokens = DEFAULT_PRIOR
            return success, wall * size, tokens * size
        return float(row[0]), float(row[1]), float(row[2])

    def get_roles(self, category: str, roles: Sequence[str],
                  tier: Optional[int] = None) -> Tuple[float, float, float]:
        return self.get(category, roles, tier=tier)


def _free_by_role(roster: Sequence[AgentInstance], free: Sequence[int]
                  ) -> Dict[str, List[int]]:
    table: Dict[str, List[int]] = {role: [] for role in
                                   ("planner", "reasoner", "coder", "researcher",
                                    "critic", "verifier")}
    for agent_id in free:
        table[roster[agent_id].role].append(int(agent_id))
    for role in table:
        table[role].sort()
    return table


def myopic_cost(candidate: Candidate, roster: Sequence[AgentInstance],
                prior: PriorTable, category: str, cfg: E2AConfig) -> float:
    """Myopic objective: expected quality loss plus immediate service time.

    Deliberately blind to the queue, to the number of pending tasks and to the
    future contention a large coalition creates -- that blindness is exactly
    what the pressure-aware allocators are supposed to exploit (plan section 8).
    """

    success, wall, _ = prior.get(category, candidate.roles,
                                 tier=candidate_tier(roster, candidate))
    latency = sum(roster[m].latency_ema for m in candidate.members) / candidate.size
    factor = min(max(latency / LATENCY_PRIOR, 0.5), 2.0)
    return ((1.0 - success) * cfg.fail_penalty
            + wall * factor * cfg.time_weight)


def generate(roster: Sequence[AgentInstance], task_category: str,
             prior: PriorTable, cfg: E2AConfig) -> CandidateSet:
    """All admissible coalitions of one decision point, cheapest first."""

    free = tuple(a.agent_id for a in roster if not a.busy)
    by_role = _free_by_role(roster, free)
    primary = CATEGORY_PRIMARY[task_category]
    templates = CANDIDATE_TEMPLATES[task_category]
    seen: set = set()
    candidates: List[Candidate] = []

    def emit(roles: Tuple[str, ...], pick, rotated: bool) -> None:
        if any(not by_role[role] for role in roles):
            return
        members = tuple(pick(role) for role in roles)
        key = (tuple(protocol_order(roles)), members)
        if key in seen:
            return
        seen.add(key)
        candidates.append(Candidate(roles=tuple(protocol_order(roles)),
                                    members=members, rotated=rotated))

    first_free = lambda role: by_role[role][0]                    # noqa: E731
    leanest = lambda role: min(roster[a].n_calls for a in by_role[role])  # noqa: E731

    # E2-C3 heterogeneous fleet: the base bind prefers the strongest tier
    # (lowest tier index), the variant bind the weakest free one, so the
    # allocator can trade answer quality against service time.
    tiered = len(set(cfg.tier_of_instance)) > 1
    quality = lambda role: min(by_role[role],                  # noqa: E731
                               key=lambda a: (roster[a].tier, a))
    frugal = lambda role: min(by_role[role],                   # noqa: E731
                              key=lambda a: (-roster[a].tier, a))
    base_pick = quality if tiered else first_free

    for index, template in enumerate(templates):
        emit(template, base_pick, rotated=False)
        if tiered and index in TIER_VARIANT_TEMPLATE_IDS \
                and len(by_role[primary]) > 1:
            emit(template, frugal, rotated=True)
        elif index in ROTATED_TEMPLATE_IDS and len(by_role[primary]) > 1:
            def pick(role, _lo=leanest):
                slots = by_role[role]
                best = min(slots, key=lambda a: (roster[a].n_calls, a))
                return best

            emit(template, pick, rotated=True)

    costs = [myopic_cost(c, roster, prior, task_category, cfg) for c in candidates]
    order = sorted(range(len(candidates)), key=lambda i: (costs[i], candidates[i].members))
    return CandidateSet(task_id="", category=task_category, free=free,
                        candidates=[candidates[i] for i in order],
                        myopic_cost=[costs[i] for i in order])
