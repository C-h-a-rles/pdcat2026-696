"""Real agent execution: roster state and the collaboration protocol.

One LLM backbone serves every role (plan section 3). An ``AgentInstance`` is a
role slot with the observed history the allocator is allowed to see: recent
latency, recent token usage, success count and whether it is currently busy.
Nothing here estimates a service time: an agent is released when its real call
returns (plan sanity check 5).

This module deliberately imports no allocator, candidate or feature code, so
the import graph stays acyclic: runtime <- candidates <- features <- episode.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import ROLES, E2AConfig
from .graders import (GradeResult, grade_specialist, grade_transcript,
                      grade_transcript_parallel)
from .llm import LLMClient
from .roles import ROLE_PROMPTS, protocol_order
from .tasks import E2ATask

#: Weight of the newest observation in the online EWMA statistics.
EMA_ALPHA = 0.3

#: Priors before an agent has served anything; only used as a cold-start value.
LATENCY_PRIOR = 8.0
TOKENS_PRIOR = 400.0


@dataclass
class AgentInstance:
    """One role slot of the shared backbone."""

    agent_id: int
    role: str
    #: Backbone tier of the heterogeneous fleet (E2-C3); 0 in the frozen
    #: single-backbone E2-A setting.
    tier: int = 0
    latency_ema: float = LATENCY_PRIOR
    tokens_ema: float = TOKENS_PRIOR
    n_calls: int = 0
    n_success: int = 0
    total_busy: float = 0.0
    busy: bool = False

    @property
    def success_rate(self) -> float:
        return self.n_success / self.n_calls if self.n_calls else 0.5

    def observe(self, latency: float, tokens: float, success: bool) -> None:
        self.latency_ema = (1 - EMA_ALPHA) * self.latency_ema + EMA_ALPHA * latency
        self.tokens_ema = (1 - EMA_ALPHA) * self.tokens_ema + EMA_ALPHA * tokens
        self.n_calls += 1
        self.n_success += int(bool(success))


def build_roster(cfg: E2AConfig) -> List[AgentInstance]:
    """``instances_per_role`` interchangeable slots for each of the six roles."""

    tiers = tuple(cfg.tier_of_instance) or (0,) * cfg.instances_per_role
    roster: List[AgentInstance] = []
    for role in ROLES:
        for slot in range(cfg.instances_per_role):
            roster.append(AgentInstance(agent_id=len(roster), role=role,
                                        tier=int(tiers[slot % len(tiers)])))
    return roster


@dataclass
class CallRecord:
    """Agent-level log row of one backbone call (plan section 15)."""

    task_id: str
    agent_id: int
    role: str
    ok: bool
    latency: float
    prompt_tokens: int
    completion_tokens: int
    error: str = ""


@dataclass
class CoalitionOutcome:
    """Everything one coalition execution produced."""

    ok: bool
    transcript: str = ""
    final_answer: str = ""
    grade: Optional[GradeResult] = None
    grade_specialist: Optional[GradeResult] = None
    calls: List[CallRecord] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_latency: float = 0.0
    wall_time: float = 0.0
    error: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def n_calls(self) -> int:
        return len(self.calls)

    @property
    def success(self) -> bool:
        return bool(self.grade is not None and self.grade.success)

    @property
    def success_specialist(self) -> bool:
        """Success if only the category specialist answer had been submitted."""

        return bool(self.grade_specialist is not None
                    and self.grade_specialist.success)


def build_messages(task: E2ATask, role: str, transcript: str,
                   agent_id: int) -> List[Dict[str, str]]:
    """System prompt of the role plus the task and the transcript so far.

    The backbone is never told which allocator is running, how many agents are
    busy, or which other candidates existed (plan sanity checks 2 and 4).
    """

    prompt = task.prompt
    # E2-C evidence-partitioned tasks carry one rendered view per role: the
    # transcript is the only channel that may carry evidence between roles.
    # A role without a view would otherwise fall back to the full prompt and
    # leak the partition, so a missing key is a hard error, not a default.
    views = task.payload.get("doc_views") if isinstance(task.payload, dict) else None
    if views is not None:
        if role not in views:
            raise ValueError(
                f"task {task.task_id}: no doc view for role {role!r}")
        prompt = str(views[role])
    parts = [f"TASK\n{prompt}"]
    if transcript:
        parts.append(f"TRANSCRIPT SO FAR\n{transcript}")
    parts.append(
        f"You are agent #{agent_id}, acting as the {role.upper()} of the coalition.\n"
        "Produce your contribution now, following the output contract.")
    return [{"role": "system", "content": ROLE_PROMPTS[role]},
            {"role": "user", "content": "\n\n".join(parts)}]


def execute_coalition(client: LLMClient, roster: Sequence[AgentInstance],
                      task: E2ATask, members: Sequence[int],
                      cfg: E2AConfig) -> CoalitionOutcome:
    """Run one coalition through the fixed collaboration protocol.

    The protocol is the subset of ``ROLE_ORDER`` the coalition contains, so the
    allocator only picks *who* collaborates, never *how* they collaborate.
    ``cfg.protocol`` selects the frozen E2-A protocol ("serial", the default)
    or the E2-B protocol v2 ("parallel", :func:`execute_coalition_parallel`).
    """

    if cfg.protocol == "parallel":
        return execute_coalition_parallel(client, roster, task, members, cfg)

    by_role: Dict[str, int] = {}
    for member in members:
        by_role.setdefault(roster[member].role, member)
    order = protocol_order([roster[m].role for m in members])
    started = time.time()
    outcome = CoalitionOutcome(ok=True)
    if not order:
        outcome.ok = False
        outcome.error = "empty-coalition"
        outcome.wall_time = time.time() - started
        return outcome

    transcript_parts: List[str] = []
    for role in order:
        if len(outcome.calls) >= cfg.max_agent_calls:
            outcome.error = "max-agent-calls"
            break
        if outcome.total_tokens >= cfg.max_total_tokens:
            outcome.error = "max-total-tokens"
            break
        agent_id = by_role[role]
        call_started = time.time()
        result = _agent_client(client, roster[agent_id]).chat(
            build_messages(task, role, "\n\n".join(transcript_parts), agent_id))
        call_elapsed = time.time() - call_started
        outcome.calls.append(CallRecord(
            task_id=task.task_id, agent_id=agent_id, role=role, ok=result.ok,
            latency=result.latency or call_elapsed,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens, error=result.error))
        outcome.prompt_tokens += result.prompt_tokens
        outcome.completion_tokens += result.completion_tokens
        outcome.llm_latency += result.latency or call_elapsed
        if not result.ok:
            outcome.ok = False
            outcome.error = result.error or "llm-call-failed"
            break
        transcript_parts.append(f"--- {role.upper()} (agent #{agent_id}) ---\n"
                                f"{result.text.strip()}")

    outcome.transcript = "\n\n".join(transcript_parts)
    outcome.wall_time = time.time() - started
    outcome.grade = grade_transcript(task, outcome.transcript)
    outcome.grade_specialist = grade_specialist(task, outcome.transcript)
    outcome.final_answer = outcome.grade.answer
    return outcome


#: Dependency stages of the E2-B parallel protocol. Roles inside one group
#: have no data dependency on each other and run concurrently; the groups
#: themselves run strictly one after another.
_STAGE_ROLES: Tuple[Tuple[str, ...], ...] = (
    ("planner",),
    ("reasoner", "coder", "researcher"),
    ("critic", "verifier"),
)


def _agent_client(client: LLMClient, agent: AgentInstance) -> LLMClient:
    """The backbone client of one instance (heterogeneous fleets, E2-C3)."""

    for_tier = getattr(client, "for_tier", None)
    return for_tier(agent.tier) if callable(for_tier) else client


def _run_role_call(client: LLMClient, task: E2ATask, role: str,
                   agent: AgentInstance, transcript: str, cfg: E2AConfig):
    """One backbone call of one role, at the role's sampling temperature."""

    started = time.time()
    result = _agent_client(client, agent).chat(
        build_messages(task, role, transcript, agent.agent_id),
        temperature=cfg.role_temperature.get(role))
    return result, time.time() - started


def _run_stage(client: LLMClient, task: E2ATask, stage: Sequence[str],
               by_role: Dict[str, int], roster: Sequence[AgentInstance],
               transcript: str, cfg: E2AConfig,
               outcome: CoalitionOutcome) -> Tuple[str, List[str]]:
    """Execute one dependency stage, concurrently when it has siblings.

    Returns the first call error ("" when every call succeeded) and the turns
    of the stage in protocol order. A failed call is recorded but contributes
    no turn, exactly like the serial protocol.
    """

    def one(role: str):
        return role, _run_role_call(client, task, role, roster[by_role[role]],
                                    transcript, cfg)

    if len(stage) == 1:
        pairs = [one(stage[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(stage)) as pool:
            futures = [pool.submit(one, role) for role in stage]
            pairs = [future.result() for future in futures]

    failed = ""
    turns: List[str] = []
    for role, (result, elapsed) in pairs:
        outcome.calls.append(CallRecord(
            task_id=task.task_id, agent_id=by_role[role], role=role,
            ok=result.ok, latency=result.latency or elapsed,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens, error=result.error))
        outcome.prompt_tokens += result.prompt_tokens
        outcome.completion_tokens += result.completion_tokens
        outcome.llm_latency += result.latency or elapsed
        if not result.ok:
            if not failed:
                failed = result.error or "llm-call-failed"
            continue
        turns.append(f"--- {role.upper()} (agent #{by_role[role]}) ---\n"
                     f"{result.text.strip()}")
    return failed, turns


def execute_coalition_parallel(client: LLMClient, roster: Sequence[AgentInstance],
                               task: E2ATask, members: Sequence[int],
                               cfg: E2AConfig) -> CoalitionOutcome:
    """E2-B protocol v2: staged, parallel, isolated, voted.

    Dependency stages run in this order:

    1. the planner alone, on the bare task;
    2. the category specialists (reasoner / coder / researcher) concurrently --
       each sees the task and the plan, never a sibling specialist;
    3. the reviewers (critic / verifier) concurrently -- each sees the plan
       and every specialist turn, never another reviewer;
    4. a deterministic vote over the committed answers
       (``graders.aggregate_answer_parallel``).

    Differences from the frozen serial protocol (:func:`execute_coalition`):

    * the wall-clock of a coalition is the sum over its *stages*, so a
      four-member coalition costs three call depths instead of four;
    * specialists no longer read a transcript that grows with every sibling
      and reviewers no longer read each other, so review noise cannot chain;
    * specialists sample at ``cfg.role_temperature`` so the coalition votes
      are independent draws instead of copies of one greedy completion;
    * every member's answer enters the decision (majority vote, specialist
      breaks ties) instead of "specialist wins unless the last reviewer said
      FAIL".

    Budgets, roster bookkeeping and the transcript format are unchanged, so
    episodes, decisions and graders work with either protocol.
    """

    by_role: Dict[str, int] = {}
    for member in members:
        by_role.setdefault(roster[member].role, member)
    present = protocol_order([roster[m].role for m in members])
    started = time.time()
    outcome = CoalitionOutcome(ok=True)
    if not present:
        outcome.ok = False
        outcome.error = "empty-coalition"
        outcome.wall_time = time.time() - started
        return outcome

    transcript_parts: List[str] = []
    for group in _STAGE_ROLES:
        stage = tuple(role for role in present if role in group)
        if not stage:
            continue
        if len(outcome.calls) >= cfg.max_agent_calls:
            outcome.error = "max-agent-calls"
            break
        if outcome.total_tokens >= cfg.max_total_tokens:
            outcome.error = "max-total-tokens"
            break
        failed, turns = _run_stage(client, task, stage, by_role, roster,
                                   "\n\n".join(transcript_parts), cfg, outcome)
        if failed:
            outcome.ok = False
            outcome.error = failed
            break
        transcript_parts.extend(turns)

    outcome.transcript = "\n\n".join(transcript_parts)
    outcome.wall_time = time.time() - started
    outcome.grade = grade_transcript_parallel(task, outcome.transcript,
                                              cfg.vote_rule)
    outcome.grade_specialist = grade_specialist(task, outcome.transcript)
    outcome.final_answer = outcome.grade.answer
    return outcome
