"""Real-time online episode of the E2-A system (plan sections 7, 10, 16).

Time is wall-clock. A task is dispatched at the instant the allocator decides,
its agents are released when the real backbone calls return, and the arrival
stream is identical for every allocator of a cell, so the comparison is paired.
"""
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .allocators import make_sample
from .candidates import PriorTable, generate
from .config import E2AConfig
from .features import pressure_vector
from .llm import LLMClient
from .runtime import AgentInstance, build_roster, execute_coalition
from .tasks import E2ATask


@dataclass
class TaskResult:
    """Task-level log row of one episode (plan section 15)."""

    task_id: str
    category: str
    arrival: float
    dispatch: float = -1.0
    completion: float = -1.0
    coalition: Tuple[int, ...] = ()
    coalition_roles: Tuple[str, ...] = ()
    candidate_index: int = -1
    n_candidates: int = 0
    success: bool = False
    success_specialist: bool = False
    grade_detail: str = ""
    tokens: int = 0
    n_calls: int = 0
    exec_wall: float = 0.0
    cost: float = 0.0
    error: str = ""
    served: bool = False

    @property
    def wait(self) -> float:
        return self.dispatch - self.arrival if self.served else float("nan")

    @property
    def flow(self) -> float:
        return self.completion - self.arrival if self.served else float("nan")


@dataclass
class EpisodeResult:
    """System-level outcome of one (pressure, allocator, seed) cell."""

    pressure: str
    allocator: str
    seed: int
    offered_load_target: float
    n_tasks: int
    tasks: List[TaskResult] = field(default_factory=list)
    samples: List[object] = field(default_factory=list)
    wall_time: float = 0.0
    makespan: float = 0.0
    arrived_load: float = 0.0
    busiest_agents: int = 0
    max_queue: int = 0

    def served(self) -> List[TaskResult]:
        return [r for r in self.tasks if r.served]


def realised_cost(success: bool, flow: float, tokens: int, cfg: E2AConfig) -> float:
    """Scalar objective a learned allocator regresses on (plan section 11).

    Lower is better. Completion time enters as the whole flow, waiting included,
    which is what makes the label respond to system pressure.
    """

    penalty = 0.0 if success else cfg.fail_penalty
    return (penalty + cfg.time_weight * max(flow, 0.0)
            + cfg.token_weight * float(tokens))


def run_episode(client: LLMClient, tasks: Sequence[E2ATask],
                arrivals: Sequence[float], allocator, prior: PriorTable,
                cfg: E2AConfig, pressure_name: str, offered_load: float, seed: int,
                explore: bool = False, collect: bool = False) -> EpisodeResult:
    """Run one online episode with a fixed allocator and a fixed arrival stream."""

    roster: List[AgentInstance] = build_roster(cfg)
    n_agents = len(roster)
    n_slots = cfg.n_agents()
    result = EpisodeResult(pressure=pressure_name, allocator=allocator.name,
                           seed=seed, offered_load_target=offered_load,
                           n_tasks=len(tasks))
    records = [TaskResult(task_id=t.task_id, category=t.category,
                          arrival=float(arrivals[i]))
               for i, t in enumerate(tasks)]
    in_flight: Dict[int, Tuple[Future, Optional[object]]] = {}
    pending: List[int] = []
    pointer = 0
    dispatched = 0
    started = time.time()
    last_sample = -1.0
    horizon = float(arrivals[-1]) if len(arrivals) else 0.0
    hard_deadline = horizon + cfg.task_deadline

    def drain(index: int, outcome) -> None:
        record = records[index]
        record.completion = time.time() - started
        record.served = True
        record.success = outcome.success
        record.success_specialist = outcome.success_specialist
        record.grade_detail = outcome.grade.detail if outcome.grade else ""
        record.tokens = outcome.total_tokens
        record.n_calls = outcome.n_calls
        record.exec_wall = outcome.wall_time
        record.error = outcome.error
        record.cost = realised_cost(outcome.success, record.flow, record.tokens, cfg)
        for member in record.coalition:
            agent = roster[member]
            agent.busy = False
            agent.total_busy += outcome.wall_time
            agent.observe(outcome.wall_time,
                          record.tokens / max(record.n_calls, 1), outcome.success)

    pool = ThreadPoolExecutor(max_workers=max(cfg.max_in_flight, 1))
    try:
        while True:
            now = time.time() - started
            for index in [i for i, (fut, _) in in_flight.items() if fut.done()]:
                future, sample = in_flight.pop(index)
                try:
                    outcome = future.result()
                except Exception as exc:                    # never lose a task
                    outcome = None
                    records[index].completion = time.time() - started
                    records[index].served = True
                    records[index].error = f"worker: {exc!r}"[:200]
                    for member in records[index].coalition:
                        roster[member].busy = False
                if outcome is not None:
                    drain(index, outcome)
                if sample is not None:
                    sample.cost = records[index].cost
                    result.samples.append(sample)

            while pointer < len(tasks) and float(arrivals[pointer]) <= now:
                pending.append(pointer)
                pointer += 1

            progressed = True
            while progressed and pending:
                progressed = False
                n_free = sum(1 for a in roster if not a.busy)
                for slot, index in enumerate(pending):
                    task = tasks[index]
                    candidate_set = generate(roster, task.category, prior, cfg)
                    candidate_set.task_flags = {
                        "partitioned": 1.0 if task.payload.get("doc_views") else 0.0}
                    if len(candidate_set) == 0:
                        continue
                    pressure = pressure_vector(len(pending), n_free, n_agents, now)
                    if explore:
                        choice = dispatched % len(candidate_set)
                    else:
                        choice = allocator.choose(roster, candidate_set, prior,
                                                  pressure, cfg)
                    if choice is None:
                        continue
                    candidate = candidate_set.candidates[int(choice)]
                    sample = None
                    if collect:
                        sample = make_sample(roster, candidate_set, prior, pressure,
                                             n_slots, int(choice), 0.0, task.task_id)
                    for member in candidate.members:
                        roster[member].busy = True
                    future = pool.submit(execute_coalition, client, roster, task,
                                         candidate.members, cfg)
                    record = records[index]
                    record.dispatch = now
                    record.coalition = candidate.members
                    record.coalition_roles = candidate.roles
                    record.candidate_index = int(choice)
                    record.n_candidates = len(candidate_set)
                    in_flight[index] = (future, sample)
                    pending.pop(slot)
                    dispatched += 1
                    progressed = True
                    break

            if now > last_sample + 1.0:
                last_sample = now
                result.busiest_agents = max(result.busiest_agents,
                                            sum(1 for a in roster if a.busy))
                result.max_queue = max(result.max_queue, len(pending))
            if not in_flight and pointer >= len(tasks) and not pending:
                break
            if now > hard_deadline:
                break
            time.sleep(cfg.poll_interval)
    finally:
        pool.shutdown(wait=True)

    result.tasks = records
    result.wall_time = time.time() - started
    served = result.served()
    if served:
        result.makespan = max(r.completion for r in served)
    total_agent_seconds = sum(r.exec_wall * max(len(r.coalition), 1) for r in served)
    result.arrived_load = float(total_agent_seconds / (n_agents * max(horizon, 1e-9)))
    return result


def episode_metrics(episode: EpisodeResult) -> Dict[str, float]:
    """Cell-level summary metrics of plan section 11."""

    import numpy as np

    served = episode.served()
    flows = np.array([r.flow for r in served], dtype=float)
    waits = np.array([r.wait for r in served], dtype=float)
    tokens = np.array([r.tokens for r in served], dtype=float)
    calls = np.array([r.n_calls for r in served], dtype=float)
    sizes = np.array([len(r.coalition) for r in served], dtype=float)
    return {
        "n_tasks": float(episode.n_tasks),
        "n_served": float(len(served)),
        "success_rate": (sum(r.success for r in served) / len(served)
                         if served else 0.0),
        "mean_flow": float(flows.mean()) if flows.size else float("nan"),
        "median_flow": float(np.median(flows)) if flows.size else float("nan"),
        "p95_flow": float(np.percentile(flows, 95)) if flows.size else float("nan"),
        "mean_wait": float(waits.mean()) if waits.size else float("nan"),
        "tokens_per_task": float(tokens.mean()) if tokens.size else 0.0,
        "calls_per_task": float(calls.mean()) if calls.size else 0.0,
        "mean_coalition_size": float(sizes.mean()) if sizes.size else 0.0,
        "makespan": float(episode.makespan),
        "throughput": float(len(served) / max(episode.makespan, 1e-9)),
        "wall_time": float(episode.wall_time),
        "arrived_load": float(episode.arrived_load),
        "busiest_agents": float(episode.busiest_agents),
        "max_queue": float(episode.max_queue),
    }
