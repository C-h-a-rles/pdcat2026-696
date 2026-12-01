"""Frozen settings of the E2-A pilot (plan sections 3, 4, 5, 7 and 12).

Every number in here is a pre-registered experimental setting, not a tuning
knob: it must be fixed before the first E2-A0 cell is executed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

#: The six roles of the shared backbone (plan section 3).
ROLES: Tuple[str, ...] = ("planner", "reasoner", "coder", "researcher", "critic",
                          "verifier")

#: The three objectively graded task categories (plan section 5).
CATEGORIES: Tuple[str, ...] = ("reasoning", "coding", "synthesis")

#: The role that carries the answer for a category; every candidate coalition
#: of that category must contain it, otherwise it cannot produce a result.
CATEGORY_PRIMARY: Dict[str, str] = {
    "reasoning": "reasoner",
    "coding": "coder",
    "synthesis": "researcher",
}

#: Offered-load tiers. Pressure is produced by the arrival process, never by the
#: allocator (plan section 7).
PRESSURE_TARGETS: Dict[str, float] = {"low": 0.50, "medium": 0.6875, "high": 0.875}

#: Execution seeds of the paired allocator comparison (plan section 12).
EXEC_SEEDS: Tuple[int, ...] = (301, 302, 303)

#: Independent seeds used only to collect training episodes.
TRAIN_SEEDS: Tuple[int, ...] = (111, 112)

#: Single seed of the pressure / quality calibration pass.
CALIB_SEED: int = 401

#: Frozen partition seed: the train / calib / test splits never overlap.
PARTITION_SEED: int = 20261002

#: Sampling seed handed to the backbone. Temperature is 0 everywhere, so this
#: only documents that all allocators share one sampling configuration.
SAMPLING_SEED: int = 20261002


@dataclass
class E2AConfig:
    """LLM, roster, task and budget settings frozen before any run."""

    # --- backbone (plan section 4) ---
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "qwen2.5-14b-instruct-awq"
    temperature: float = 0.0
    max_tokens: int = 640
    request_timeout: float = 300.0
    max_retries: int = 2
    max_workers: int = 16

    # --- collaboration protocol (E2-B; "serial" is the frozen E2-A protocol) ---
    #: "serial" = the E2-A protocol (one role after another, temperature 0);
    #: "parallel" = the E2-B protocol v2 (dependency stages run concurrently,
    #: specialists see only the plan, every member votes on the answer).
    protocol: str = "serial"
    #: Per-role sampling temperature of the parallel protocol. The serial
    #: protocol keeps the client temperature (0) everywhere; the parallel
    #: protocol draws the specialists at a non-zero temperature so their
    #: answers are independent samples instead of copies of one greedy
    #: completion, while the reviewers stay deterministic.
    role_temperature: Dict[str, float] = field(default_factory=lambda: {
        "planner": 0.0, "reasoner": 0.3, "coder": 0.3, "researcher": 0.3,
        "critic": 0.0, "verifier": 0.0,
    })
    #: Vote counting of the parallel protocol, see
    #: ``graders.aggregate_answer_parallel``: "plurality" counts every
    #: member's committed answer, "no_copy" counts only reviewer corrections.
    vote_rule: str = "plurality"

    # --- roster (plan section 3) ---
    instances_per_role: int = 3
    #: E2-C3 heterogeneous fleet: backbone tier of every instance slot of each
    #: role (slot i gets tier_of_instance[i]). Empty keeps the frozen E2-A
    #: homogeneous roster: every instance is tier 0.
    tier_of_instance: Tuple[int, ...] = ()
    #: (base_url, model) of every backbone tier; tier i uses entry i. Empty
    #: keeps the frozen single-backbone setting of ``base_url``/``model``.
    tier_endpoints: Tuple[Tuple[str, str], ...] = ()

    # --- task set (plan section 5) ---
    data_dir: str = "/root/autodl-tmp/e2a_data"
    per_category: int = 40
    n_train_tasks: int = 60
    n_calib_tasks: int = 24

    # --- per-task budgets, identical for every allocator (plan section 4) ---
    max_agent_calls: int = 5
    max_total_tokens: int = 16000
    task_deadline: float = 900.0

    # --- runtime ---
    poll_interval: float = 0.05
    max_in_flight: int = 24

    # --- objective weights of the learned cost label (plan section 11) ---
    fail_penalty: float = 60.0
    time_weight: float = 1.0
    token_weight: float = 1.0 / 400.0

    def n_agents(self) -> int:
        return self.instances_per_role * len(ROLES)

    def n_test_tasks(self) -> int:
        return self.per_category * len(CATEGORIES)
