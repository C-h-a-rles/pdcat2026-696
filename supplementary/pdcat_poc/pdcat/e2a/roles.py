"""The six shared-backbone agent roles (plan sections 3 and 18.2).

All roles are served by one frozen backbone; the only differences are the
system prompt, the tool policy and the position in the collaboration protocol.
``prompt_version`` hashes the whole prompt set so a run can be tied to exactly
one prompt revision.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Sequence, Tuple

from .config import CATEGORY_PRIMARY

#: Deterministic collaboration order; a coalition executes the subset of this
#: order it contains (plan section 10, step 5).
ROLE_ORDER: Tuple[str, ...] = ("planner", "reasoner", "coder", "researcher",
                               "critic", "verifier")

#: Tool policy per role. The E2-A pilot only exposes a code sandbox to the
#: coding path, and it is the *grader*, not the agent, that executes code.
ROLE_TOOLS: Dict[str, Tuple[str, ...]] = {
    "planner": (),
    "reasoner": ("calculator",),
    "coder": ("python_sandbox",),
    "researcher": ("document_lookup",),
    "critic": ("read_transcript",),
    "verifier": ("read_transcript", "calculator"),
}

ANSWER_CONTRACT = (
    "Output contract (overrides any other formatting request):\n"
    "1. Reply with at most 300 words unless the task itself demands a code block.\n"
    "2. End with exactly one line of the form 'FINAL: <answer>' holding your "
    "current best answer to the original task on that single line.\n"
    "3. If you change nothing, restate the previous FINAL line unchanged.\n"
    "4. Write nothing after the FINAL line."
)

_ROLE_BODY: Dict[str, str] = {
    "planner": (
        "You are the Planner of a multi-agent system.\n"
        "Decompose the task into at most four concrete, ordered sub-goals and name "
        "which specialist should own each one.\n"
        "Do not solve the task, do not write code and do not compute the answer. "
        "If a previous plan is already in the transcript, refine it instead of "
        "restarting, and keep the previous FINAL unchanged unless the plan itself "
        "is wrong."
    ),
    "reasoner": (
        "You are the Reasoner of a multi-agent system.\n"
        "Solve the task with explicit step-by-step arithmetic or logic. Show every "
        "intermediate quantity and use exact computation rather than estimation.\n"
        "If a planner produced sub-goals, follow them. If a critic or verifier "
        "raised a concrete objection, address it explicitly."
    ),
    "coder": (
        "You are the Coder of a multi-agent system.\n"
        "Write a complete, self-contained Python program in a single ```python "
        "fenced block: imports, the required function with the exact signature "
        "given in the task, and no top-level side effects.\n"
        "Call no helper you did not define inside this same block, and include no "
        "example calls, no test prints and no input()/file access: the block is "
        "executed verbatim by a unit-test harness.\n"
        "The FINAL line must summarise the answer in one short sentence, not "
        "repeat the code."
    ),
    "researcher": (
        "You are the Researcher of a multi-agent system.\n"
        "The task carries reference documents. Extract the exact evidence spans "
        "that decide the answer and name the document titles you relied on.\n"
        "Use only the supplied documents; do not fall back on outside knowledge. "
        "If the documents are insufficient, say so explicitly in the FINAL line."
    ),
    "critic": (
        "You are the Critic of a multi-agent system.\n"
        "Read the previous agents outputs and hunt for concrete defects: wrong "
        "arithmetic, evidence that does not support the claim, a violated task "
        "requirement, or a missing edge case.\n"
        "State at most three defects, each in one line. If you find a defect, the "
        "FINAL line must carry the corrected answer."
    ),
    "verifier": (
        "You are the Verifier of a multi-agent system.\n"
        "First work out for yourself what the correct answer is, using the task "
        "statement and, when the task carries them, its reference documents. "
        "Then check the proposed answer line by line against the task "
        "requirements.\n"
        "If the answer contradicts a document, quote the sentence that decides "
        "it and correct the answer.\n"
        "Start your reply with 'VERDICT: PASS' or 'VERDICT: FAIL', followed by at "
        "most two justification lines. The FINAL line must carry the answer you "
        "stand behind after verification, corrected if needed."
    ),
}

#: Full system prompt of every role, answer contract included.
ROLE_PROMPTS: Dict[str, str] = {
    role: body + "\n\n" + ANSWER_CONTRACT for role, body in _ROLE_BODY.items()
}


def protocol_order(roles: Sequence[str]) -> Tuple[str, ...]:
    """The subset of ``ROLE_ORDER`` a coalition contains, in protocol order."""

    present = set(roles)
    return tuple(role for role in ROLE_ORDER if role in present)


def primary_role(category: str) -> str:
    return CATEGORY_PRIMARY[category]


def prompt_version() -> str:
    """Short hash identifying this exact prompt revision."""

    digest = hashlib.sha256()
    for role in ROLE_ORDER:
        digest.update(role.encode("utf-8"))
        digest.update(ROLE_PROMPTS[role].encode("utf-8"))
    digest.update(ANSWER_CONTRACT.encode("utf-8"))
    return digest.hexdigest()[:12]
