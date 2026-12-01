"""Objective evaluators of the three pilot categories (plan sections 5, 11).

The grader never learns which allocator produced a transcript: it only sees the
task and the final answer text, which is what keeps sanity check 4 of the plan
(allocator blind scoring) true by construction.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .config import CATEGORY_PRIMARY
from .tasks import E2ATask

FINAL_RE = re.compile(r"^[ \t>*#\-]*FINAL:[ \t]*(.+?)[ \t]*$", re.IGNORECASE | re.MULTILINE)
FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
#: First line that looks like the start of a Python definition, used when the
#: model forgot the fenced block. Anchored at line start so prose cannot match.
CODE_START_RE = re.compile(r"^[ \t]*(?:def |class |from [A-Za-z_.]+ import |import )",
                           re.MULTILINE)
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
VERDICT_RE = re.compile(r"VERDICT:\s*(PASS|FAIL)", re.IGNORECASE)
TURN_RE = re.compile(r"^---\s*([A-Z]+)\s*\(agent #(\d+)\)\s*---[ \t]*$", re.MULTILINE)

#: HotpotQA answers are counted as correct from this token-F1 upwards.
SYNTHESIS_F1_THRESHOLD = 0.5


@dataclass
class GradeResult:
    """Outcome of one task, as produced by the objective evaluator."""

    success: bool
    score: float
    answer: str = ""
    detail: str = ""
    extra: Dict[str, float] = field(default_factory=dict)


@dataclass
class Turn:
    """One agent turn of a coalition transcript."""

    role: str
    agent_id: int
    text: str
    final: Optional[str]
    verdict: Optional[str]
    code: Optional[str]


def parse_turns(transcript: str) -> List[Turn]:
    """Split a transcript produced by ``runtime.execute_coalition`` into turns."""

    turns: List[Turn] = []
    matches = list(TURN_RE.finditer(transcript or ""))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(transcript)
        body = transcript[match.end():end].strip()
        finals = FINAL_RE.findall(body)
        fences = FENCE_RE.findall(body)
        turns.append(Turn(
            role=match.group(1).lower(), agent_id=int(match.group(2)), text=body,
            final=finals[-1].strip() if finals else None,
            verdict=extract_verdict(body),
            code=fences[-1].strip("\n") if fences else None))
    return turns


def _answer_text(turn: Turn, category: str) -> Optional[str]:
    """The gradable artefact of one turn: code for coding, else the FINAL line."""

    return turn.code if category == "coding" else turn.final


def specialist_answer(transcript: str, category: str) -> str:
    """What the category specialist alone concluded (the 'single agent' answer)."""

    turns = parse_turns(transcript)
    primary = CATEGORY_PRIMARY[category]
    for turn in reversed(turns):
        if turn.role == primary:
            answer = _answer_text(turn, category)
            if answer:
                return answer
    for turn in reversed(turns):
        answer = _answer_text(turn, category)
        if answer:
            return answer
    return extract_code(transcript) if category == "coding" else extract_final(transcript)


def aggregate_answer(transcript: str, category: str) -> str:
    """The frozen coalition aggregator of the E2-A execution protocol.

    A specialist owns the answer. The reviewer roles may override it, but only
    through an explicit ``VERDICT: FAIL`` and only if that verdict is the last
    one in the transcript. The naive "last FINAL line wins" rule would hand a
    lone reviewer veto power over a correct specialist answer, which would
    measure review noise rather than coalition quality.
    """

    turns = parse_turns(transcript)
    primary = CATEGORY_PRIMARY[category]
    specialist_at = max((i for i, t in enumerate(turns) if t.role == primary),
                        default=-1)
    decisive: Optional[Turn] = None
    for turn in turns[specialist_at + 1:]:
        if turn.verdict:
            decisive = turn
    if decisive is not None and decisive.verdict == "FAIL":
        override = _answer_text(decisive, category)
        if override:
            return override
    return specialist_answer(transcript, category)


def _vote_key(answer: str, category: str) -> str:
    """Comparable key of one committed answer, for the coalition vote."""

    if category == "reasoning":
        value = normalise_number(answer)
        if value is not None:
            return f"num:{value:.9g}"
    return "txt:" + normalise_text(answer)


def aggregate_answer_parallel(transcript: str, category: str,
                              rule: str = "plurality") -> str:
    """Aggregator of the E2-B parallel protocol: the members vote.

    Reasoning and synthesis answers are decided by a vote over the committed
    ``FINAL`` lines. ``rule`` selects the counting:

    * ``"plurality"`` (default): every non-planner member's answer is one
      vote, restatements included. The coalition submits what the plurality
      of its members ended up believing; ties go to the category specialist
      and then to the latest answer.
    * ``"no_copy"``: a reviewer whose answer restates an answer the
      specialists already gave casts no vote -- the answer contract *forces*
      that restatement ("if you change nothing, restate the previous FINAL
      line"), so a copy carries no independent information. A changed answer
      is a correction and wins ties: the override authority the serial
      aggregator gave a failed review, generalised to both reviewers.

    The planner never votes under either rule: its contract forbids solving
    the task. Coding has no votable answer text, so the last code block wins:
    the verifier's when it rejected the proposal (``VERDICT: FAIL``), else the
    critic's when it rewrote one, else the coder's.
    """

    turns = parse_turns(transcript)
    primary = CATEGORY_PRIMARY[category]
    specialist_roles = ("reasoner", "coder", "researcher")

    if category == "coding":
        specialist_code = [normalise_text(turn.code) for turn in turns
                           if turn.role == "coder" and turn.code]
        for role in ("verifier", "critic"):
            for turn in reversed(turns):
                if turn.role != role or not turn.code:
                    continue
                if normalise_text(turn.code) in specialist_code:
                    continue
                if role == "verifier" and turn.verdict != "FAIL":
                    continue
                return turn.code
        for role in ("coder", "reasoner", "researcher"):
            for turn in reversed(turns):
                if turn.role == role and turn.code:
                    return turn.code
        for turn in reversed(turns):
            if turn.code:
                return turn.code
        return extract_code(transcript)

    votes: Dict[str, List[int]] = {}
    specialist_keys = set()
    for index, turn in enumerate(turns):
        if turn.role in specialist_roles and turn.final:
            key = _vote_key(turn.final, category)
            votes.setdefault(key, []).append(index)
            specialist_keys.add(key)
    corrections = set()
    for index, turn in enumerate(turns):
        if turn.role not in ("critic", "verifier") or not turn.final:
            continue
        key = _vote_key(turn.final, category)
        if rule == "no_copy" and key in specialist_keys:
            continue                    # contract-mandated restatement
        votes.setdefault(key, []).append(index)
        if key not in specialist_keys:
            corrections.add(key)
    if not votes:
        return specialist_answer(transcript, category)

    best = max(len(indexes) for indexes in votes.values())
    winners = [key for key, indexes in votes.items() if len(indexes) == best]
    if len(winners) == 1:
        chosen = winners[0]
    else:
        specialist_key = None
        for turn in reversed(turns):
            if turn.role == primary and turn.final:
                specialist_key = _vote_key(turn.final, category)
                break
        if rule == "no_copy":
            preferred = ([key for key in winners if key in corrections]
                         + ([specialist_key] if specialist_key in winners else []))
        else:
            preferred = [specialist_key] if specialist_key in winners else []
        chosen = (preferred[0] if preferred
                  else max(winners, key=lambda key: max(votes[key])))
    return turns[max(votes[chosen])].final or ""


# -- transcript helpers ----------------------------------------------------
def extract_final(text: str) -> str:
    """The last well-formed ``FINAL:`` line, elif the whole reply."""

    matches = FINAL_RE.findall(text or "")
    if matches:
        return matches[-1].strip()
    return (text or "").strip()


def extract_code(text: str) -> str:
    """The last fenced Python block, elif the first code-looking region.

    The fallback must never go through :func:`extract_final`: stripping the
    surrounding whitespace of a whole program deletes the indentation of its
    first line and turns a correct answer into an ``IndentationError``.
    """

    blocks = FENCE_RE.findall(text or "")
    if blocks:
        return blocks[-1].strip("\n")
    body = (text or "").strip("\n")
    match = CODE_START_RE.search(body)
    return body[match.start():].strip("\n") if match else body


def extract_verdict(text: str) -> Optional[str]:
    matches = VERDICT_RE.findall(text or "")
    return matches[-1].upper() if matches else None


# -- reasoning / math ------------------------------------------------------
def normalise_number(raw: str) -> Optional[float]:
    """Parse a GSM8K-style answer into a float, or ``None``."""

    if raw is None:
        return None
    cleaned = str(raw).strip().replace("\u00a0", " ")
    cleaned = cleaned.replace("$", "").replace("%", "").replace(",", "")
    cleaned = cleaned.rstrip(".")
    if "/" in cleaned:
        parts = cleaned.split("/")
        if len(parts) == 2:
            try:
                numerator, denominator = float(parts[0]), float(parts[1])
                if denominator != 0.0:
                    return numerator / denominator
            except ValueError:
                return None
    try:
        return float(cleaned)
    except ValueError:
        pass
    matches = NUMBER_RE.findall(cleaned)
    return float(matches[-1].replace(",", "")) if matches else None


def grade_reasoning(task: E2ATask, answer: str) -> GradeResult:
    gold = normalise_number(task.gold)
    pred = normalise_number(answer)
    if gold is None:
        ok = answer.strip().lower() == str(task.gold).strip().lower()
        return GradeResult(ok, 1.0 if ok else 0.0, answer, "string-compare")
    if pred is None:
        return GradeResult(False, 0.0, answer, "no-number-in-answer")
    tolerance = max(1e-4, 1e-4 * abs(gold))
    ok = abs(pred - gold) <= tolerance
    return GradeResult(ok, 1.0 if ok else 0.0, answer,
                       f"gold={gold:g} pred={pred:g}")


# -- coding ----------------------------------------------------------------
def run_unit_tests(task: E2ATask, code: str, timeout: float = 25.0
                   ) -> Tuple[bool, str]:
    """HumanEval-style execution: prompt + candidate + official tests."""

    entry = str(task.payload["entry_point"])
    tests = str(task.payload["test"])
    program = f"{task.prompt.rstrip()}\n{code}\n\n{tests}\n\ncheck({entry})\n"
    with tempfile.TemporaryDirectory(prefix="e2a_grade_") as tmp:
        path = os.path.join(tmp, "candidate.py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(program)
        try:
            proc = subprocess.run([sys.executable, path], cwd=tmp, timeout=timeout,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if proc.returncode == 0:
            return True, "ok"
        tail = proc.stdout.decode("utf-8", "replace").strip().splitlines()
        return False, " | ".join(tail[-3:])[:300]


def grade_coding(task: E2ATask, text: str) -> GradeResult:
    code = extract_code(text)
    if not code.strip():
        return GradeResult(False, 0.0, code, "empty-code")
    ok, detail = run_unit_tests(task, code)
    return GradeResult(ok, 1.0 if ok else 0.0, code, detail)


# -- evidence synthesis ----------------------------------------------------
def normalise_text(raw: str) -> str:
    text = str(raw).lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return " ".join(text.split())


def token_f1(gold: str, pred: str) -> float:
    gold_tokens = normalise_text(gold).split()
    pred_tokens = normalise_text(pred).split()
    if not gold_tokens or not pred_tokens:
        return 0.0
    overlap = Counter(gold_tokens) & Counter(pred_tokens)
    common = sum(overlap.values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def grade_synthesis(task: E2ATask, answer: str) -> GradeResult:
    exact = float(normalise_text(answer) == normalise_text(task.gold))
    f1 = token_f1(task.gold, answer)
    ok = bool(exact) or f1 >= SYNTHESIS_F1_THRESHOLD
    return GradeResult(ok, max(exact, f1), answer,
                       f"em={exact:.0f} f1={f1:.3f}",
                       {"em": exact, "f1": f1})


_GRADERS = {"reasoning": grade_reasoning, "coding": grade_coding,
            "synthesis": grade_synthesis}


def grade(task: E2ATask, text: str) -> GradeResult:
    """Grade one task outcome against its objective reference."""

    return _GRADERS[task.category](task, text)


def grade_transcript(task: E2ATask, transcript: str) -> GradeResult:
    """Grade the coalition answer produced by the frozen aggregator."""

    return grade(task, aggregate_answer(transcript, task.category))


def grade_transcript_parallel(task: E2ATask, transcript: str,
                              rule: str = "plurality") -> GradeResult:
    """Grade the voted answer of the E2-B parallel protocol."""

    return grade(task, aggregate_answer_parallel(transcript, task.category, rule))


def grade_specialist(task: E2ATask, transcript: str) -> GradeResult:
    """Grade what the category specialist concluded on its own.

    Reported next to :func:`grade_transcript` so the effect of the reviewer and
    aggregator stages is measurable instead of hidden.
    """

    return grade(task, specialist_answer(transcript, task.category))
