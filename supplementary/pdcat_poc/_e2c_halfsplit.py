"""E2-C halfsplit diagnostic: can a coalition transfer information at all?

Splits a GSM8K problem into two halves across two roles (planner sees part 1,
reasoner - the graded primary - sees part 2) and runs five deterministic T=0
executions per task:

  oracle         reasoner on the full problem              (solvability ceiling)
  part_planner   planner alone on part 1                   (single, sees half)
  part_reasoner  reasoner alone on part 2                  (single, sees half)
  relay_prose    planner part1 -> reasoner part2 + transcript(planner prose)
  relay_raw      reasoner part2 + verbatim raw part 1      (shared-context handoff)

relay_prose mirrors the current serial protocol; relay_raw mirrors a
shared-context handoff. Grading uses the frozen reasoning grader (exact number).
Writes results_e2c/halfsplit_scan.json.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from pdcat.e2a.config import E2AConfig
from pdcat.e2a.graders import grade, specialist_answer
from pdcat.e2a.run_e2a import make_client
from pdcat.e2a.runtime import build_messages
from pdcat.e2a.tasks import _partition, load_category

SCAN_SEED = 7373
NOTE = (
    "COALITION NOTE: you can see only one part of the problem data; a teammate "
    "sees the rest. Quote every decisive number or fact you find verbatim on "
    "its own line prefixed \"EVIDENCE: \".")


def turn(role: str, agent_id: int, text: str) -> str:
    return f"--- {role.upper()} (agent #{agent_id}) ---\n{text.strip()}"


def split_halves(question: str):
    parts = re.split(r"(?<=[.!?])\s+", question.strip())
    if len(parts) >= 2:
        best, cut = None, 1
        total = len(question)
        for k in range(1, len(parts)):
            prefix = len(" ".join(parts[:k]))
            gap = abs(prefix - total / 2)
            if best is None or gap < best:
                best, cut = gap, k
        return " ".join(parts[:cut]), " ".join(parts[cut:])
    mid = len(question) // 2
    left = question.rfind(" ", 0, mid)
    right = question.find(" ", mid)
    if left < 0 and right < 0:
        return question, ""
    cut = left if right < 0 or (left >= 0 and mid - left <= right - mid) else right
    return question[:cut], question[cut:].lstrip()


def view_prompt(half: str, note: bool) -> str:
    text = f"PROBLEM DATA\n{half}"
    if note:
        text += f"\n\n{NOTE}"
    return text


def ok_of(task, call) -> bool:
    if not call.ok:
        return False
    role_guess = "reasoner"
    return bool(grade(task, specialist_answer(
        turn(role_guess, 1, call.text), "reasoning")).success)

def scan_task(task, client, cfg):
    half_a, half_b = split_halves(task.prompt)
    if not half_a or not half_b:
        return {"task_id": task.task_id, "skip": "cannot-split"}
    started = time.time()
    call_oracle = client.chat(build_messages(task, "reasoner", "", 1))
    call_plan = client.chat(build_messages(
        replace(task, prompt=view_prompt(half_a, note=True)), "planner", "", 0))
    call_rea = client.chat(build_messages(
        replace(task, prompt=view_prompt(half_b, note=False)), "reasoner", "", 1))
    call_prose = client.chat(build_messages(
        replace(task, prompt=view_prompt(half_b, note=False)), "reasoner",
        turn("planner", 0, call_plan.text), 1))
    raw = (f"--- PLANNER (agent #0) ---\n"
           f"RAW PROBLEM DATA SHARED BY TEAMMATE (verbatim):\n{half_a}")
    call_raw = client.chat(build_messages(
        replace(task, prompt=view_prompt(half_b, note=False)), "reasoner", raw, 1))
    tokens = sum(r.prompt_tokens + r.completion_tokens for r in
                 (call_oracle, call_plan, call_rea, call_prose, call_raw))
    return {
        "task_id": task.task_id, "gold": task.gold,
        "half_a_chars": len(half_a), "half_b_chars": len(half_b),
        "oracle": ok_of(task, call_oracle), "part_planner": ok_of(task, call_plan),
        "part_reasoner": ok_of(task, call_rea), "relay_prose": ok_of(task, call_prose),
        "relay_raw": ok_of(task, call_raw), "tokens": tokens,
        "wall": round(time.time() - started, 2),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="_e2c_halfsplit")
    parser.add_argument("--results-dir", default="results_e2c")
    parser.add_argument("--scan", type=int, default=60)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tag", default="_halfsplit")
    args = parser.parse_args(argv)

    cfg = E2AConfig()
    client = make_client(cfg)
    tasks = load_category(cfg, "reasoning")
    parts = _partition(tasks, "reasoning", cfg)
    used = {t.task_id for group in parts.values() for t in group}
    remainder = [t for t in tasks if t.task_id not in used]
    order = np.random.default_rng(SCAN_SEED).permutation(len(remainder))
    chosen = [remainder[int(i)] for i in order[:args.scan]]
    print(f"halfsplit pool {len(chosen)} of {len(remainder)} unused reasoning tasks",
          flush=True)

    rows = []
    started = time.time()

    def work(item):
        try:
            return scan_task(item, client, cfg)
        except Exception as exc:
            return {"task_id": item.task_id, "skip": f"error:{exc!r}"[:200]}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(work, chosen), 1):
            rows.append(row)
            if i % 20 == 0 or i == len(chosen):
                print(f"[{i}/{len(chosen)}] elapsed {time.time() - started:.0f}s",
                      flush=True)

    good = [r for r in rows if not r.get("skip")]
    n = max(len(good), 1)

    def rate(key, subset=None):
        sub = subset if subset is not None else good
        return sum(1 for r in sub if r[key]) / max(len(sub), 1)

    solvable = [r for r in good if r["oracle"]]
    print(f"n={len(good)} solvable(oracle)={len(solvable)}", flush=True)
    print(f"ALL      planner={rate('part_planner'):.3f} reasoner={rate('part_reasoner'):.3f} "
          f"prose={rate('relay_prose'):.3f} raw={rate('relay_raw'):.3f}", flush=True)
    if solvable:
        print(f"ORACLE-SOLVABLE n={len(solvable)} planner={rate('part_planner', solvable):.3f} "
              f"reasoner={rate('part_reasoner', solvable):.3f} "
              f"prose={rate('relay_prose', solvable):.3f} "
              f"raw={rate('relay_raw', solvable):.3f}", flush=True)
        bothfail_prose = [r for r in solvable
                          if not r["part_planner"] and not r["part_reasoner"]]
        print(f"both-singles-fail n={len(bothfail_prose)} "
              f"prose={sum(1 for r in bothfail_prose if r['relay_prose']) / max(len(bothfail_prose), 1):.3f} "
              f"raw={sum(1 for r in bothfail_prose if r['relay_raw']) / max(len(bothfail_prose), 1):.3f}",
              flush=True)

    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"halfsplit_scan{args.tag}.json").write_text(
        json.dumps({"rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}/halfsplit_scan{args.tag}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
