"""Self-consistency probe: is the ceiling the backbone or the protocol?

E2-A found that coalitions do not pay: the specialist alone carries the answer,
the full coalition rescues only 25% of its failures and it breaks 7 answers the
specialist had right, and under the frozen objective the break-even success
gain is unreachable in two of the three categories. Two explanations fit that
equally well -- the backbone is at its capability ceiling, or the capability is
there and a single deterministic sample wastes it.

This probe separates them by drawing k *independent* samples of the same
specialist prompt at temperature > 0. The frozen client pins one sampling seed,
so every sample overrides it; without that the sampler would return the same
completion k times. Samples are combined by majority vote for text answers and
by pass@k for code, where voting over source text is meaningless.

It is a diagnostic, not a result: it runs on the training split and touches no
frozen artefact.
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Sequence

from .config import CATEGORIES, CATEGORY_PRIMARY, E2AConfig
from .graders import grade, grade_specialist
from .llm import LLMClient
from .roles import prompt_version
from .run_e2a import RESULTS_DIR
from .runtime import build_messages
from .tasks import load_tasks


def _baseline() -> Dict[str, float]:
    """Single-shot accuracy of the frozen probe, used as the control arm."""

    path = RESULTS_DIR / "probe_train.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    per_category: Dict[str, List[int]] = collections.defaultdict(list)
    for row in payload.get("rows", []):
        if row.get("setting") == "single":
            per_category[row["category"]].append(int(bool(row["success"])))
    return {category: sum(values) / len(values)
            for category, values in per_category.items() if values}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="self_consistency")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed-base", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    if args.split == "test":
        raise SystemExit("the probe is a diagnostic; it must not touch the test split")

    cfg = E2AConfig()
    tasks = load_tasks(cfg, args.split)
    if args.limit:
        tasks = tasks[:args.limit]
    client = LLMClient(cfg.base_url, cfg.model, args.temperature, cfg.max_tokens,
                       cfg.request_timeout, cfg.max_retries)

    def run_one(job):
        task, sample = job
        role = CATEGORY_PRIMARY[task.category]
        result = client.chat(build_messages(task, role, "", sample),
                             seed=args.seed_base + sample)
        transcript = (f"--- {role.upper()} (agent #{sample}) ---\n"
                      f"{result.text.strip()}")
        grade_result = grade_specialist(task, transcript) if result.ok else None
        return {"task_id": task.task_id, "category": task.category,
                "sample": sample, "ok": bool(result.ok),
                "success": bool(grade_result and grade_result.success),
                "answer": grade_result.answer if grade_result else "",
                "tokens": result.prompt_tokens + result.completion_tokens,
                "error": result.error}

    jobs = [(task, sample) for task in tasks for sample in range(args.k)]
    print(f"self-consistency: {len(tasks)} tasks x k={args.k} "
          f"at temperature={args.temperature}", flush=True)
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_one, jobs))
    print(f"  {len(rows)} samples in {time.time() - started:.1f}s", flush=True)

    by_task: Dict[str, List[Dict]] = collections.defaultdict(list)
    task_of = {task.task_id: task for task in tasks}
    for row in rows:
        by_task[row["task_id"]].append(row)

    summary: Dict[str, Dict[str, float]] = {
        category: {"n": 0.0, "pass1": 0.0, "vote": 0.0, "voted": 0.0, "any": 0.0}
        for category in CATEGORIES}
    for task_id, group in by_task.items():
        task = task_of[task_id]
        bucket = summary[task.category]
        n = len(group)
        bucket["n"] += 1
        bucket["pass1"] += sum(row["success"] for row in group) / n
        bucket["any"] += int(any(row["success"] for row in group))
        if task.category == "coding":
            continue                     # voting over source text is meaningless
        counts = collections.Counter(row["answer"] for row in group if row["answer"])
        if counts:
            top = counts.most_common(1)[0][0]
            bucket["vote"] += int(grade(task, top).success)
            bucket["voted"] += 1

    baseline = _baseline()
    header = (f"{'category':10s} {'n':>4s} {'temp0':>7s} {'pass@1':>7s} "
              f"{'vote':>7s} {'pass@k':>7s}")
    print("\n" + header)
    payload_rows = []
    for category in CATEGORIES:
        bucket = summary[category]
        n = max(bucket["n"], 1.0)
        pass1 = bucket["pass1"] / n
        voted = bucket["voted"]
        vote = bucket["vote"] / voted if voted else float("nan")
        anyk = bucket["any"] / n
        base = baseline.get(category, float("nan"))
        print(f"{category:10s} {int(bucket['n']):4d} {base:7.3f} {pass1:7.3f} "
              f"{vote:7.3f} {anyk:7.3f}")
        payload_rows.append({"category": category, "n": bucket["n"],
                             "temp0_single": base, "pass_at_1": pass1,
                             "majority_vote": vote, "pass_at_k": anyk})

    out = RESULTS_DIR / "self_consistency.json"
    out.write_text(json.dumps({
        "prompt_version": prompt_version(), "split": args.split, "k": args.k,
        "temperature": args.temperature, "seed_base": args.seed_base,
        "model": cfg.model, "summary": payload_rows, "rows": rows,
        "llm_stats": client.stats(),
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
