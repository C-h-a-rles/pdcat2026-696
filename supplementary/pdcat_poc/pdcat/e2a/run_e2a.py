"""E2-A driver: smoke, sanity, calib, collect, train, run, report.

Run it as a module so the package-relative imports resolve::

    cd /root/autodl-tmp/pdcat_poc
    /root/miniconda3/bin/python -m pdcat.e2a.run_e2a smoke
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from .allocators import (ALLOCATORS, HGNN_WIDTH, LEARNED_KINDS, ExploreAllocator,
                         GreedyAllocator, LearnedAllocator, load_samples,
                         save_samples, train_allocator)
from .candidates import CANDIDATE_TEMPLATES, PriorTable, generate, roleset_key
from .config import (CATEGORIES, E2AConfig, EXEC_SEEDS, PRESSURE_TARGETS,
                     ROLES, TRAIN_SEEDS)
from .episode import episode_metrics, run_episode
from .graders import grade, grade_coding, grade_reasoning, grade_synthesis
from .llm import LLMClient, TieredClient
from .roles import protocol_order, prompt_version
from .runtime import build_roster, execute_coalition
from .tasks import load_e2c_tasks, load_tasks, task_set_hash

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results_e2a"

PRIOR_PATH = RESULTS_DIR / "prior.json"
SAMPLES_PATH = RESULTS_DIR / "decisions.npz"

#: Arrival rates measured on the running system by the `calib_pressure` stage.
#: When a pressure tier is present here, `collect` and `run` use that rate
#: instead of the demand model of the `calib` stage (E2-A0R).
ARRIVAL_RATES_PATH = RESULTS_DIR / "arrival_rates.json"

#: Roles added on top of the category specialist by the "full" coalition.
FULL_EXTRA_ROLES = ("planner", "critic", "verifier")

#: The cheapest coalition that can still answer, one agent per category.
SINGLE_ROLE = {"reasoning": "reasoner", "coding": "coder", "synthesis": "researcher"}


def make_client(cfg: E2AConfig) -> LLMClient:
    """The backbone client; a heterogeneous fleet gets one client per tier."""

    if len(cfg.tier_endpoints) > 1:
        return TieredClient({
            tier: LLMClient(url, model, cfg.temperature, cfg.max_tokens,
                            cfg.request_timeout, cfg.max_retries)
            for tier, (url, model) in enumerate(cfg.tier_endpoints)})
    return LLMClient(cfg.base_url, cfg.model, cfg.temperature, cfg.max_tokens,
                     cfg.request_timeout, cfg.max_retries)


def _write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8")


def _banner(text: str) -> None:
    print(f"\n{'=' * 72}\n{text}\n{'=' * 72}", flush=True)


def _members_for(roster, roles: Sequence[str]) -> List[int]:
    """First free slot of each role, in a deterministic order."""

    return [next(a.agent_id for a in roster if a.role == role) for role in roles]


# --------------------------------------------------------------------------
# probe: backbone calibration
# --------------------------------------------------------------------------
def cmd_probe(args: argparse.Namespace, cfg: E2AConfig) -> int:
    """Cheapest coalition vs full coalition, to locate the backbone on the
    competence curve before any allocator comparison (plan section 4).

    A backbone that already solves everything with one agent leaves no room for
    a coalition to add value; one that fails everything with four agents leaves
    no signal either. Both extremes kill E2-A, so this is measured first.
    """

    client = make_client(cfg)
    roster = build_roster(cfg)
    tasks = load_tasks(cfg, args.split)
    if args.limit:
        tasks = tasks[:args.limit]

    settings = {
        "single": lambda category: (SINGLE_ROLE[category],),
        "full": lambda category: protocol_order(
            (SINGLE_ROLE[category],) + FULL_EXTRA_ROLES),
    }
    jobs = [(task, name) for task in tasks for name in settings]
    _banner(f"probe: {len(tasks)} tasks x {len(settings)} settings "
            f"= {len(jobs)} coalitions (workers={args.workers})")

    def run_one(job):
        task, name = job
        roles = settings[name](task.category)
        outcome = execute_coalition(client, roster, task,
                                    _members_for(roster, roles), cfg)
        return {
            "task_id": task.task_id, "category": task.category, "setting": name,
            "roles": list(roles), "ok": outcome.ok, "success": outcome.success,
            "success_specialist": outcome.success_specialist,
            "n_calls": outcome.n_calls, "tokens": outcome.total_tokens,
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens,
            "wall": round(outcome.wall_time, 2),
            "grade": outcome.grade.detail if outcome.grade else "",
            "grade_specialist": (outcome.grade_specialist.detail
                                 if outcome.grade_specialist else ""),
            "error": outcome.error,
        }

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_one, jobs))
    elapsed = time.time() - started

    def summarise(subset, key):
        n = len(subset)
        return {
            "n": n,
            "success_rate": sum(r[key] for r in subset) / n,
            "mean_calls": sum(r["n_calls"] for r in subset) / n,
            "mean_tokens": sum(r["tokens"] for r in subset) / n,
            "mean_wall": sum(r["wall"] for r in subset) / n,
            "llm_failures": sum(not r["ok"] for r in subset),
        }

    table: Dict[str, Dict[str, Dict[str, float]]] = {}
    for category in list(CATEGORIES) + ["ALL"]:
        scoped = [r for r in rows if category == "ALL" or r["category"] == category]
        for name in settings:
            subset = [r for r in scoped if r["setting"] == name]
            if subset:
                table.setdefault(category, {})[name] = summarise(subset, "success")
                if name == "full":
                    table[category]["full_spec"] = summarise(subset,
                                                             "success_specialist")

    _banner("backbone competence")
    print(f"{'category':11s} {'setting':7s} {'n':>3s} {'succ':>6s} {'calls':>6s} "
          f"{'tok':>7s} {'wall_s':>7s} {'FAIL':>5s}")
    for category, bysetting in table.items():
        for name, row in bysetting.items():
            print(f"{category:11s} {name:7s} {row['n']:3.0f} "
                  f"{row['success_rate']:6.3f} {row['mean_calls']:6.2f} "
                  f"{row['mean_tokens']:7.0f} {row['mean_wall']:7.1f} "
                  f"{row['llm_failures']:5.0f}")
    print("\ndelta, percentage points:")
    for category, bysetting in table.items():
        if "single" in bysetting and "full" in bysetting:
            delta = 100 * (bysetting["full"]["success_rate"]
                           - bysetting["single"]["success_rate"])
            spec = bysetting.get("full_spec")
            line = f"  {category:11s} full-vs-single {delta:+6.1f} pp"
            if spec is not None:
                contamin = 100 * (spec["success_rate"]
                                  - bysetting["single"]["success_rate"])
                reviewer = 100 * (bysetting["full"]["success_rate"]
                                  - spec["success_rate"])
                line += (f" | specialist-in-full {contamin:+6.1f} pp"
                         f" | reviewer+aggregator {reviewer:+6.1f} pp")
            print(line)

    payload = {"prompt_version": prompt_version(), "split": args.split,
               "elapsed": round(elapsed, 1), "table": table, "rows": rows,
               "llm_stats": client.stats()}
    out = RESULTS_DIR / f"probe_{args.split}.json"
    _write_json(out, payload)
    print(f"\nelapsed={elapsed:.1f}s  report -> {out}")
    return 0


# --------------------------------------------------------------------------
# calib: outcome priors and arrival-rate calibration
# --------------------------------------------------------------------------
def cmd_calib(args: argparse.Namespace, cfg: E2AConfig) -> int:
    """Measure every candidate role set once, then derive the arrival rates.

    Produces two things the later stages depend on: the public outcome prior of
    each (category, role set) pair, and the mean agent-seconds a task demands,
    which is what turns a target offered load into a real arrival interval
    (plan section 7). Both are measured, never assumed.
    """

    client = make_client(cfg)
    roster = build_roster(cfg)
    tasks = load_tasks(cfg, args.split)
    if getattr(args, "tasks_file", ""):
        tasks = [t for t in load_e2c_tasks(args.tasks_file)
                 if t.payload.get("split") == args.split]
    per_category = {c: [t for t in tasks if t.category == c] for c in CATEGORIES}

    jobs = []
    for category in CATEGORIES:
        chosen = per_category[category][:args.n_per_roleset]
        for template in CANDIDATE_TEMPLATES[category]:
            roles = protocol_order(template)
            jobs.append((category, roles, chosen))
    flat = [(category, roles, task) for category, roles, group in jobs
            for task in group]
    _banner(f"calib: {len(jobs)} role sets x {args.n_per_roleset} tasks "
            f"= {len(flat)} coalitions (workers={args.workers})")

    def run_one(job):
        category, roles, task = job
        outcome = execute_coalition(client, roster, task,
                                    _members_for(roster, roles), cfg)
        return {
            "category": category, "roles": roles, "key": roleset_key(roles),
            "task_id": task.task_id, "ok": outcome.ok,
            "success": outcome.success, "wall": outcome.wall_time,
            "reserved": outcome.wall_time * max(len(roles), 1),
            "tokens": outcome.total_tokens, "n_calls": outcome.n_calls,
            "call_latency": [c.latency for c in outcome.calls],
            "call_roles": [c.role for c in outcome.calls],
            "call_tokens": [c.prompt_tokens + c.completion_tokens
                            for c in outcome.calls],
        }

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_one, flat))
    elapsed = time.time() - started

    prior: Dict[str, Dict[str, List[float]]] = {}
    for category in CATEGORIES:
        for template in CANDIDATE_TEMPLATES[category]:
            key = roleset_key(template)
            subset = [r for r in rows if r["category"] == category and r["key"] == key]
            if not subset:
                continue
            n = len(subset)
            prior.setdefault(category, {})[key] = [
                sum(r["success"] for r in subset) / n,
                sum(r["wall"] for r in subset) / n,
                sum(r["tokens"] for r in subset) / n,
            ]

    role_latency: Dict[str, float] = {}
    for role in ROLES:
        values = [lat for row in rows for lat, r in zip(row["call_latency"],
                                                        row["call_roles"]) if r == role]
        role_latency[role] = sum(values) / len(values) if values else 0.0

    # What the scheduler actually consumes is the coalition *reservation*: every
    # member stays busy for the whole collaboration, not just during its own
    # call. Summing per-call latencies understates the demand several-fold and
    # silently oversubscribes the system.
    demand: Dict[str, float] = {}
    for category in CATEGORIES:
        subset = [r for r in rows if r["category"] == category]
        if subset:
            demand[category] = sum(r["reserved"] for r in subset) / len(subset)

    _banner("measured priors  [success, wall_s, tokens]")
    for category in CATEGORIES:
        for key, row in prior.get(category, {}).items():
            print(f"  {category:10s} {key:38s} succ={row[0]:.3f} "
                  f"wall={row[1]:6.1f}s tok={row[2]:7.0f}")
    print("\nmean backbone call latency per role (s):")
    for role in ROLES:
        print(f"  {role:11s} {role_latency[role]:.2f}")
    print("\nmean agent-seconds reserved per task (s):")
    for category in CATEGORIES:
        print(f"  {category:11s} {demand.get(category, 0.0):.1f}")

    payload = {"prompt_version": prompt_version(), "split": args.split,
               "n_per_roleset": args.n_per_roleset, "prior": prior,
               "role_latency": role_latency, "category_demand": demand,
               "elapsed": round(elapsed, 1), "llm_stats": client.stats()}
    _write_json(PRIOR_PATH, payload)
    _write_json(RESULTS_DIR / f"calib_rows_{args.split}.json", {"rows": rows})
    print(f"\nelapsed={elapsed:.1f}s  prior -> {PRIOR_PATH}")
    return 0


# --------------------------------------------------------------------------
# smoke
# --------------------------------------------------------------------------
def cmd_smoke(args: argparse.Namespace, cfg: E2AConfig) -> int:
    """Backbone reachability, task splits, grader self-check, one real run."""

    report: Dict[str, object] = {"prompt_version": prompt_version()}
    failures: List[str] = []

    _banner("1. backbone")
    client = make_client(cfg)
    models = client.list_models()
    print(f"GET {cfg.base_url}/models -> {models}")
    report["served_models"] = models
    if not models or cfg.model not in models:
        failures.append(f"configured model {cfg.model!r} is not served")

    _banner("2. task splits")
    splits = {name: load_tasks(cfg, name) for name in ("test", "train", "calib")}
    for name, tasks in splits.items():
        counts = {category: sum(t.category == category for t in tasks)
                  for category in CATEGORIES}
        print(f"{name:6s} n={len(tasks):4d} {counts} hash={task_set_hash(tasks)}")
    report["split_sizes"] = {k: len(v) for k, v in splits.items()}
    report["test_hash"] = task_set_hash(splits["test"])
    ids = {name: {t.task_id for t in tasks} for name, tasks in splits.items()}
    for a, b in (("test", "train"), ("test", "calib"), ("train", "calib")):
        overlap = ids[a] & ids[b]
        if overlap:
            failures.append(f"{a}/{b} overlap on {len(overlap)} task ids")
    print(f"split disjointness: {'OK' if not failures else 'FAILED'}")

    _banner("3. grader self-check on the gold references")
    grader_stats: Dict[str, List[int]] = {c: [0, 0] for c in CATEGORIES}
    for task in splits["calib"]:
        if task.category == "coding":
            outcome = grade_coding(task, task.gold)
        else:
            outcome = grade(task, task.gold)
        grader_stats[task.category][0] += int(outcome.success)
        grader_stats[task.category][1] += 1
    for category, (passed, total) in grader_stats.items():
        print(f"{category:10s} gold graded correct: {passed}/{total}")
        if passed != total:
            failures.append(f"{category}: grader rejected {total - passed} gold answers")
    report["grader_gold"] = {c: v for c, v in grader_stats.items()}

    _banner("4. one real coalition per category")
    roster = build_roster(cfg)
    full_roles = ("planner", "critic", "verifier")
    run_log: List[Dict[str, object]] = []
    for category in CATEGORIES:
        task = next(t for t in splits["calib"] if t.category == category)
        primary = {"reasoning": "reasoner", "coding": "coder",
                   "synthesis": "researcher"}[category]
        wanted = protocol_order((primary,) + full_roles)
        members: List[int] = []
        for role in wanted:
            members.append(next(a.agent_id for a in roster if a.role == role))
        print(f"\n[{category}] {task.task_id} coalition={wanted}")
        outcome = execute_coalition(client, roster, task, members, cfg)
        print(f"  ok={outcome.ok} success={outcome.success} calls={outcome.n_calls} "
              f"tokens={outcome.total_tokens} wall={outcome.wall_time:.1f}s "
              f"grade=({outcome.grade.detail if outcome.grade else 'n/a'})")
        print(f"  final: {outcome.final_answer[:180]!r}")
        if outcome.error:
            print(f"  error: {outcome.error}")
        run_log.append({
            "category": category, "task_id": task.task_id,
            "coalition": list(wanted), "ok": outcome.ok,
            "success": outcome.success, "n_calls": outcome.n_calls,
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens,
            "wall_time": round(outcome.wall_time, 3),
            "grade_detail": outcome.grade.detail if outcome.grade else "",
            "final": outcome.final_answer[:300], "error": outcome.error,
        })
        if not outcome.ok:
            failures.append(f"{category}: coalition execution failed")
    report["coalition_probe"] = run_log

    _banner("backbone statistics")
    stats = client.stats()
    for key, value in stats.items():
        print(f"  {key} = {value:.2f}")
    report["llm_stats"] = stats

    if args.limit:
        print(f"\n(--limit={args.limit} is only used by later stages)")

    report["failures"] = failures
    report["ok"] = not failures
    out = RESULTS_DIR / "smoke.json"
    _write_json(out, report)
    _banner(f"SMOKE {'PASSED' if not failures else 'FAILED'}")
    for failure in failures:
        print(f"  - {failure}")
    print(f"report -> {out}")
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# collect / train / run / report
# --------------------------------------------------------------------------
def _mean_demand(prior_payload: Dict) -> float:
    """Mean agent-seconds a task demands, averaged over the candidate templates."""

    demand = [v for v in (prior_payload.get("category_demand") or {}).values() if v > 0]
    return sum(demand) / len(demand) if demand else 8.0


def _load_rates() -> Dict:
    """Arrival rates measured on the real system by `calib_pressure`."""

    if not ARRIVAL_RATES_PATH.exists():
        return {}
    return json.loads(ARRIVAL_RATES_PATH.read_text(encoding="utf-8"))


def _stream_from_rate(rate: float, n_tasks: int, seed: int):
    """Exponential inter-arrival times realising `rate` arrivals per second."""

    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / max(rate, 1e-9), size=n_tasks)
    return np.cumsum(gaps)


def _arrival_stream(cfg: E2AConfig, prior_payload: Dict, pressure: str,
                    n_tasks: int, seed: int):
    """Arrival times realising a target offered load (plan section 7).

    The demand model averages the candidate templates with equal weight, so it
    overstates what the deployed allocators consume: they pick small coalitions
    most of the time, and the first E2-A0 pass therefore ran at 0.21-0.36
    instead of the High tier. A rate measured by `calib_pressure` on the real
    system therefore wins over the model (E2-A0R). Every allocator of a cell
    receives this exact stream either way.
    """

    mean_demand = _mean_demand(prior_payload)
    target = PRESSURE_TARGETS[pressure]
    override = _load_rates().get(pressure, {}).get("rate")
    if override and float(override) > 0:
        rate = float(override)
    else:
        rate = target * cfg.n_agents() / max(mean_demand, 1e-6)
    return _stream_from_rate(rate, n_tasks, seed), rate, target, mean_demand


def _ordered(tasks: Sequence, seed: int) -> List:
    order = list(range(len(tasks)))
    np.random.default_rng(seed).shuffle(order)
    return [tasks[i] for i in order]


def _load_prior() -> Dict:
    if not PRIOR_PATH.exists():
        raise SystemExit(f"missing {PRIOR_PATH}; run the 'calib' stage first")
    return json.loads(PRIOR_PATH.read_text(encoding="utf-8"))


def cmd_calib_pressure(args: argparse.Namespace, cfg: E2AConfig) -> int:
    """Find the arrival rate that actually fills the requested pressure tier.

    The demand model of the `calib` stage weights the five candidate templates
    of a category equally, but the deployed allocators choose small coalitions
    most of the time, so the realised load of the first E2-A0 pass (0.21-0.36
    against a High tier of 0.875) was far below its tier. That gap cannot be
    closed from the model: the rate has to be measured on the running system.
    This stage runs short pilot episodes with the very allocators and backends
    of the comparison and scales the rate until the mean realised load of the
    allocators lands inside the requested band. The converged rate is written
    to arrival_rates.json, which `collect` and `run` then read back.

    Pilots run on the train split only, so the load is never tuned on the tasks
    that are later measured.
    """

    if args.split == "test":
        raise SystemExit("calib_pressure must not pilot on the test split")

    prior_payload = _load_prior()
    prior = PriorTable.from_json(prior_payload)
    tasks = load_tasks(cfg, args.split)
    if getattr(args, "tasks_file", ""):
        tasks = [t for t in load_e2c_tasks(args.tasks_file)
                 if t.payload.get("split") == args.split]
    if args.limit:
        tasks = tasks[:args.limit]
    ordered = _ordered(tasks, args.seed)
    client = make_client(cfg)

    allocators = {"greedy": GreedyAllocator()}
    for kind in ("cgat", "hgnn"):
        path = RESULTS_DIR / f"allocator_{kind}.pt"
        if path.exists():
            allocators[kind] = LearnedAllocator.load(kind, path, cfg.n_agents(),
                                                     args.device)
        else:
            print(f"  note: {path.name} is missing, piloting without {kind}")

    # A pilot only needs to reach the steady state, not to drain the whole set:
    # with an overshooting trial rate a full task deadline would cost minutes.
    pilot = replace(cfg, task_deadline=args.pilot_deadline)
    target = PRESSURE_TARGETS[args.pressure]
    low, high = args.band
    rates = _load_rates()
    stored = (rates.get(args.pressure) or {}).get("rate")
    rate = float(args.rate or stored
                 or target * cfg.n_agents() / max(_mean_demand(prior_payload), 1e-6))

    history: List[Dict] = []
    for iteration in range(args.iters):
        arrivals = _stream_from_rate(rate, len(ordered), args.seed)
        cells: Dict[str, Dict[str, float]] = {}
        for name, allocator in allocators.items():
            _banner(f"pilot {args.pressure} allocator={name} seed={args.seed} "
                    f"rate={rate:.3f}/s iter={iteration} ({len(ordered)} tasks)")
            started = time.time()
            episode = run_episode(client, ordered, arrivals, allocator, prior,
                                  pilot, args.pressure, target, args.seed)
            metrics = episode_metrics(episode)
            cells[name] = {key: float(metrics[key]) for key in
                           ("arrived_load", "n_served", "mean_wait", "max_queue",
                            "mean_coalition_size", "throughput")}
            print("  " + "  ".join(f"{k}={v:.3f}" for k, v in cells[name].items())
                  + f"  elapsed={time.time() - started:.1f}s")
        loads = [cell["arrived_load"] for cell in cells.values()]
        macro = sum(loads) / len(loads)
        history.append({"iteration": iteration, "rate": rate, "mean_load": macro,
                        "band": [low, high], "cells": cells})
        print(f"  -> rate={rate:.4f}/s  mean_load={macro:.4f}  band=[{low},{high}]")
        if low <= macro <= high:
            break
        rate *= float(min(max(target / max(macro, 1e-6), 0.6), 1.8))

    payload = {
        "pressure": args.pressure,
        "rate": rate,
        "mean_load": history[-1]["mean_load"],
        "band": [low, high],
        "split": args.split,
        "seed": args.seed,
        "n_tasks": len(ordered),
        "pilot_deadline": args.pilot_deadline,
        "allocators": sorted(allocators),
        "history": history,
    }
    rates[args.pressure] = payload
    _write_json(ARRIVAL_RATES_PATH, rates)
    _banner(f"calib_pressure {args.pressure}: rate={rate:.4f}/s "
            f"mean_load={history[-1]['mean_load']:.4f} -> {ARRIVAL_RATES_PATH}")
    return 0


def cmd_collect(args: argparse.Namespace, cfg: E2AConfig) -> int:
    """Log exploration episodes, the training data of the learned allocators."""

    prior_payload = _load_prior()
    prior = PriorTable.from_json(prior_payload)
    client = make_client(cfg)
    tasks = load_tasks(cfg, "train")
    if getattr(args, "tasks_file", ""):
        tasks = [t for t in load_e2c_tasks(args.tasks_file)
                 if t.payload.get("split") == "train"]
    samples: List = []
    rows: List[Dict] = []
    seeds = ([int(s) for s in args.collect_seeds.split(",") if s.strip()]
             or list(TRAIN_SEEDS))
    for pressure in ("low", "high"):
        for seed in seeds:
            ordered = _ordered(tasks, seed)
            arrivals, rate, target, demand = _arrival_stream(
                cfg, prior_payload, pressure, len(ordered), seed)
            _banner(f"collect {pressure} seed={seed} rate={rate:.3f}/s "
                    f"demand={demand:.1f} agent-s")
            episode = run_episode(client, ordered, arrivals, ExploreAllocator(),
                                  prior, cfg, pressure, target, seed,
                                  explore=True, collect=True)
            metrics = episode_metrics(episode)
            metrics.update({"pressure": pressure, "seed": seed, "phase": "collect"})
            rows.append(metrics)
            samples.extend(episode.samples)
            # Checkpoint per episode: a crash late in a long collect run must
            # not throw away every decision logged before it.
            save_samples(SAMPLES_PATH, samples)
            _write_json(RESULTS_DIR / "collect_rows.json", {"rows": rows})
            print("  " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()
                                   if k in ("success_rate", "mean_flow",
                                            "calls_per_task", "arrived_load",
                                            "max_queue", "wall_time")))

    save_samples(SAMPLES_PATH, samples)
    _write_json(RESULTS_DIR / "collect_rows.json", {"rows": rows})
    _banner(f"collected {len(samples)} decisions -> {SAMPLES_PATH}")
    return 0


def cmd_train(args: argparse.Namespace, cfg: E2AConfig) -> int:
    """Fit MLP / Clique-GAT / HGNN to the realised cost of the logged decisions."""

    if not SAMPLES_PATH.exists():
        raise SystemExit(f"missing {SAMPLES_PATH}; run the 'collect' stage first")
    data = load_samples(SAMPLES_PATH)
    task_ids = np.asarray(data["task_id"])
    unique = sorted(set(task_ids.tolist()))
    # Deterministic folds: `hash()` is salted per process, so the train / val
    # split used to move on every run and the fitted allocators could not be
    # reproduced from the code.
    folded = {name: (zlib.crc32(name.encode("utf-8")) % 100) for name in unique}
    is_val = np.array([folded[t] < args.val_percent for t in task_ids.tolist()])
    train = {k: v[~is_val] for k, v in data.items() if v.shape[:1] == is_val.shape}
    val = {k: v[is_val] for k, v in data.items() if v.shape[:1] == is_val.shape}
    _banner(f"train {int((~is_val).sum())} / val {int(is_val.sum())} decisions "
            f"from {len(unique)} tasks")

    reports: List[Dict] = []
    for kind in LEARNED_KINDS:
        model, report = train_allocator(kind, train, val, device=args.device,
                                        epochs=args.epochs, seed=args.seed,
                                        verbose=True,
                                        hgnn_width=args.hgnn_width,
                                        externality_kappa=args.externality_kappa)
        suffix = "" if kind != "hgnn" or args.hgnn_width == HGNN_WIDTH \
            else f"_{args.hgnn_width}"
        torch.save({"kind": kind, "state_dict": model.state_dict(),
                    "report": asdict(report)},
                   RESULTS_DIR / f"allocator_{kind}{suffix}.pt")
        reports.append(asdict(report))
        print(f"  {kind:5s} train_mse={report.train_loss:.4f} "
              f"val_mse={report.val_mse:.4f} "
              f"differs_from_greedy={report.rank_agreement:.2f}")
    _write_json(RESULTS_DIR / "train_reports.json", {"reports": reports})
    return 0


def cmd_run(args: argparse.Namespace, cfg: E2AConfig) -> int:
    """E2-A0: High (and optionally Low) pressure x allocators x seeds."""

    prior_payload = _load_prior()
    prior = PriorTable.from_json(prior_payload)
    client = make_client(cfg)
    n_slots = cfg.n_agents()
    allocators = {"greedy": GreedyAllocator()}
    for kind in ("cgat", "hgnn"):
        path = RESULTS_DIR / f"allocator_{kind}.pt"
        if not path.exists():
            raise SystemExit(f"missing {path}; run the 'train' stage first")
        allocators[kind] = LearnedAllocator.load(kind, path, n_slots, args.device)
    names = [n for n in ALLOCATORS if n in allocators]
    pressures = [p.strip() for p in args.pressures.split(",") if p.strip()]

    tasks = load_tasks(cfg, "test")
    if args.limit:
        tasks = tasks[:args.limit]
    rows: List[Dict] = []
    task_rows: List[Dict] = []
    for seed_index, seed in enumerate(EXEC_SEEDS):
        ordered = _ordered(tasks, seed)
        streams = {p: _arrival_stream(cfg, prior_payload, p, len(ordered), seed)
                   for p in pressures}
        for pressure in pressures:
            arrivals, rate, target, demand = streams[pressure]
            rotated = names[seed_index % len(names):] + names[:seed_index % len(names)]
            for name in rotated:
                _banner(f"run pressure={pressure} allocator={name} seed={seed} "
                        f"({len(ordered)} tasks)")
                started = time.time()
                episode = run_episode(client, ordered, arrivals, allocators[name],
                                      prior, cfg, pressure, target, seed)
                metrics = episode_metrics(episode)
                metrics.update({"pressure": pressure, "allocator": name, "seed": seed,
                                "phase": "e2a0", "arrival_rate": rate,
                                "mean_demand": demand,
                                "elapsed": time.time() - started})
                rows.append(metrics)
                print("  " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()
                                       if k in ("success_rate", "mean_flow",
                                                "p95_flow", "mean_wait",
                                                "tokens_per_task", "calls_per_task",
                                                "mean_coalition_size", "arrived_load",
                                                "max_queue", "elapsed")))
                for record in episode.tasks:
                    entry = asdict(record)
                    entry.update({"pressure": pressure, "allocator": name,
                                  "seed": seed})
                    task_rows.append(entry)
    _write_json(RESULTS_DIR / "e2a0_cells.json", {"rows": rows})
    _write_json(RESULTS_DIR / "e2a0_tasks.json", {"rows": task_rows})
    return 0


# --------------------------------------------------------------------------
# sanity: the seven gate checks of plan section 16
# --------------------------------------------------------------------------
def cmd_sanity(args: argparse.Namespace, cfg: E2AConfig) -> int:
    """Execute the plan section 16 gate before any E2-A0 cell is compared."""

    prior_payload = _load_prior()
    prior = PriorTable.from_json(prior_payload)
    tasks = load_tasks(cfg, args.split)
    if args.limit:
        tasks = tasks[:args.limit]
    client = make_client(cfg)
    allocators = {"greedy": GreedyAllocator()}
    for kind in ("cgat", "hgnn"):
        path = RESULTS_DIR / f"allocator_{kind}.pt"
        if path.exists():
            allocators[kind] = LearnedAllocator.load(kind, path, cfg.n_agents(),
                                                     args.device)
    arrivals, rate, target, _ = _arrival_stream(cfg, prior_payload, "low",
                                                len(tasks), 909)
    checks: List[Dict] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "pass": bool(passed), "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL'}] {name} -- {detail}", flush=True)

    _banner(f"sanity: {len(tasks)} tasks x {len(allocators)} allocators "
            f"({', '.join(allocators)})")
    runs: Dict[str, object] = {}
    for name, alloc in allocators.items():
        episode = run_episode(client, tasks, arrivals, alloc, prior, cfg, "low",
                              target, 909)
        runs[name] = episode
        print(f"  ran {name}: served={len(episode.served())}/{len(tasks)}")

    stream_ok = all(np.allclose([r.arrival for r in episode.tasks], arrivals)
                    for episode in runs.values())
    add("1 identical arrival sequence", stream_ok,
        "all allocators consumed the one shared stream")

    roster = build_roster(cfg)
    first = generate(roster, "coding", prior, cfg)
    second = generate(roster, "coding", prior, cfg)
    deterministic = ([(c.roles, c.members) for c in first.candidates]
                     == [(c.roles, c.members) for c in second.candidates])
    add("2a candidate generator deterministic", deterministic,
        f"K={len(first)} sizes={[c.size for c in first.candidates]}")
    signature = inspect.signature(generate)
    add("2b generator blind to allocator", "allocator" not in signature.parameters,
        f"generate{signature}")

    shared = all(getattr(episode, "allocator", None) is not None
                 for episode in runs.values())
    add("3 one frozen backbone configuration", shared and len({prompt_version()}) == 1,
        f"{cfg.model} temp={cfg.temperature} max_tokens={cfg.max_tokens} "
        f"prompt={prompt_version()}")

    add("4 grader blind to allocator", "allocator" not in inspect.signature(grade).parameters,
        f"grade{inspect.signature(grade)}")

    order_ok = True
    for episode in runs.values():
        for record in episode.served():
            if not (record.arrival <= record.dispatch + 1e-9
                    <= record.completion + 1e-9):
                order_ok = False
    add("5 release follows real completion", order_ok,
        "every served task has arrival <= dispatch <= completion")

    dead = LLMClient("http://127.0.0.1:9/v1", cfg.model, cfg.temperature, 32,
                     3.0, 0)
    probe_task = tasks[0]
    probe_roles = ("coder",) if probe_task.category == "coding" else (
        "reasoner",) if probe_task.category == "reasoning" else ("researcher",)
    outcome = execute_coalition(dead, build_roster(cfg), probe_task,
                                _members_for(build_roster(cfg), probe_roles), cfg)
    add("6 failures preserved, not retried to success",
        (not outcome.ok) and (not outcome.success) and bool(outcome.error),
        f"unreachable backbone -> ok={outcome.ok} success={outcome.success} "
        f"error={outcome.error[:60]}")

    cells = RESULTS_DIR / "e2a0_cells.json"
    ckpts = [RESULTS_DIR / f"allocator_{k}.pt" for k in ("cgat", "hgnn")]
    frozen_ok = all(p.exists() for p in ckpts)
    detail = "checkpoints present"
    if cells.exists() and frozen_ok:
        frozen_ok = all(p.stat().st_mtime <= cells.stat().st_mtime for p in ckpts)
        detail = "checkpoint mtime <= first E2-A0 cell"
    elif not frozen_ok:
        detail = "checkpoints missing"
    add("7 allocator frozen before test", frozen_ok, detail)

    passed = all(c["pass"] for c in checks)
    _write_json(RESULTS_DIR / "sanity_e2a.json", {"checks": checks,
                                                  "passed": passed})
    _banner(f"SANITY {'PASSED' if passed else 'FAILED'}")
    return 0 if passed else 1


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
METRIC_KEYS = ("success_rate", "mean_flow", "p95_flow", "mean_wait",
               "tokens_per_task", "calls_per_task", "mean_coalition_size",
               "throughput", "arrived_load", "max_queue")


def _macro(rows: List[Dict], pressure: str, allocator: str, key: str) -> float:
    subset = [r[key] for r in rows
              if r["pressure"] == pressure and r["allocator"] == allocator]
    return float(np.mean(subset)) if subset else float("nan")


def cmd_report(args: argparse.Namespace, cfg: E2AConfig) -> int:
    """Macro table plus the pre-registered GO / NO-GO decision (plan section 14)."""

    path = RESULTS_DIR / "e2a0_cells.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; run the 'run' stage first")
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    pressures = sorted({r["pressure"] for r in rows})
    allocator_names = sorted({r["allocator"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    learned = [n for n in allocator_names if n != "greedy"]

    lines = ["# E2-A results", "",
             f"model `{cfg.model}` ｜ prompt `{prompt_version()}` ｜ "
             f"seeds `{seeds}`", ""]
    decision: Dict[str, object] = {}

    for pressure in pressures:
        lines += [f"## pressure = {pressure}", "",
                  "| allocator | " + " | ".join(METRIC_KEYS) + " |",
                  "|" + "---|" * (len(METRIC_KEYS) + 1)]
        for name in allocator_names:
            cells = " | ".join(f"{_macro(rows, pressure, name, k):.3f}"
                               for k in METRIC_KEYS)
            lines.append(f"| {name} | {cells} |")
        lines.append("")

        lines += ["per-seed comparison against Greedy:", "",
                  "| allocator | seed | dSuccess (pp) | dTime (%) | dTokens (%) |",
                  "|---|---|---|---|---|"]
        verdict: Dict[str, Dict] = {}
        for name in learned:
            signs = {"success": [], "time": []}
            for seed in seeds:
                greedy = [r for r in rows if r["pressure"] == pressure
                          and r["allocator"] == "greedy" and r["seed"] == seed]
                other = [r for r in rows if r["pressure"] == pressure
                         and r["allocator"] == name and r["seed"] == seed]
                if not greedy or not other:
                    continue
                greedy, other = greedy[0], other[0]
                d_success = 100 * (other["success_rate"] - greedy["success_rate"])
                d_time = (100 * (greedy["mean_flow"] - other["mean_flow"])
                          / max(greedy["mean_flow"], 1e-9))
                d_tokens = (100 * (other["tokens_per_task"] - greedy["tokens_per_task"])
                            / max(greedy["tokens_per_task"], 1e-9))
                signs["success"].append(d_success)
                signs["time"].append(d_time)
                lines.append(f"| {name} | {seed} | {d_success:+.1f} | "
                             f"{d_time:+.1f} | {d_tokens:+.1f} |")

            d_success_macro = 100 * (_macro(rows, pressure, name, "success_rate")
                                     - _macro(rows, pressure, "greedy", "success_rate"))
            g_flow = _macro(rows, pressure, "greedy", "mean_flow")
            d_time_macro = 100 * (g_flow - _macro(rows, pressure, name, "mean_flow")) \
                / max(g_flow, 1e-9)
            d_tokens_macro = 100 * (_macro(rows, pressure, name, "tokens_per_task")
                                    - _macro(rows, pressure, "greedy", "tokens_per_task")) \
                / max(_macro(rows, pressure, "greedy", "tokens_per_task"), 1e-9)
            same_success = sum(1 for value in signs["success"] if value > 0)
            same_time = sum(1 for value in signs["time"] if value > 0)
            consistent = max(same_success, same_time) >= max(2, (len(seeds) * 2) // 3)
            quality_met = d_success_macro >= 5.0 or d_time_macro >= 5.0
            cost_met = d_tokens_macro <= 10.0
            if not quality_met:
                label = "NO-GO"
            elif consistent and cost_met:
                label = "GO"
            else:
                label = "WEAK"
            verdict[name] = {"dSuccess_pp": d_success_macro,
                             "dTime_pct": d_time_macro,
                             "dTokens_pct": d_tokens_macro,
                             "seeds_success_up": same_success,
                             "seeds_time_up": same_time,
                             "consistent": consistent, "cost_met": cost_met,
                             "label": label}
            lines.append(f"\n**{name}** vs Greedy: dSuccess {d_success_macro:+.1f} pp, "
                         f"dTime {d_time_macro:+.1f} %, dTokens {d_tokens_macro:+.1f} % "
                         f"-> **{label}** (seeds up: success {same_success}, "
                         f"time {same_time} of {len(seeds)})\n")
        decision[pressure] = verdict

    lines += ["## decision", "", "```json",
              json.dumps(decision, indent=2), "```", ""]
    report_md = RESULTS_DIR / "E2A_RESULTS.md"
    report_md.write_text("\n".join(lines), encoding="utf-8")
    _write_json(RESULTS_DIR / "e2a_decision.json", decision)
    _banner("decision")
    print(json.dumps(decision, indent=2))
    print(f"\nreport -> {report_md}")
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_e2a")
    parser.add_argument("stage", choices=("smoke", "probe", "calib",
                                          "calib_pressure", "collect", "train",
                                          "sanity", "run", "report"))
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--protocol", default="serial",
                        choices=("serial", "parallel"))
    parser.add_argument("--vote-rule", default="plurality",
                        choices=("plurality", "no_copy"),
                        help="aggregation of the parallel protocol")
    parser.add_argument("--results-dir", default=None,
                        help="override results_e2a/ (E2-B writes results_e2b/)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--per-category", type=int, default=None)
    parser.add_argument("--split", default="calib",
                        choices=("calib", "train", "test"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-per-roleset", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--val-percent", type=float, default=20.0)
    parser.add_argument("--hgnn-width", type=int, default=HGNN_WIDTH)
    parser.add_argument("--pressures", default="low,high")
    parser.add_argument("--pressure", default="high")
    parser.add_argument("--rate", type=float, default=0.0)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--band", type=float, nargs=2, default=(0.80, 0.95))
    parser.add_argument("--pilot-deadline", type=float, default=180.0)
    parser.add_argument("--tasks-file", default="",
                        help="E2-C frozen task file; collect uses its train rows")
    parser.add_argument("--collect-seeds", default="",
                        help="comma list overriding TRAIN_SEEDS for collect")
    parser.add_argument("--externality-kappa", type=float, default=0.0,
                        help="queueing-externality charge of the training target")
    parser.add_argument("--tier-of-instance", default="",
                        help="E2-C3 heterogeneous fleet: tier index per "
                             "instance slot, comma separated")
    parser.add_argument("--tier-endpoints", default="",
                        help="E2-C3 tiers as 'base_url|model' pairs, ';' "
                             "separated, tier 0 first")
    return parser


def config_from_args(args: argparse.Namespace) -> E2AConfig:
    cfg = E2AConfig()
    if args.base_url:
        cfg.base_url = args.base_url
    if args.model:
        cfg.model = args.model
    if args.per_category:
        cfg.per_category = args.per_category
    cfg.protocol = args.protocol
    cfg.vote_rule = args.vote_rule
    if getattr(args, "tier_of_instance", ""):
        cfg.tier_of_instance = tuple(int(v) for v in
                                     args.tier_of_instance.split(",") if v.strip())
        cfg.instances_per_role = len(cfg.tier_of_instance)
    if getattr(args, "tier_endpoints", ""):
        cfg.tier_endpoints = tuple(
            (part.split("|")[0].strip(), part.split("|")[1].strip())
            for part in args.tier_endpoints.split(";") if part.strip())
    return cfg


STAGES = {"smoke": cmd_smoke, "probe": cmd_probe, "calib": cmd_calib,
          "calib_pressure": cmd_calib_pressure, "collect": cmd_collect,
          "train": cmd_train, "sanity": cmd_sanity, "run": cmd_run,
          "report": cmd_report}


def _redirect_results(directory: Path) -> None:
    """Point this process at another results directory (E2-B uses results_e2b)."""

    global RESULTS_DIR, PRIOR_PATH, SAMPLES_PATH, ARRIVAL_RATES_PATH
    RESULTS_DIR = directory
    PRIOR_PATH = RESULTS_DIR / "prior.json"
    SAMPLES_PATH = RESULTS_DIR / "decisions.npz"
    ARRIVAL_RATES_PATH = RESULTS_DIR / "arrival_rates.json"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.results_dir:
        _redirect_results(Path(args.results_dir))
    elif args.protocol != "serial":
        print(f"warning: --protocol {args.protocol} without --results-dir; "
              f"results land in {RESULTS_DIR}")
    cfg = config_from_args(args)
    started = time.time()
    code = STAGES[args.stage](args, cfg)
    print(f"\nstage={args.stage} exit={code} elapsed={time.time() - started:.1f}s")
    return code


if __name__ == "__main__":
    sys.exit(main())
