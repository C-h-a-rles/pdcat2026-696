"""E2-C3: coalition ranking in a heterogeneous backbone fleet.

The same paired protocol as ``_e2c_run``: every arm of a cell sees the same
task order and the same arrival stream; only the allocator changes. The
candidate generator offers, for the singleton and the pair, a strongest-tier
bind and a weakest-tier bind, so the allocator decides *how much fleet quality
to spend* on each task on top of whether to team at all.

Arms: ``singleE`` / ``singleJ`` (single reasoner, expert / frugal bind),
``greedy`` (myopic), learned ``cgat`` / ``hgnn`` / ``mlp``, ``oracle`` (pair on
partitioned tasks with the expert bind, singleton otherwise) and the static
rule grid ``r{team_cap}x{tier_cap}`` (team on partitioned tasks while the
pending queue is at most team_cap; expert bind while it is at most tier_cap,
the weakest free bind otherwise; ``inf`` for no cap).

E2-R extensions (2026-10-07): ``naturalSingle`` (identical to ``singleE``) and
``naturalTeam`` (the exact ``("planner", "reasoner")`` serial pair on every
task, expert-tier bind) implement the natural-workload collaboration
experiment on the unfiltered GSM8K batch.

Writes results_e2c3/<tag>_cells.json and <tag>_tasks.json.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence

from pdcat.e2a.allocators import GreedyAllocator, LearnedAllocator
from pdcat.e2a.candidates import PriorTable
from pdcat.e2a.config import E2AConfig, EXEC_SEEDS
from pdcat.e2a.episode import episode_metrics, run_episode
from pdcat.e2a.run_e2a import (_arrival_stream, _load_prior, _ordered,
                               _redirect_results, make_client)
from pdcat.e2a.tasks import load_e2c_tasks

TIER_OF_INSTANCE = (0, 1, 2)
TIER_ENDPOINTS = (
    ("http://127.0.0.1:8000/v1", "qwen2.5-14b-instruct-awq"),
    ("http://127.0.0.1:8001/v1", "qwen2.5-3b-instruct-awq"),
    ("http://127.0.0.1:8002/v1", "qwen2.5-1.5b-instruct-awq"),
)

PRINT_KEYS = ("success_rate", "mean_flow", "p95_flow", "mean_wait",
              "tokens_per_task", "calls_per_task", "mean_coalition_size",
              "arrived_load", "max_queue", "elapsed")
FAIL, TOKW = 60.0, 1.0 / 400.0


def _cap(text: str) -> float:
    return float("inf") if text == "inf" else float(int(text))


def _fmt(cap: float) -> str:
    return "inf" if cap == float("inf") else str(int(cap))


class FleetRule:
    """Static two-knob rule over the tier-variant candidate set.

    ``team_cap``: team (planner + reasoner) on evidence-partitioned tasks while
    the pending queue is at most this value; singleton otherwise.
    ``tier_cap``: prefer the strongest tier bind while the queue is at most
    this value, the weakest free bind otherwise.
    """

    def __init__(self, team_cap: float, tier_cap: float, name: str = ""):
        self.team_cap = float(team_cap)
        self.tier_cap = float(tier_cap)
        self.name = name or f"r{_fmt(self.team_cap)}x{_fmt(self.tier_cap)}"

    def choose(self, roster, candidate_set, prior, pressure, cfg):
        if len(candidate_set) == 0:
            return None
        queue = float(pressure[0]) * 10.0
        partitioned = bool(candidate_set.task_flags.get("partitioned"))
        want = (("planner", "reasoner")
                if partitioned and queue <= self.team_cap else ("reasoner",))
        prefer_expert = queue <= self.tier_cap
        best, best_key = 0, None
        for index, candidate in enumerate(candidate_set.candidates):
            roles = tuple(candidate.roles)
            if roles == want:
                roles_pen = 0
            elif set(want) <= set(roles):
                roles_pen = 1
            else:
                roles_pen = 2
            mean_tier = (sum(roster[m].tier for m in candidate.members)
                         / max(len(candidate.members), 1))
            tier_term = mean_tier if prefer_expert else -mean_tier
            key = (roles_pen, round(tier_term, 6), index)
            if best_key is None or key < best_key:
                best, best_key = index, key
        return best


class NaturalTeamRule:
    """Always the exact two-agent serial team (planner -> reasoner).

    Natural-workload collaboration experiment (E2-R, 2026-10-07): no task of
    the unfiltered batch carries the evidence-partition flag, so the frozen
    ``FleetRule`` never emits a team. This rule forces the exact
    ``("planner", "reasoner")`` shape with the strongest-tier bind and waits
    (returns ``None``) while that pair cannot be formed, so every dispatched
    task of the arm runs the same two-agent serial protocol and holds two
    coalition slots until the reasoner returns. Everything else -- candidate
    space, protocol, budgets, graders, objective -- is the frozen E2-C3
    machinery.
    """

    def __init__(self, name: str = "naturalTeam"):
        self.name = name

    def choose(self, roster, candidate_set, prior, pressure, cfg):
        best, best_key = None, None
        for index, candidate in enumerate(candidate_set.candidates):
            if tuple(candidate.roles) != ("planner", "reasoner"):
                continue
            mean_tier = (sum(roster[m].tier for m in candidate.members)
                         / max(len(candidate.members), 1))
            key = (round(mean_tier, 6), index)
            if best_key is None or key < best_key:
                best, best_key = index, key
        return best


def build_allocators(arms: Sequence[str], source: Path, n_slots: int, device: str,
                     hgnn_ckpt: str = "allocator_hgnn.pt",
                     cgat_ckpt: str = "allocator_cgat.pt",
                     mlp_ckpt: str = "allocator_mlp.pt") -> Dict[str, object]:
    out: Dict[str, object] = {}
    for arm in arms:
        if arm == "singleE":
            out[arm] = FleetRule(0.0, float("inf"), "singleE")
        elif arm == "naturalSingle":
            out[arm] = FleetRule(0.0, float("inf"), "naturalSingle")
        elif arm == "naturalTeam":
            out[arm] = NaturalTeamRule("naturalTeam")
        elif arm == "singleJ":
            out[arm] = FleetRule(0.0, 0.0, "singleJ")
        elif arm == "oracle":
            out[arm] = FleetRule(float("inf"), float("inf"), "oracle")
        elif arm == "greedy":
            out[arm] = GreedyAllocator()
        elif arm.startswith("r") and "x" in arm[1:]:
            team_cap, tier_cap = arm[1:].split("x", 1)
            alloc = FleetRule(_cap(team_cap), _cap(tier_cap), arm)
            out[arm] = alloc
        elif arm in ("cgat", "hgnn", "mlp"):
            default = {"cgat": cgat_ckpt, "hgnn": hgnn_ckpt, "mlp": mlp_ckpt}[arm]
            path = Path(default)
            if "/" not in default:
                path = source / default
            alloc = LearnedAllocator.load(arm, path, n_slots, device)
            alloc.name = arm
            out[arm] = alloc
        else:
            raise SystemExit(f"unknown arm: {arm}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="_e2c3_run")
    parser.add_argument("--results-dir", default="results_e2c3")
    parser.add_argument("--source-dir", default="results_e2c3")
    parser.add_argument("--tasks", default="results_e2c/e2c_tasks.json")
    parser.add_argument("--split", default="test", choices=("test", "train"))
    parser.add_argument("--seeds", default="")
    parser.add_argument("--arms", default="singleE,singleJ,greedy,cgat,hgnn")
    parser.add_argument("--pressure", default="high")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--hgnn-ckpt", default="allocator_hgnn.pt")
    parser.add_argument("--cgat-ckpt", default="allocator_cgat.pt")
    parser.add_argument("--mlp-ckpt", default="allocator_mlp.pt")
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tier-of-instance", default="")
    parser.add_argument("--tier-endpoints", default="")
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir)
    _redirect_results(results_dir)
    cfg = E2AConfig()
    cfg.tier_of_instance = TIER_OF_INSTANCE
    cfg.tier_endpoints = TIER_ENDPOINTS
    if args.tier_of_instance:
        cfg.tier_of_instance = tuple(
            int(v) for v in args.tier_of_instance.split(",") if v.strip())
        cfg.instances_per_role = len(cfg.tier_of_instance)
    if args.tier_endpoints:
        cfg.tier_endpoints = tuple(
            (part.split("|")[0].strip(), part.split("|")[1].strip())
            for part in args.tier_endpoints.split(";") if part.strip())
    prior_payload = _load_prior()
    prior = PriorTable.from_json(prior_payload)
    client = make_client(cfg)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    allocators = build_allocators(arms, Path(args.source_dir), cfg.n_agents(),
                                  args.device, args.hgnn_ckpt, args.cgat_ckpt,
                                  args.mlp_ckpt)

    tasks = [t for t in load_e2c_tasks(args.tasks)
             if t.payload.get("split") == args.split]
    if args.limit:
        tasks = tasks[:args.limit]
    n_binding = sum(1 for t in tasks if t.payload.get("binding"))
    default_seeds = list(EXEC_SEEDS) if args.split == "test" else [7, 8]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or default_seeds
    tag = args.tag or ("e2c3_sweep" if args.split == "train" else "e2c3_gate")

    rows: List[Dict] = []
    task_rows: List[Dict] = []
    for seed in seeds:
        ordered = _ordered(tasks, seed)
        arrivals, rate, target, demand = _arrival_stream(
            cfg, prior_payload, args.pressure, len(ordered), seed)
        for name, alloc in allocators.items():
            print(f"\n==== {tag} {name} seed={seed} rate={rate:.4f} "
                  f"tasks={len(ordered)} (binding={n_binding}) ====", flush=True)
            started = time.time()
            episode = run_episode(client, ordered, arrivals, alloc, prior, cfg,
                                  args.pressure, target, seed)
            metrics = episode_metrics(episode)
            metrics.update({
                "pressure": args.pressure, "allocator": name, "seed": seed,
                "phase": tag, "split": args.split, "arrival_rate": rate,
                "mean_demand": demand, "elapsed": time.time() - started,
                "n_binding": n_binding,
                "objective": (FAIL * (1.0 - metrics["success_rate"])
                              + metrics["mean_flow"]
                              + TOKW * metrics["tokens_per_task"]),
            })
            rows.append(metrics)
            print("  " + "  ".join(f"{k}={metrics[k]:.3f}"
                                   for k in PRINT_KEYS + ("objective",)), flush=True)
            for record in episode.tasks:
                entry = asdict(record)
                entry.update({"pressure": args.pressure, "allocator": name,
                              "seed": seed})
                task_rows.append(entry)
            # Checkpoint after every cell: an interrupted sweep must not lose
            # the cells that already ran.
            results_dir.mkdir(parents=True, exist_ok=True)
            (results_dir / f"{tag}_cells.json").write_text(
                json.dumps({"rows": rows}, indent=2, ensure_ascii=False),
                encoding="utf-8")
            (results_dir / f"{tag}_tasks.json").write_text(
                json.dumps({"rows": task_rows}, indent=2, ensure_ascii=False),
                encoding="utf-8")

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{tag}_cells.json").write_text(
        json.dumps({"rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    (results_dir / f"{tag}_tasks.json").write_text(
        json.dumps({"rows": task_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    print(f"\n==== macro ({tag}, mean over {len(seeds)} seeds) ====")
    for name in allocators:
        sub = [r for r in rows if r["allocator"] == name]
        succ = sum(r["success_rate"] for r in sub) / len(sub)
        flow = sum(r["mean_flow"] for r in sub) / len(sub)
        tok = sum(r["tokens_per_task"] for r in sub) / len(sub)
        size = sum(r["mean_coalition_size"] for r in sub) / len(sub)
        load = sum(r["arrived_load"] for r in sub) / len(sub)
        obj = FAIL * (1.0 - succ) + flow + TOKW * tok
        print(f"  {name:10s} success={succ:.3f} flow={flow:6.2f} tok={tok:7.1f} "
              f"size={size:.2f} load={load:.3f} obj={obj:6.2f}")
    print(f"\nwrote {results_dir}/{tag}_cells.json ({len(rows)} cells), "
          f"{tag}_tasks.json ({len(task_rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
