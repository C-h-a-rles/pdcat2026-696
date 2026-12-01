"""Model-selection pilot on the training split (never on the test split).

E2-A0R left the HGNN behind Clique-GAT on completion time. Inspection of the
two encoders found them capacity-mismatched -- a GAT layer carries four
projections (q, k, v, out) where a hypergraph convolution carries one, so at
equal width the pairwise baseline held 33,152 encoder weights against 8,448 --
and the plan forbids choosing a fix by looking at measured cells ("model frozen
before the formal test").

This pilot therefore reruns the closed-loop protocol of `calib_pressure` on the
*train* tasks at the frozen arrival rate, with the arrival stream held identical
across variants so the comparison stays paired. It is a selection instrument,
not a result: whatever wins here is frozen and evaluated on the test split once.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from ..models.hgnn import HGNNCoalitionScorer
from .allocators import GreedyAllocator, LearnedAllocator, build_model
from .candidates import PriorTable
from .config import E2AConfig
from .episode import episode_metrics, run_episode
from .features import CAND_DIM, NODE_DIM
from .run_e2a import (RESULTS_DIR, _arrival_stream, _load_prior, _ordered,
                      make_client)
from .tasks import load_tasks

#: label, model kind, checkpoint file, encoder width. `allocator_hgnn_64.pt` is
#: the frozen E2-A0 checkpoint, kept so the pilot can price capacity alone.
VARIANTS: Tuple[Tuple[str, str, str, int], ...] = (
    ("cgat", "cgat", "allocator_cgat.pt", 64),
    ("hgnn64", "hgnn", "allocator_hgnn.pt", 64),
    ("hgnn128", "hgnn", "allocator_hgnn_w128.pt", 128),
)

METRIC_KEYS = ("success_rate", "mean_flow", "p95_flow", "mean_wait",
               "tokens_per_task", "calls_per_task", "arrived_load", "max_queue")


def _build(kind: str, width: int, device: str):
    if kind == "hgnn":
        return HGNNCoalitionScorer(NODE_DIM, CAND_DIM, width, 2, 4, 2, 0.0)
    return build_model(kind)


def load_variants(device: str, n_slots: int) -> Dict[str, LearnedAllocator]:
    """Load every variant whose checkpoint exists, keyed by display label."""

    out: Dict[str, LearnedAllocator] = {}
    for label, kind, filename, width in VARIANTS:
        path = RESULTS_DIR / filename
        if not path.exists():
            print(f"  note: {filename} missing, skipping {label}")
            continue
        model = _build(kind, width, device)
        payload = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        allocator = LearnedAllocator(model, kind, n_slots, device)
        allocator.name = label
        out[label] = allocator
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tune_pilot")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seeds", default="7")
    parser.add_argument("--pressure", default="high")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    if args.split == "test":
        raise SystemExit("the pilot must not touch the test split")

    cfg = E2AConfig()
    prior_payload = _load_prior()
    prior = PriorTable.from_json(prior_payload)
    tasks = load_tasks(cfg, args.split)
    if args.limit:
        tasks = tasks[:args.limit]
    client = make_client(cfg)

    allocators: Dict[str, object] = {"greedy": GreedyAllocator()}
    allocators.update(load_variants(args.device, cfg.n_agents()))

    rows: List[Dict[str, float]] = []
    for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
        ordered = _ordered(tasks, seed)
        arrivals, rate, target, _ = _arrival_stream(cfg, prior_payload,
                                                    args.pressure, len(ordered),
                                                    seed)
        print(f"\nseed={seed}  rate={rate:.4f}/s  tasks={len(ordered)}", flush=True)
        for label, allocator in allocators.items():
            started = time.time()
            episode = run_episode(client, ordered, arrivals, allocator, prior,
                                  cfg, args.pressure, target, seed)
            metrics = episode_metrics(episode)
            row = {"seed": float(seed), "variant": label, "arrival_rate": rate,
                   "elapsed": time.time() - started}
            row.update({key: float(metrics[key]) for key in METRIC_KEYS})
            rows.append(row)
            print(f"  {label:8s} success={row['success_rate']:.3f} "
                  f"flow={row['mean_flow']:6.2f} p95={row['p95_flow']:6.2f} "
                  f"tok={row['tokens_per_task']:7.1f} "
                  f"calls={row['calls_per_task']:.3f} "
                  f"load={row['arrived_load']:.3f} "
                  f"queue={row['max_queue']:5.0f} ({row['elapsed']:.0f}s)",
                  flush=True)

    out = RESULTS_DIR / "tune_pilot.json"
    out.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
