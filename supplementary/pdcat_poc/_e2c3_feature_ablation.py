"""Supplementary audit (6): feature-block and model-class ablation, offline.

Retrains the learned allocators on the logged e2c3 decision states with the
exact split protocol of `_e2c_train_hgnn.py` / `cmd_train` (CRC32(task_id) %
100 < 20 -> 224 val / 608 train decisions) and evaluates them with the same
offline metric code:

  * val MSE (the training objective; lower is better)
  * decision agreement with the logged choice
  * team rate on binding vs normal decisions
  * myopic-cost regret: cost of the picked candidate minus the cheapest
    candidate (candidate dim 14 = myopic cost / 100)

Variants: hgnn baseline + one-block-removed hgnn (partitioned flag / pressure
/ candidate prior / candidate composition / myopic cost), plus mlp and cgat
baselines for the model-class view.  The shipped checkpoints are evaluated
with the same code for reference.  No LLM calls; CPU only.

Outputs: results_e2c3/ablation/*.pt +
         results_e2c3/ablation/ablation_reports.json +
         results_e2r/ablation_readout.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

# Local CPU box has no pyarrow; the allocator import chain only needs it for
# parquet task loading, which this ablation never calls.  Stub it out if absent.
try:
    import pyarrow  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _pa = types.ModuleType("pyarrow")
    _pa.__version__ = "0.0.0"
    _pa.parquet = types.ModuleType("pyarrow.parquet")
    sys.modules["pyarrow"] = _pa
    sys.modules["pyarrow.parquet"] = _pa.parquet

from pdcat.e2a.allocators import (build_model, forward_scores, load_samples,
                                  train_allocator, _to_tensors)

torch.set_num_threads(8)

VARIANTS = [
    ("hgnn", "baseline", []),
    ("hgnn", "no_partitioned_flag", [("node", (slice(None), 0, 10))]),
    ("hgnn", "no_pressure",
     [("node", (slice(None), slice(None), slice(15, 18))),
      ("cand", (slice(None), slice(None), slice(15, 18)))]),
    ("hgnn", "no_cand_prior",
     [("cand", (slice(None), slice(None), slice(11, 14)))]),
    ("hgnn", "no_cand_composition",
     [("cand", (slice(None), slice(None), slice(0, 7)))]),
    ("hgnn", "no_myopic_cost",
     [("cand", (slice(None), slice(None), slice(14, 15)))]),
    ("mlp", "baseline", []),
    ("cgat", "baseline", []),
]

SHIPPED = [
    ("hgnn", "results_e2c3/allocator_hgnn.pt"),
    ("hgnn", "results_e2c3/diag_hgnn_k0.pt"),
    ("cgat", "results_e2c3/allocator_cgat.pt"),
    ("mlp", "results_e2c3/allocator_mlp.pt"),
]


def zero_blocks(data, blocks):
    out = {k: np.array(v, copy=True) for k, v in data.items()}
    for key, sl in blocks:
        out[key][sl] = 0.0
    return out


def decision_metrics(model, kind, data, isbind):
    tensors = _to_tensors(data, "cpu")
    with torch.no_grad():
        scores = forward_scores(model, kind, tensors).numpy()
    n_cand = data["n_cand"].astype(int)
    cand = data["cand"]
    chosen = data["chosen"].astype(int)
    for i in range(len(scores)):
        scores[i, n_cand[i]:] = np.inf
    picks = scores.argmin(axis=1)
    size = np.rint(cand[np.arange(len(picks)), picks, 0] * 4)
    team = size >= 2
    costs = cand[:, :, 14].copy()
    costs[np.arange(costs.shape[1])[None, :] >= n_cand[:, None]] = np.inf
    regret = (cand[np.arange(len(picks)), picks, 14] - costs.min(axis=1)) * 100.0
    return {
        "agree": float((picks == chosen).mean()),
        "team_bind": float(team[isbind].mean()) if isbind.any() else 0.0,
        "team_norm": float(team[~isbind].mean()) if (~isbind).any() else 0.0,
        "regret": float(regret.mean()),
        "n": int(len(picks)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(prog="_e2c3_feature_ablation")
    parser.add_argument("--samples", default="results_e2c3/decisions.npz")
    parser.add_argument("--outdir", default="results_e2c3/ablation")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--val-percent", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hgnn-width", type=int, default=2)
    args = parser.parse_args()

    data = load_samples(Path(args.samples))
    task_ids = np.asarray(data["task_id"])
    folded = {name: (zlib.crc32(name.encode("utf-8")) % 100)
              for name in sorted(set(task_ids.tolist()))}
    is_val = np.array([folded[t] < args.val_percent for t in task_ids.tolist()])
    base_train = {k: v[~is_val] for k, v in data.items()
                  if v.shape[:1] == is_val.shape}
    base_val = {k: v[is_val] for k, v in data.items()
                if v.shape[:1] == is_val.shape}
    print(f"split: train {int((~is_val).sum())} / val {int(is_val.sum())}")

    raw_tasks = json.loads((Path("results_e2c") / "e2c_tasks.json")
                           .read_text(encoding="utf-8"))
    task_list = raw_tasks["tasks"] if isinstance(raw_tasks, dict) else raw_tasks
    bmap = {t["task_id"]: bool(t.get("binding")) for t in task_list}
    isbind_all = np.array([bmap.get(str(t), False) for t in task_ids])
    isbind_val = isbind_all[is_val]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out = []
    reports = []

    def emit(text=""):
        out.append(text)
        print(text)

    emit("E2-C3 supplementary audit 6: feature-block / model-class ablation")
    emit(f"epochs={args.epochs} seed={args.seed} hgnn_width={args.hgnn_width} "
         f"val=CRC32<{args.val_percent:g} ({int(is_val.sum())} decisions)")
    emit("")
    emit(f"  {'variant':<26} {'val_mse':>8} {'agree_val':>9} {'agree_all':>9} "
         f"{'teamB':>6} {'teamN':>6} {'regret_val':>10} {'sec':>5}")

    for kind, name, blocks in VARIANTS:
        train = zero_blocks(base_train, blocks)
        val = zero_blocks(base_val, blocks)
        t0 = time.time()
        model, report = train_allocator(
            kind, train, val, device="cpu", epochs=args.epochs, seed=args.seed,
            verbose=False, hgnn_width=args.hgnn_width, externality_kappa=0.0)
        secs = time.time() - t0
        torch.save({"kind": kind, "width": args.hgnn_width, "kappa": 0.0,
                    "report": asdict(report), "state_dict": model.state_dict()},
                   outdir / f"{kind}_{name}.pt")
        mv = decision_metrics(model, kind, val, isbind_val)
        ma = decision_metrics(model, kind,
                              {k: v for k, v in data.items()
                               if v.shape[:1] == is_val.shape},
                              isbind_all)
        row = {"kind": kind, "variant": name, "val_mse": report.val_mse,
               "agree_val": mv["agree"], "agree_all": ma["agree"],
               "teamB": ma["team_bind"], "teamN": ma["team_norm"],
               "regret_val": mv["regret"], "seconds": secs}
        reports.append(row)
        emit(f"  {kind+':'+name:<26} {report.val_mse:8.4f} "
             f"{mv['agree']*100:8.1f}% {ma['agree']*100:8.1f}% "
             f"{ma['team_bind']*100:5.0f}% {ma['team_norm']*100:5.0f}% "
             f"{mv['regret']:10.1f} {secs:5.0f}")

    emit("")
    emit("  shipped checkpoints re-evaluated with the same code (reference):")
    for kind, path in SHIPPED:
        if not Path(path).exists():
            continue
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(kind, hgnn_width=int(payload.get("width", 1) or 1))
        model.load_state_dict(payload["state_dict"])
        model.eval()
        mv = decision_metrics(model, kind, base_val, isbind_val)
        ma = decision_metrics(model, kind,
                              {k: v for k, v in data.items()
                               if v.shape[:1] == is_val.shape},
                              isbind_all)
        emit(f"  {kind+':'+Path(path).name:<26} "
             f"{payload.get('report', {}).get('val_mse', float('nan')):8.4f} "
             f"{mv['agree']*100:8.1f}% {ma['agree']*100:8.1f}% "
             f"{ma['team_bind']*100:5.0f}% {ma['team_norm']*100:5.0f}% "
             f"{mv['regret']:10.1f}     -")

    (outdir / "ablation_reports.json").write_text(
        json.dumps({"epochs": args.epochs, "seed": args.seed,
                    "rows": reports}, indent=1), encoding="utf-8")
    text = "\n".join(out) + "\n"
    Path("results_e2r").mkdir(exist_ok=True)
    Path("results_e2r/ablation_readout.txt").write_text(text, encoding="utf-8")
    print("wrote results_e2r/ablation_readout.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
