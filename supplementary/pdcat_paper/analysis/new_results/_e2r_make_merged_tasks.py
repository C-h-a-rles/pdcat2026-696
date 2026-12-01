"""E2-R key baseline: merged-evidence task file builder.

The frozen E2-C task file gives every role of an evidence-partitioned
(binding) row its own ``doc_views`` slice: the planner holds half A (plus the
coalition note that the scan validated) and every other role holds half B
only.  The single-agent arm of the gate therefore never sees the whole
problem, and the transcript is the only channel between roles.

This builder produces the *merged-evidence* variant used by the E2-R key
baseline: for every binding row, each role view becomes
``PROBLEM DATA\n<half A> <half B>`` -- the union of the two halves -- so a
single agent dispatched on the row receives the complete evidence in one
call.  Normal rows are copied unchanged.  Task ids, order, split/binding
flags and gold answers are untouched, so a run over this file replays the
identical task set, task order (same seed) and arrival streams as
``results_e2c3/e2c3b_gate_{high,low}``.

The halves are recomputed with the same deterministic splitter that built the
file and every stored view is verified against its recomputed value before it
is replaced; a mismatch is a hard error, never a silent rewrite.

Run (from pdcat_poc):  python _e2r_make_merged_tasks.py
Out:                   results_e2r/merged_e2c_tasks.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Sequence

from _e2c_halfsplit import NOTE, split_halves


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="_e2r_make_merged_tasks")
    parser.add_argument("--tasks", default="results_e2c/e2c_tasks.json")
    parser.add_argument("--out", default="results_e2r/merged_e2c_tasks.json")
    args = parser.parse_args(argv)

    source_path = Path(args.tasks)
    source_text = source_path.read_text(encoding="utf-8")
    payload = json.loads(source_text)
    rows = payload["tasks"]
    source_sha = hashlib.sha256(source_text.encode("utf-8")).hexdigest()

    n_merged = n_normal = 0
    for row in rows:
        views = (row.get("payload") or {}).get("doc_views")
        if not views:
            n_normal += 1
            continue
        half_a, half_b = split_halves(str(row["prompt"]))
        if not half_a or not half_b:
            raise SystemExit(f"{row['task_id']}: cannot-split on recompute")
        expected_planner = f"PROBLEM DATA\n{half_a}\n\n{NOTE}"
        expected_other = f"PROBLEM DATA\n{half_b}"
        if views.get("planner") != expected_planner:
            raise SystemExit(f"{row['task_id']}: planner view mismatch")
        for role, view in views.items():
            if role != "planner" and view != expected_other:
                raise SystemExit(f"{row['task_id']}: {role} view mismatch")
        merged = f"PROBLEM DATA\n{half_a} {half_b}"
        row["payload"]["doc_views"] = {role: merged for role in views}
        n_merged += 1

    out_payload = {
        "meta": payload.get("meta", {}),
        "merged_meta": {
            "built": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": str(source_path),
            "source_sha256": source_sha,
            "n_binding_rows_merged": n_merged,
            "n_normal_rows_unchanged": n_normal,
            "rule": ("binding rows: every role view becomes 'PROBLEM DATA\n"
                     "<half A> <half B>' (union of the two halves); normal "
                     "rows unchanged"),
        },
        "tasks": rows,
    }
    text = json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(f"wrote {out}: {n_merged} binding rows merged, {n_normal} normal "
          f"rows unchanged; source_sha={source_sha[:16]} "
          f"out_sha={digest[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
