"""Real, objectively gradable pilot tasks (plan section 5).

Three public sources, one per category, downloaded once into ``data_dir``:

* ``reasoning``  - GSM8K test questions, gold is the number after ``####``.
* ``coding``     - HumanEval problems, graded by the official unit tests.
* ``synthesis``  - HotpotQA distractor questions with the ten supplied
  paragraphs, graded against the gold answer.

The train / calib / test splits are cut from a single frozen permutation, so a
task can never appear in two splits and the allocator never sees test tasks
during training (plan section 9).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pyarrow.parquet as pq

from .config import CATEGORIES, PARTITION_SEED, E2AConfig

_FILES: Dict[str, str] = {
    "reasoning": "gsm8k_test.parquet",
    "coding": "humaneval_test.parquet",
    "synthesis": "hotpotqa_val.parquet",
}


@dataclass
class E2ATask:
    """One pilot task plus everything the grader needs."""

    task_id: str
    category: str
    prompt: str
    gold: str
    payload: Dict[str, object] = field(default_factory=dict)
    source: str = ""
    difficulty: str = ""


def _split_seed(category: str) -> int:
    digest = hashlib.sha256(f"{PARTITION_SEED}:{category}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _load_reasoning(directory: str) -> List[E2ATask]:
    table = pq.read_table(f"{directory}/raw/{_FILES['reasoning']}")
    questions = table.column("question").to_pylist()
    answers = table.column("answer").to_pylist()
    tasks: List[E2ATask] = []
    for i, (question, answer) in enumerate(zip(questions, answers)):
        gold = answer.split("####")[-1].strip() if "####" in answer else answer.strip()
        tasks.append(E2ATask(
            task_id=f"gsm8k-{i}", category="reasoning",
            prompt=question.strip(), gold=gold,
            payload={"reference_solution": answer.strip()},
            source="openai/gsm8k", difficulty="test"))
    return tasks


def _load_coding(directory: str) -> List[E2ATask]:
    table = pq.read_table(f"{directory}/raw/{_FILES['coding']}")
    ids = table.column("task_id").to_pylist()
    prompts = table.column("prompt").to_pylist()
    tests = table.column("test").to_pylist()
    entry = table.column("entry_point").to_pylist()
    solutions = table.column("canonical_solution").to_pylist()
    tasks: List[E2ATask] = []
    for i in range(table.num_rows):
        tasks.append(E2ATask(
            task_id=f"humaneval-{i}", category="coding",
            prompt=prompts[i].rstrip(), gold=solutions[i],
            payload={"test": tests[i], "entry_point": entry[i],
                     "source_id": ids[i]},
            source="openai/openai_humaneval", difficulty="test"))
    return tasks


def _render_documents(context: Dict[str, Sequence]) -> str:
    titles = context["title"]
    sentences = context["sentences"]
    blocks: List[str] = []
    for i, (title, sents) in enumerate(zip(titles, sentences), start=1):
        body = " ".join(str(s).strip() for s in sents)
        blocks.append(f"[{i}] {title}\n{body}")
    return "\n\n".join(blocks)


def _load_synthesis(directory: str) -> List[E2ATask]:
    table = pq.read_table(f"{directory}/raw/{_FILES['synthesis']}")
    rows = table.to_pylist()
    tasks: List[E2ATask] = []
    for i, row in enumerate(rows):
        documents = _render_documents(row["context"])
        prompt = (f"REFERENCE DOCUMENTS\n{documents}\n\n"
                  f"QUESTION\n{row['question'].strip()}")
        facts = row.get("supporting_facts") or {}
        tasks.append(E2ATask(
            task_id=f"hotpotqa-{i}", category="synthesis",
            prompt=prompt, gold=str(row["answer"]).strip(),
            payload={"question": row["question"].strip(),
                     "supporting_titles": list(facts.get("title", [])),
                     "supporting_sent_ids": list(facts.get("sent_id", [])),
                     "source_id": row["id"], "qtype": row.get("type", "")},
            source="hotpotqa/hotpot_qa", difficulty=str(row.get("level", ""))))
    return tasks


_LOADERS = {"reasoning": _load_reasoning, "coding": _load_coding,
            "synthesis": _load_synthesis}


def load_category(cfg: E2AConfig, category: str) -> List[E2ATask]:
    return _LOADERS[category](cfg.data_dir)


def load_e2c_tasks(path: str | Path) -> List[E2ATask]:
    """Load a frozen E2-C task file (mixed normal / evidence-partitioned).

    The file is built once by ``_e2c_make_tasks.py`` on the builder split and
    never regenerated at run time. Binding rows carry ``payload["doc_views"]``
    (one rendered view per role) and are flagged ``partitioned``; normal rows
    behave exactly like the ordinary reasoning tasks.
    """

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks: List[E2ATask] = []
    for row in payload["tasks"]:
        task_payload = dict(row.get("payload") or {})
        task_payload.setdefault("split", str(row.get("split", "")))
        task_payload.setdefault("binding", bool(row.get("binding", False)))
        tasks.append(E2ATask(
            task_id=str(row["task_id"]), category=str(row.get("category", "reasoning")),
            prompt=str(row["prompt"]), gold=str(row["gold"]),
            payload=task_payload, source=str(row.get("source", "")),
            difficulty="e2c"))
    return tasks


def _partition(tasks: List[E2ATask], category: str, cfg: E2AConfig
               ) -> Dict[str, List[E2ATask]]:
    import random

    order = list(range(len(tasks)))
    random.Random(_split_seed(category)).shuffle(order)
    n_train = cfg.n_train_tasks // len(CATEGORIES)
    n_calib = cfg.n_calib_tasks // len(CATEGORIES)
    test_cut = cfg.per_category
    train_cut = test_cut + n_train
    calib_cut = train_cut + n_calib
    if calib_cut > len(order):
        raise ValueError(f"{category}: needs {calib_cut} tasks, has {len(order)}")
    pick = lambda lo, hi: [tasks[i] for i in order[lo:hi]]      # noqa: E731
    return {"test": pick(0, test_cut), "train": pick(test_cut, train_cut),
            "calib": pick(train_cut, calib_cut)}


def load_tasks(cfg: E2AConfig, split: str) -> List[E2ATask]:
    """The tasks of one split, ordered by category then by source index."""

    if split not in ("test", "train", "calib"):
        raise ValueError(f"unknown split: {split}")
    out: List[E2ATask] = []
    for category in CATEGORIES:
        parts = _partition(load_category(cfg, category), category, cfg)
        out.extend(parts[split])
    return out


def task_set_hash(tasks: Sequence[E2ATask]) -> str:
    """Hash of the exact task set, so a run can be tied to its inputs."""

    digest = hashlib.sha256()
    for task in tasks:
        digest.update(task.task_id.encode("utf-8"))
        digest.update(task.prompt.encode("utf-8"))
    return digest.hexdigest()[:16]
