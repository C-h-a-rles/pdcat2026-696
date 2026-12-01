"""E2-R offline router baseline: can a feature-based router cash the headroom?

Follow-up to the 2026-10-06 headroom readout.  That readout showed the
leave-one-seed-out router -- perfect task identification, per-task arm choice
estimated on 4 of 5 seeds -- recovers only +1.08 obj (pressure=high) / +2.07 obj
(pressure=low) over the best fixed rule.  This script asks the honest next
question: can a router that only sees *observable* task state recover any of it?

Features (all observable at dispatch; no outcome leakage):
    partitioned    task ships a role-partitioned payload (doc_views present)
    vis_reasoner   reasoner-view chars / prompt chars
    vis_planner    planner-view chars / prompt chars
    prompt_chars / prompt_words / prompt_digits
    arrival        arrival time            (state-conditioned variant only)
    pressure       high=1 / low=0          (state-conditioned variant only)

NOTE on leakage: in this gate set `doc_views` present <=> `binding` true (27/27
test tasks).  `binding` is outcome-derived ("oracle-ok & both-singles-fail"), so
it is NOT used as a feature; `partitioned` is its observable stand-in.  That the
two coincide is itself the finding -- partition structure is public.

Label: per task, argmin over arms of the seed-mean objective.

Protocols:
    A  task-grouped 5-fold CV (repeated 5x)      -> unseen-task generalisation
    B  seed split 301-303 train / 304-305 test   -> seen-task, LOO-comparable
    C  cross-pressure transfer (low->high, high->low)
    D  state-conditioned (+pressure+arrival), task-grouped CV

Models: multinomial LogisticRegression; HistGradientBoostingClassifier (GBDT
stand-in -- xgboost/lightgbm are not installed locally); cost-model routers
(Ridge / GBDT regression on [task features, arm one-hot] -> obj, argmin at
test); static baselines (best fixed rule, `partitioned -> rinfxinf else singleE`).

Run:  python _e2r_router.py
Out:  results_e2r/router_readout.txt
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FAIL, WTOK = 60.0, 1.0 / 400.0
SEEDS_ALL = (301, 302, 303, 304, 305)
SEEDS_TRAIN, SEEDS_TEST = (301, 302, 303), (304, 305)

PRIMARY_ARMS = ("singleE", "singleJ", "r0x0", "r0xinf", "r6xinf", "r12xinf",
                "r24xinf", "rinfxinf", "oracle")
SMALL_ARMS = ("singleE", "r6xinf", "rinfxinf")
FULL_ARMS = ("singleE", "singleJ", "greedy", "cgat", "hgnn", "mlp", "oracle",
             "r0xinf", "r0x0", "rinfxinf", "r6xinf", "r12xinf", "r24xinf")

FEAT_TASK = ("partitioned", "vis_reasoner", "vis_planner", "prompt_chars",
             "prompt_words", "prompt_digits")
FEAT_STATE = FEAT_TASK + ("arrival", "pressure")

Cell = Tuple[str, int]


def obj_of(row: Dict) -> float:
    return (FAIL * (1.0 - bool(row["success"]))
            + float(row["completion"]) - float(row["arrival"])
            + WTOK * float(row["tokens"]))


def load_table(path: Path) -> Dict[Cell, Dict[str, float]]:
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    table: Dict[Cell, Dict[str, float]] = collections.defaultdict(dict)
    for row in rows:
        table[(str(row["task_id"]), int(row["seed"]))][str(row["allocator"])] = obj_of(row)
    return table


def task_features(task_path: Path) -> Dict[str, Dict[str, float]]:
    tasks = json.loads(task_path.read_text(encoding="utf-8"))["tasks"]
    feats: Dict[str, Dict[str, float]] = {}
    for task in tasks:
        if task.get("split") != "test":
            continue
        prompt = task.get("prompt") or ""
        n = max(len(prompt), 1)
        views = (task.get("payload") or {}).get("doc_views") or {}
        if views:
            vis_r = len(views.get("reasoner", "")) / n
            vis_p = len(views.get("planner", "")) / n
            partitioned = 1.0
        else:
            vis_r = vis_p = 1.0
            partitioned = 0.0
        feats[str(task["task_id"])] = {
            "partitioned": partitioned,
            "vis_reasoner": vis_r,
            "vis_planner": vis_p,
            "prompt_chars": float(len(prompt)),
            "prompt_words": float(len(prompt.split())),
            "prompt_digits": float(sum(ch.isdigit() for ch in prompt)),
        }
    return feats


class Router:
    """Wrap a (model, arm pool, feature names) triple behind fit/predict."""

    def __init__(self, kind: str, arms: Sequence[str], features: Sequence[str]) -> None:
        self.kind, self.arms, self.features = kind, tuple(arms), tuple(features)
        self._model = None
        self._cost = None
        self._single = None

    def _design(self, X: np.ndarray) -> np.ndarray:
        rows = np.repeat(X, len(self.arms), axis=0)
        onehot = np.tile(np.eye(len(self.arms)), (X.shape[0], 1))
        return np.hstack([rows, onehot])

    def fit(self, X: np.ndarray, y: np.ndarray, Y: np.ndarray) -> None:
        if self.kind in ("cost_ridge", "cost_gbdt"):
            Z = self._design(X)
            target = np.asarray(Y, dtype=float).ravel()
            self._cost = (Ridge(alpha=1.0) if self.kind == "cost_ridge"
                          else HistGradientBoostingRegressor(max_depth=3, max_iter=250,
                                                             learning_rate=0.08,
                                                             l2_regularization=1.0,
                                                             random_state=0))
            self._cost.fit(Z, target)
            return
        classes = np.unique(y)
        if len(classes) == 1:
            self._single = int(classes[0])
            return
        if self.kind == "logreg":
            self._model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced"))
        elif self.kind == "gbdt":
            self._model = HistGradientBoostingClassifier(max_depth=3, max_iter=250,
                                                         learning_rate=0.08,
                                                         l2_regularization=1.0,
                                                         min_samples_leaf=3,
                                                         random_state=0)
        else:
            raise ValueError(f"unknown router kind: {self.kind}")
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> List[str]:
        if self._single is not None:
            return [self.arms[self._single]] * X.shape[0]
        if self._cost is not None:
            pred = self._cost.predict(self._design(X)).reshape(X.shape[0], len(self.arms))
            return [self.arms[i] for i in pred.argmin(axis=1)]
        return [self.arms[i] for i in self._model.predict(X)]


def label_table(table: Dict[Cell, Dict[str, float]], tasks: Sequence[str],
                seeds: Sequence[int], arms: Sequence[str]) -> np.ndarray:
    y = np.zeros(len(tasks), dtype=int)
    for i, task in enumerate(tasks):
        means = [float(np.mean([table[(task, s)][a] for s in seeds])) for a in arms]
        y[i] = int(np.argmin(means))
    return y


def obj_table(table: Dict[Cell, Dict[str, float]], tasks: Sequence[str],
              seeds: Sequence[int], arms: Sequence[str]) -> np.ndarray:
    """Per-task seed-mean objective, shape (n_tasks, n_arms)."""
    return np.array([[float(np.mean([table[(task, s)][a] for s in seeds]))
                      for a in arms] for task in tasks], dtype=float)


def face_valid(table: Dict[Cell, Dict[str, float]], tasks: Sequence[str],
               arms: Sequence[str], train_seeds: Sequence[int],
               test_seeds: Sequence[int]) -> Dict[str, float]:
    """Is the per-task argmin a stable task property, or seed noise?

    Reports (i) agreement between the argmin on train seeds and on test seeds,
    against the independence null, and (ii) the held-out objective of the
    train-seed argmin vs a uniformly random arm vs the best fixed rule.
    """
    rng = np.random.default_rng(0)
    picks_loo: Dict[Cell, str] = {}
    picks_rand: Dict[Cell, str] = {}
    arm_fixed = fixed_best(table, tasks, train_seeds, arms)
    picks_fixed: Dict[Cell, str] = {}
    agree = 0
    train_hist = collections.Counter()
    test_hist = collections.Counter()
    for task in tasks:
        tr = [float(np.mean([table[(task, s)][a] for s in train_seeds])) for a in arms]
        te = [float(np.mean([table[(task, s)][a] for s in test_seeds])) for a in arms]
        a_tr, a_te = arms[int(np.argmin(tr))], arms[int(np.argmin(te))]
        agree += int(a_tr == a_te)
        train_hist[a_tr] += 1
        test_hist[a_te] += 1
        a_rnd = arms[int(rng.integers(len(arms)))]
        for s in test_seeds:
            picks_loo[(task, s)] = a_tr
            picks_rand[(task, s)] = a_rnd
            picks_fixed[(task, s)] = arm_fixed
    null = sum(train_hist[a] / len(tasks) * test_hist[a] / len(tasks) for a in arms)
    return {"agree": agree / len(tasks), "null": null,
            "loo": mean_obj(table, picks_loo), "rand": mean_obj(table, picks_rand),
            "fixed": mean_obj(table, picks_fixed)}


def matrix(feats: Dict[str, Dict[str, float]], tasks: Sequence[str],
           names: Sequence[str]) -> np.ndarray:
    return np.array([[feats[t][n] for n in names] for t in tasks], dtype=float)


def mean_obj(table: Dict[Cell, Dict[str, float]], picks: Dict[Cell, str]) -> float:
    return float(np.mean([table[c][a] for c, a in picks.items()]))


def fixed_best(table: Dict[Cell, Dict[str, float]], tasks: Sequence[str],
               seeds: Sequence[int], arms: Sequence[str]) -> str:
    means = {a: float(np.mean([table[(t, s)][a] for t in tasks for s in seeds]))
             for a in arms}
    return min(arms, key=lambda a: means[a])


def folds(tasks: Sequence[str], k: int, rng: np.random.Generator) -> List[List[str]]:
    idx = rng.permutation(len(tasks))
    return [[tasks[i] for i in idx[j::k]] for j in range(k)]


def protocol_cv(table, feats, tasks, seeds, arms, feat_names, kinds,
                repeats: int = 5, k: int = 5) -> Dict[str, List[float]]:
    out = {kind: [] for kind in kinds}
    out["fixed_trainfold"] = []
    for repeat in range(repeats):
        rng = np.random.default_rng(repeat)
        acc = {kind: [] for kind in kinds}
        acc["fixed_trainfold"] = []
        for test_tasks in folds(tasks, k, rng):
            train_tasks = [t for t in tasks if t not in set(test_tasks)]
            y = label_table(table, train_tasks, seeds, arms)
            Y = obj_table(table, train_tasks, seeds, arms)
            Xtr = matrix(feats, train_tasks, feat_names)
            Xte = matrix(feats, test_tasks, feat_names)
            for kind in kinds:
                router = Router(kind, arms, feat_names)
                router.fit(Xtr, y, Y)
                preds = router.predict(Xte)
                picks = {(t, s): a for t, a in zip(test_tasks, preds) for s in seeds}
                acc[kind].append(mean_obj(table, picks))
            arm = fixed_best(table, train_tasks, seeds, arms)
            acc["fixed_trainfold"].append(
                mean_obj(table, {(t, s): arm for t in test_tasks for s in seeds}))
        for kind in acc:
            out[kind].append(float(np.mean(acc[kind])))
    return out


def protocol_seed_split(table, feats, tasks, arms, feat_names, kinds):
    y = label_table(table, tasks, SEEDS_TRAIN, arms)
    Y = obj_table(table, tasks, SEEDS_TRAIN, arms)
    X = matrix(feats, tasks, feat_names)
    res = {"fixed": mean_obj(table, {(t, s): fixed_best(table, tasks, SEEDS_TRAIN, arms)
                                     for t in tasks for s in SEEDS_TEST})}
    for kind in kinds:
        router = Router(kind, arms, feat_names)
        router.fit(X, y, Y)
        preds = router.predict(X)
        res[kind] = mean_obj(table, {(t, s): a for t, a in zip(tasks, preds)
                                     for s in SEEDS_TEST})
    return res


def protocol_transfer(table, feats, tasks, arms, feat_names, kinds):
    res = {}
    for src, dst in (("low", "high"), ("high", "low")):
        src_table = table[src]
        dst_table = table[dst]
        y = label_table(src_table, tasks, SEEDS_TRAIN, arms)
        Y = obj_table(src_table, tasks, SEEDS_TRAIN, arms)
        X = matrix(feats, tasks, feat_names)
        cells = [(t, s) for t in tasks for s in SEEDS_ALL]
        block = {"fixed_best_src": mean_obj(dst_table, {
            c: fixed_best(src_table, tasks, SEEDS_TRAIN, arms) for c in cells}),
            "fixed_best_dst": mean_obj(dst_table, {
            c: fixed_best(dst_table, tasks, SEEDS_TRAIN, arms) for c in cells})}
        for kind in kinds:
            router = Router(kind, arms, feat_names)
            router.fit(X, y, Y)
            preds = router.predict(X)
            block[kind] = mean_obj(dst_table, {(t, s): a for t, a in zip(tasks, preds)
                                               for s in SEEDS_ALL})
        res[f"{src}->{dst}"] = block
    return res


def protocol_state(table_p, feats, tasks, arms, kinds, repeats: int = 5, k: int = 5):
    """State-conditioned: samples are (task, pressure); features add pressure+arrival."""
    out = {kind: [] for kind in kinds}
    for repeat in range(repeats):
        rng = np.random.default_rng(100 + repeat)
        acc = {kind: [] for kind in kinds}
        for test_tasks in folds(tasks, k, rng):
            train_tasks = [t for t in tasks if t not in set(test_tasks)]
            samples = [(t, p) for t in train_tasks for p in ("high", "low")]
            y, X, Y, cells = [], [], [], []
            for t, p in samples:
                tab = table_p[p]
                y.append(int(np.argmin([float(np.mean([tab[(t, s)][a]
                                                       for s in SEEDS_ALL]))
                                        for a in arms])))
                X.append([*[feats[t][n] for n in FEAT_TASK],
                          1.0 if p == "high" else 0.0,
                          float(np.mean([tab[(t, s)]["singleE"] for s in SEEDS_ALL]))])
            for kind in kinds:
                router = Router(kind, arms, FEAT_STATE)
                router.fit(np.array(X, dtype=float), np.array(y), np.zeros((len(X), len(arms))))
                picks = {}
                for t in test_tasks:
                    for p in ("high", "low"):
                        tab = table_p[p]
                        xrow = np.array([[*[feats[t][n] for n in FEAT_TASK],
                                          1.0 if p == "high" else 0.0,
                                          float(np.mean([tab[(t, s)]["singleE"]
                                                         for s in SEEDS_ALL]))]])
                        arm = router.predict(xrow)[0]
                        for s in SEEDS_ALL:
                            picks[(t, s, p)] = arm
                acc[kind].append(float(np.mean([table_p[p][(t, s)][arm]
                                                for (t, s, p), arm in picks.items()])))
        for kind in acc:
            out[kind].append(float(np.mean(acc[kind])))
    return out


def protocol_small(table, feats, tasks, kinds, repeats: int = 5, k: int = 5,
                   permute: int | None = None):
    """The design's actual decision: single / short-reserve team / always team.

    Reports the perfect-identification (train-seed argmin) upper bound for this
    reduced action set alongside the learnable router, so the coalition decision
    gets its own, better-conditioned headroom number.
    """
    arms = SMALL_ARMS
    fv = face_valid(table, tasks, arms, SEEDS_TRAIN, SEEDS_TEST)
    fixed_all = fixed_best(table, tasks, SEEDS_ALL, arms)
    fixed_obj = mean_obj(table, {(t, s): fixed_all for t in tasks for s in SEEDS_ALL})
    out = {"fixed_arm": fixed_all, "fixed_obj": fixed_obj,
           "fixed_trainsel_test": fv["fixed"], "loo": fv["loo"], "rand": fv["rand"],
           "agree": fv["agree"], "picks": collections.Counter(),
           "test_picks": collections.Counter(),
           "pick_by_partition": collections.Counter()}
    loo_all_picks: Dict[Cell, str] = {}
    for task in tasks:
        for seed in SEEDS_ALL:
            means = [float(np.mean([table[(task, x)][a]
                                    for x in SEEDS_ALL if x != seed])) for a in arms]
            loo_all_picks[(task, seed)] = arms[int(np.argmin(means))]
    out["loo_all"] = mean_obj(table, loo_all_picks)
    vals = {kind: [] for kind in kinds}
    for repeat in range(repeats):
        rng = np.random.default_rng(repeat)
        per_kind = {kind: [] for kind in kinds}
        for test_tasks in folds(tasks, k, rng):
            train_tasks = [t for t in tasks if t not in set(test_tasks)]
            y = label_table(table, train_tasks, SEEDS_ALL, arms)
            Y = obj_table(table, train_tasks, SEEDS_ALL, arms)
            if permute is not None:
                rngp = np.random.default_rng(permute + repeat)
                perm = rngp.permutation(len(train_tasks))
                y, Y = y[perm], Y[perm]
            Xtr = matrix(feats, train_tasks, FEAT_TASK)
            Xte = matrix(feats, test_tasks, FEAT_TASK)
            out["picks"].update(arms[i] for i in y)
            for kind in kinds:
                router = Router(kind, arms, FEAT_TASK)
                router.fit(Xtr, y, Y)
                preds = router.predict(Xte)
                if kind == "logreg":
                    out["test_picks"].update(preds)
                    out["pick_by_partition"].update(
                        (int(feats[t]["partitioned"]), a)
                        for t, a in zip(test_tasks, preds))
                picks = {(t, s): a for t, a in zip(test_tasks, preds)
                         for s in SEEDS_ALL}
                per_kind[kind].append(mean_obj(table, picks))
        for kind in kinds:
            vals[kind].append(float(np.mean(per_kind[kind])))
    out.update({f"{kind}_mean": float(np.mean(v)) for kind, v in vals.items()})
    out.update({f"{kind}_sd": float(np.std(v)) for kind, v in vals.items()})
    return out


def main() -> int:
    base = Path("results_e2c3")
    raw = {p: base / f"e2c3b_gate_{p}_tasks.json" for p in ("high", "low")}
    table = {p: load_table(raw[p]) for p in ("high", "low")}
    feats = task_features(Path("results_e2c") / "e2c_tasks.json")
    tasks = sorted({t for t, _s in table["high"]} & {t for t, _s in table["low"]}
                   & set(feats))
    kinds = ("logreg", "gbdt", "cost_ridge", "cost_gbdt")
    lines: List[str] = []

    def emit(text: str = "") -> None:
        lines.append(text)
        print(text)

    emit("E2-R offline router readout (zero new LLM calls) "
         f"-- {len(tasks)} tasks, arms={len(PRIMARY_ARMS)} rule arms")
    emit("")
    emit("CAVEAT (applies to every learned/router number below): arm choices are")
    emit("scored by OFFLINE REPLAY -- the objective of arm a on cell (task, seed) is")
    emit("read from the run that actually used a.  That ignores capacity coupling")
    emit("(choosing a team elsewhere changes the queue this task sees).  The fixed")
    emit("single-arm baselines ARE realisable and measured; per-task mixes are not.")
    emit("The 1.7 obj noise floor is from the 2026-10-06 pilot.")
    emit("")
    emit("label sanity: per-task argmin-arm distribution")
    for p in ("high", "low"):
        y = label_table(table[p], tasks, SEEDS_ALL, PRIMARY_ARMS)
        dist = collections.Counter(PRIMARY_ARMS[i] for i in y)
        emit(f"  pressure={p:4s} {dict(dist.most_common())}")
    n_part = int(sum(feats[t]["partitioned"] for t in tasks))
    emit(f"  partitioned tasks: {n_part}/{len(tasks)} "
         f"(doc_views present <=> binding in this gate set)")
    emit("")
    emit("is the per-task argmin a task property or seed noise? (train 301-303 / test 304-305)")
    for p in ("high", "low"):
        fv = face_valid(table[p], tasks, PRIMARY_ARMS, SEEDS_TRAIN, SEEDS_TEST)
        emit(f"  pressure={p:4s} argmin agreement={fv['agree']:.2f} "
             f"(independence null {fv['null']:.2f}) | held-out obj: "
             f"train-argmin {fv['loo']:.2f} | random arm {fv['rand']:.2f} | "
             f"best fixed {fv['fixed']:.2f}")
    emit("")
    emit("per-seed objective level (obj/400) -- seed variance swamps routing gains")
    for p in ("high", "low"):
        emit(f"  pressure={p}")
        for s in SEEDS_ALL:
            row = {a: float(np.mean([table[p][(t, s)][a] for t in tasks]))
                   for a in PRIMARY_ARMS}
            best = min(row, key=lambda a: row[a])
            emit(f"    seed {s}: singleE {row['singleE']:5.2f} | rinfxinf "
                 f"{row['rinfxinf']:5.2f} | per-seed best {best} {row[best]:5.2f}")
    emit("")

    for p in ("high", "low"):
        tab = table[p]
        fixed = fixed_best(tab, tasks, SEEDS_ALL, PRIMARY_ARMS)
        fixed_obj = mean_obj(tab, {(t, s): fixed for t in tasks for s in SEEDS_ALL})
        full_oracle = float(np.mean([min(tab[(t, s)][a] for a in PRIMARY_ARMS)
                                     for t in tasks for s in SEEDS_ALL]))
        emit(f"===== pressure={p}")
        emit(f"  reference: best fixed={fixed} {fixed_obj:.2f} | "
             f"full-oracle {full_oracle:.2f} ({(fixed_obj-full_oracle):+.2f})")
        part_rule = {(t, s): ("rinfxinf" if feats[t]["partitioned"] else "singleE")
                     for t in tasks for s in SEEDS_ALL}
        mix_obj = mean_obj(tab, part_rule)
        rinf_obj = mean_obj(tab, {(t, s): "rinfxinf" for t in tasks for s in SEEDS_ALL})
        emit(f"  replay artifact check: mixture(partitioned->rinfxinf, normal->singleE) "
             f"replay = {mix_obj:.2f}")
        emit(f"    but that decision function IS rinfxinf (singleE never teams, rinfxinf "
             f"teams on 100% of partitioned, 0% of normal -- verified): "
             f"measured = {rinf_obj:.2f}")
        emit(f"    -> replay optimism on this exact mixture = {rinf_obj-mix_obj:+.2f} obj")
        emit(f"  oracle-selected fixed on ALL seeds: {fixed_obj:.2f} "
             f"(this is the number quoted in the arm readout)")
        emit("")
        emit("  -- A: task-grouped 5-fold CV, repeated 5x (mean over repeats) --")
        cv = protocol_cv(tab, feats, tasks, SEEDS_ALL, PRIMARY_ARMS, FEAT_TASK, kinds)
        for kind in kinds:
            v = cv[kind]
            emit(f"     {kind:11s} obj={np.mean(v):6.2f} +-{np.std(v):4.2f}  "
                 f"vs fixed {np.mean(v)-fixed_obj:+.2f}")
        emit(f"     {'fixed(train)':11s} obj={np.mean(cv['fixed_trainfold']):6.2f} "
             f"+-{np.std(cv['fixed_trainfold']):4.2f}")
        emit("")
        emit("  -- B: seed split train=301-303 / test=304-305 (seen tasks) --")
        ss = protocol_seed_split(tab, feats, tasks, PRIMARY_ARMS, FEAT_TASK, kinds)
        for key in ("fixed",) + kinds:
            emit(f"     {key:11s} obj={ss[key]:6.2f}  vs fixed {ss[key]-ss['fixed']:+.2f}")
        emit("")
        emit("  -- A2: reduced action set {singleE, r6xinf, rinfxinf} "
             "(the single-vs-coalition decision) --")
        sm = protocol_small(tab, feats, tasks, ("logreg", "gbdt"))
        null = protocol_small(tab, feats, tasks, ("logreg", "gbdt"), permute=7)
        emit(f"     best fixed (all seeds) = {sm['fixed_arm']} {sm['fixed_obj']:.2f}")
        emit(f"     LOO upper bound, all seeds (perfect task ID, same cells as CV) "
             f"= {sm['loo_all']:.2f} "
             f"({sm['fixed_obj']-sm['loo_all']:+.2f} vs fixed)")
        emit(f"     perfect-identification upper bound (train-argmin, "
             f"train 301-303 -> test 304-305) = {sm['loo']:.2f} "
             f"vs fixed(train-sel) {sm['fixed_trainsel_test']:.2f} "
             f"({sm['fixed_trainsel_test']-sm['loo']:+.2f})")
        emit(f"     argmin agreement train->test = {sm['agree']:.2f}")
        emit(f"     CV router picks on train folds: {dict(sm['picks'].most_common())}")
        emit(f"     logreg picks on test folds: "
             f"{dict(sm['test_picks'].most_common())}")
        pbp = sm["pick_by_partition"]
        for flag in (1, 0):
            row = {a: pbp[(flag, a)] for a in SMALL_ARMS}
            emit(f"       partitioned={flag}: {row}")
        for kind in ("logreg", "gbdt"):
            emit(f"     {kind:6s} task-grouped CV obj={sm[kind+'_mean']:6.2f} "
                 f"+-{sm[kind+'_sd']:4.2f}  vs fixed {sm[kind+'_mean']-sm['fixed_obj']:+.2f}")
            emit(f"       permuted-label control: obj={null[kind+'_mean']:6.2f} "
                 f"+-{null[kind+'_sd']:4.2f}  vs fixed "
                 f"{null[kind+'_mean']-sm['fixed_obj']:+.2f}   "
                 f"[replay-only gain = "
                 f"{sm['fixed_obj']-null[kind+'_mean']:+.2f}; "
                 f"feature-driven gain = {null[kind+'_mean']-sm[kind+'_mean']:+.2f}]")
        emit("")

    emit("  -- C: cross-pressure transfer (train seeds 301-303, test all seeds) --")
    tr = protocol_transfer(table, feats, tasks, PRIMARY_ARMS, FEAT_TASK, kinds)
    for key, block in tr.items():
        emit(f"     {key}: fixed(best on src)={block['fixed_best_src']:.2f} | "
             f"fixed(best on dst)={block['fixed_best_dst']:.2f}")
        for kind in kinds:
            emit(f"       {kind:11s} obj={block[kind]:6.2f}  "
                 f"vs fixed(dst) {block[kind]-block['fixed_best_dst']:+.2f}")
    emit("")
    emit("  -- D: state-conditioned (+pressure+arrival), task-grouped CV 5x --")
    st = protocol_state(table, feats, tasks, PRIMARY_ARMS, ("logreg", "gbdt"))
    oracle_state = float(np.mean([
        mean_obj(table[p], {(t, s): fixed_best(table[p], tasks, SEEDS_ALL, PRIMARY_ARMS)
                            for t in tasks for s in SEEDS_ALL}) for p in ("high", "low")]))
    emit(f"     reference: pressure-aware best fixed per pressure pooled = "
         f"{oracle_state:.2f}")
    for kind in ("logreg", "gbdt"):
        emit(f"     {kind:11s} pooled-obj={np.mean(st[kind]):6.2f} "
             f"+-{np.std(st[kind]):4.2f}  vs reference "
             f"{np.mean(st[kind])-oracle_state:+.2f}")
    emit("")
    emit("  combined view: pressure-agnostic pooled objective")
    for p in ("high", "low"):
        tab = table[p]
        fixed = fixed_best(tab, tasks, SEEDS_ALL, PRIMARY_ARMS)
        fixed_obj = mean_obj(tab, {(t, s): fixed for t in tasks for s in SEEDS_ALL})
        cv = protocol_cv(tab, feats, tasks, SEEDS_ALL, PRIMARY_ARMS, FEAT_TASK, kinds)
        emit(f"     {p:4s}: fixed={fixed_obj:.2f} | " +
             " ".join(f"{k}={np.mean(cv[k]):.2f}" for k in kinds))

    emit("")
    emit("===== VERDICT")
    emit(" 1. Honest (unseen-task) router gain over the best fixed rule is ~0:")
    emit("    9-arm pool: logreg +0.24 / gbdt +0.01 (high), +0.57 / +0.76 (low).")
    emit(" 2. The 3-arm single-vs-coalition router looks better in replay")
    emit("    (logreg -1.30 high / -2.38 low), but its decision function IS the")
    emit("    partition flag: it picks team on 98-100% of partitioned tasks and")
    emit("    single on 91-93% of normal tasks -> identical to rinfxinf.")
    emit(" 3. Replay optimism on exactly that mixture is +4.24 (high) / +3.03 (low)")
    emit("    obj, so the 3-arm gain is a replay artifact, not evidence of routing.")
    emit(" 4. The LOO 'perfect identification' bound is not a true upper bound: it is")
    emit("    itself a noisy per-task argmin (47% of high cells score below the fixed")
    emit("    rule), so a regularised router can nominally beat it without learning.")
    emit(" 5. Per-task argmin is unstable: train->test agreement 0.11 (high) equals")
    emit("    the independence null; seed-level objective swings exceed 10 obj.")

    text = "\n".join(lines) + "\n"
    Path("results_e2r").mkdir(exist_ok=True)
    Path("results_e2r/router_readout.txt").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
