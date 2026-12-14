"""CPU task-pool state for the documented DAPO data flywheel.

No model, API, or trainer is started here. Trainer-side callers provide verified
complete groups and checkpoint-scoped re-evaluation/augmentation adapters.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import math
import random
from itertools import islice
from time import perf_counter

from sqlglot.errors import SqlglotError

from sqlglot import exp, parse_one

from ...utils.artifact_io import atomic_text
from ...environment.bird import Question, Task
from .pool import pool_rows


@dataclass
class Stats:
    ema: float | None = None
    draws: int = 0
    last_model: int = 0
    last_event: int = 0
    all_wrong: int = 0
    solve_none: bool = False
    last_mixed: bool = False
    last_clause: str = ""
    failed_submissions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Group:
    task_id: str
    rewards: tuple[int | None, ...]
    used: bool = False
    clause: str = ""
    failed_submissions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Candidate:
    task: Task
    independent_sql: str
    semantic_approved: bool


def _rate(rewards, size):
    if len(rewards) != size or any(type(x) is not int or x not in (0, 1) for x in rewards):
        return None
    return sum(rewards) / size


def _parse(sql):
    return parse_one(sql, read="sqlite")


def skeleton(sql):
    """An AST structural key for CPU replay, not the production embedding."""
    node = _parse(sql)
    return tuple(type(x).__name__ for x in node.walk()
                 if not isinstance(x, (exp.Identifier, exp.Literal)))


def _sql_key(db_id, node):
    return db_id, node.sql(dialect="sqlite", normalize=True)


def _signature(task):
    return (
        (task.question.db_id, " ".join(task.question.question.lower().split())),
        _sql_key(task.question.db_id, _parse(task.gold_sql)),
    )


CLAUSE_TYPES = {kind.__name__: (kind, tag) for kind, tag in (
    (exp.Join, "JOIN"), (exp.Subquery, "Subquery"), (exp.Group, "Aggregation"),
    (exp.Where, "Filter"), (exp.Order, "Ordering"), (exp.Limit, "Ordering"),
)}


@dataclass(frozen=True)
class Retest:
    rewards: tuple[int, ...]
    clause: str = ""
    failed_submissions: tuple[str, ...] = ()

    def __post_init__(self):
        if self.clause and self.clause not in CLAUSE_TYPES:
            raise ValueError("unrecognized SQL failure clause")


def _skill(gold, predicted):
    if predicted is None:
        return "Tool / Execution", None
    try:
        reference, answer = _parse(gold), _parse(predicted)
    except (SqlglotError, ValueError):
        return "Tool / Execution", None
    for kind, tag in CLAUSE_TYPES.values():
        if bool(reference.find(kind)) != bool(answer.find(kind)):
            return tag, kind
    return "Unknown", None


def failure_clause(gold, predicted):
    """Return only the existing matching clause type, never SQL or references."""
    _, kind = _skill(gold, predicted)
    return kind.__name__ if kind is not None else ""


class Flywheel:
    """Task IDs are stable; Gold stays in the backend registry, not sampler state."""

    def __init__(self, originals: dict[str, Task], *, seed=42):
        if not originals or any(key != item.question.task_id or not key.startswith("bird-train-")
                                for key, item in originals.items()):
            raise ValueError("expected only trusted BIRD Train registry entries")
        self.tasks = dict(originals)
        self.initial = set(originals)
        self.databases = {item.question.db_id for item in originals.values()}
        self.stats = {key: Stats() for key in self.tasks}
        self.practice: dict[str, int] = {}
        self.parents: dict[str, str] = {}
        self.seed, self.cursor, self.event, self.version = seed, 0, 0, 0
        self.last_iteration = -1
        self.checkpoints: set[str] = set()
        self.last_checkpoint = None
        self.diagnoses: dict[str, str] = {}
        self.confirmed: dict[str, int] = {}

    def _update(self, key, rate, draws, model):
        stat = self.stats[key]
        stat.ema = rate if stat.ema is None else 0.8 * stat.ema + 0.2 * rate
        self.event += 1
        stat.draws += draws
        stat.last_event, stat.last_model = self.event, model

    def initialize(self, outcomes):
        for key, values in outcomes.items():
            result = values if isinstance(values, Retest) else Retest(tuple(values))
            rate = _rate(result.rewards, 4)
            if rate is not None and self.stats[key].ema is None:
                self._update(key, rate, 4, 0)
                self._record_group(key, rate, result.clause, result.failed_submissions)

    def _record_group(self, key, rate, clause, failures):
        stat = self.stats[key]
        stat.all_wrong = stat.all_wrong + 1 if rate == 0 else 0
        stat.solve_none |= rate == 0
        stat.last_mixed = 0 < rate < 1
        stat.last_clause = clause if rate == 0 else ""
        stat.failed_submissions = tuple(failures) if rate == 0 else ()

    def sample(self, size, provisional=None):
        if size <= 0:
            raise ValueError("batch size must be positive")
        eligible = sorted(key for key, stat in self.stats.items() if stat.ema is not None)
        pending = [key for key in self.practice if self.stats[key].ema is None]
        n = min(size, len(eligible) + len(pending))
        rng = random.Random(f"{self.seed}:sample:{self.cursor}")
        # Ten-slot allocation preserves small-batch quota over consecutive batches.
        schedule = "wpwowpwrww" if self.practice else "wwwowwwrww"
        slots = Counter(schedule[x % 10] for x in range(self.cursor, self.cursor + n))
        self.cursor += n
        picked = list(self.practice)[:slots["p"]]
        slots["w"] += slots["p"] - len(picked)
        remaining = [x for x in eligible if x not in picked]
        rng.shuffle(remaining)
        remaining.sort(key=lambda key: (self.stats[key].last_model, self.stats[key].last_event))
        oldest = remaining[:slots["o"]]
        picked.extend(oldest)
        remaining = remaining[len(oldest):]
        rng.shuffle(remaining)

        provisional = provisional or {}

        def weight(key):
            ema = self.stats[key].ema
            if key in provisional:
                ema = 0.8 * ema + 0.2 * provisional[key]
            return math.exp(-(ema - 0.5) ** 2 / (2 * 0.15 ** 2))

        weighted = sorted(remaining, key=weight, reverse=True)[:3 * size]
        for _ in range(min(slots["w"], len(weighted))):
            key = rng.choices(weighted, weights=[weight(x) for x in weighted], k=1)[0]
            picked.append(key)
            weighted.remove(key)
        spare = [x for x in remaining if x not in picked]
        picked.extend(rng.sample(spare, min(len(spare), n - len(picked))))
        return picked

    def observe(self, iteration: int, model: int, groups: Iterable[Group], *, group_size: int):
        """Commit only once per iteration, including complete DAPO-filtered groups."""
        if iteration <= self.last_iteration or model < 0 or group_size < 2:
            raise ValueError("iterations must be committed once and in order")
        grouped = defaultdict(list)
        for group in groups:
            if group.task_id not in self.stats or (
                self.stats[group.task_id].ema is None and group.task_id not in self.practice
            ):
                raise ValueError("rollout uses unknown or unscheduled pending task")
            rate = _rate(group.rewards, group_size)
            if group.used and (rate is None or not 0 < rate < 1):
                raise ValueError("only complete mixed groups can have been used")
            if rate is not None:
                grouped[group.task_id].append((rate, group))
        for key, results in grouped.items():
            self._update(key, sum(x for x, _ in results) / len(results), group_size * len(results), model)
            for rate, group in results:
                self._record_group(key, rate, group.clause, group.failed_submissions)
                if key in self.practice:
                    self.practice[key] += 1
                    if rate == 1 or group.used:
                        del self.practice[key]
            if self.practice.get(key, 0) >= 3:
                del self.practice[key]
        self.last_iteration = iteration

    def boundary(self, checkpoint: str, model: int, *, verifier, generate=None, retrieve=None,
                 diagnose=None, final_retest=None, confirm_limit=None, reserve=None):
        """Apply only a completed boundary; a failed adapter leaves live state intact."""
        draft = deepcopy(self)
        result = draft._boundary(checkpoint, model, verifier=verifier, generate=generate,
                                 retrieve=retrieve, diagnose=diagnose, final_retest=final_retest,
                                 confirm_limit=confirm_limit, reserve=reserve)
        self.__dict__.update(draft.__dict__)
        return result

    def _boundary(self, checkpoint, model, *, verifier, generate, retrieve, diagnose, final_retest, confirm_limit, reserve):
        if not checkpoint or checkpoint in self.checkpoints:
            raise ValueError("checkpoint must be new")
        tested, diagnoses, added = {}, {}, []
        retrieval = {}
        timings = dict.fromkeys(("diagnosis", "retrieval", "synthesis", "validation", "final_retest"), 0.0)

        @contextmanager
        def measure(stage):
            started = perf_counter()
            try:
                yield
            finally:
                timings[stage] += perf_counter() - started

        def timed_candidates(candidates):
            # Measure only advancement of the generator, not validation of its
            # yielded candidates; preserve lazy consumption and attempt limits.
            iterator = iter(candidates)
            while True:
                with measure("synthesis"):
                    try:
                        candidate = next(iterator)
                    except StopIteration:
                        return
                yield candidate

        if final_retest is not None:
            with measure("final_retest"):
                for key in self.confirmed:
                    result = final_retest(self.tasks[key])
                    tested[key] = _rate(result.rewards, 4)
                    if tested[key] is not None:
                        self._update(key, tested[key], 4, model)
        hard = [] if final_retest is not None else [
            key for key, stat in self.stats.items() if stat.solve_none and stat.all_wrong > 0
        ]
        rng = random.Random(f"{self.seed}:boundary:{checkpoint}")
        hard.sort()
        rng.shuffle(hard)
        hard.sort(key=lambda key: (-self.stats[key].all_wrong, self.stats[key].ema))
        occupied = set(self.practice)
        planned = []
        attempts = 0
        question_keys, sql_keys = (set(values) for values in zip(*map(_signature, self.tasks.values())))
        for key in hard[:32]:
            if key not in self.confirmed:
                if confirm_limit is not None and len(self.confirmed) >= confirm_limit:
                    continue
                self.confirmed[key] = self.version
            bad = self.tasks[key]
            with measure("diagnosis"):
                observation = self.stats[key]
                kind, tag = CLAUSE_TYPES.get(observation.last_clause, (None, "No verified structural difference"))
                if kind is None and diagnose and observation.failed_submissions:
                    judged = diagnose(bad, observation.failed_submissions)
                    kind, tag = CLAUSE_TYPES.get(judged, (None, "Unknown"))
                diagnoses[key] = tag
            if kind is None:
                continue
            with measure("retrieval"):
                shape = Counter(skeleton(bad.gold_sql))
                # Filter before top-k: unrelated, unassessed, easy or hard tasks
                # must not consume the five similarity slots and trigger false gaps.
                eligible = [k for k in self.tasks if k != key and k not in occupied
                            and self.stats[k].ema is not None and 0 < self.stats[k].ema < 1
                            and _parse(self.tasks[k].gold_sql).find(kind) is not None]

                def similarity(k):
                    other = Counter(skeleton(self.tasks[k].gold_sql))
                    return sum((shape & other).values()) / sum((shape | other).values())

                slots = 0
                neighbors = (retrieve(key, eligible) if retrieve else
                             sorted(eligible, key=lambda k: (-similarity(k), k)))
                neighbors = neighbors[:5]
                shortlist = list(neighbors)
                neighbors.sort(key=lambda candidate: (
                    not self.stats[candidate].last_mixed,
                    abs(self.stats[candidate].ema - 0.5),
                    -self.stats[candidate].last_model,
                ))
                selected = neighbors[:2]
                for neighbor in selected:
                    planned.append(neighbor)
                    occupied.add(neighbor)
                slots = len(selected)
                retrieval[key] = {"eligible_count": len(eligible), "shortlist": shortlist,
                                  "selected": selected, "synthesis_gap": 2 - slots}
            if slots < 2 and reserve is not None:
                chosen = []
                with measure("retrieval"):
                    for task in reserve(key, kind, self.tasks):
                        q = task.question
                        if (q.task_id in self.tasks or q.db_id not in self.databases
                                or not q.task_id.startswith("bird-train-reserve-")):
                            continue
                        question, query = _signature(task)
                        if question in question_keys or query in sql_keys:
                            continue
                        question_keys.add(question)
                        sql_keys.add(query)
                        self.tasks[q.task_id] = task
                        self.stats[q.task_id] = Stats()
                        self.parents[q.task_id] = key
                        added.append(q.task_id)
                        planned.append(q.task_id)
                        chosen.append(q.task_id)
                        slots += 1
                        if slots == 2:
                            break
                retrieval[key].update(reserve_selected=chosen, synthesis_gap=2 - slots)
            if slots < 2 and generate is not None and attempts < 64:
                for candidate in islice(timed_candidates(generate(bad, tag, 2 - slots)),
                                        min(3 * (2 - slots), 64 - attempts)):
                    attempts += 1
                    if candidate is None:
                        continue
                    with measure("validation"):
                        new = candidate.task
                        new_key, db = new.question.task_id, new.question.db_id
                        visible = (new.question.question + " " + new.question.evidence).casefold()
                        if (not new_key.startswith("bird-train-synthetic-") or new_key in self.tasks
                                or db not in self.databases or candidate.semantic_approved is not True
                                or not new.question.question.strip() or not new.gold_sql.strip()
                                or not candidate.independent_sql.strip()
                                or new.gold_sql.strip().casefold() in visible
                                or candidate.independent_sql.strip().casefold() in visible):
                            continue
                        try:
                            signature = _signature(new)
                        except (SqlglotError, ValueError):
                            continue
                        if signature[0] in question_keys or signature[1] in sql_keys:
                            continue
                        gold = verifier.score(new, new.gold_sql, training=True)
                        checked = verifier.score(new, candidate.independent_sql, training=True)
                        if gold.reward != 1 or checked.reward != 1:
                            continue
                        self.tasks[new_key], self.stats[new_key] = new, Stats()
                        question_keys.add(signature[0])
                        sql_keys.add(signature[1])
                        self.parents[new_key] = key
                        added.append(new_key)
                        planned.append(new_key)
                        slots += 1
                        if slots == 2:
                            break
        rng.shuffle(planned)
        self.practice.update(dict.fromkeys(planned, 0))
        self.diagnoses.update(diagnoses)
        self.checkpoints.add(checkpoint)
        self.last_checkpoint = checkpoint
        for stat in self.stats.values():
            stat.solve_none = False
        self.version += 1
        return {"checkpoint": checkpoint, "evaluated": tested, "diagnoses": diagnoses,
                "added": added, "enqueued": planned, "pool_version": self.version,
                "generation_attempts": attempts, "retrieval": retrieval,
                "timing_seconds": {key: round(value, 6) for key, value in timings.items()}}

    def rows(self, size, evaluator):
        """Same schema/preflight as existing pinned veRL BIRD pool exports."""
        return pool_rows((self.tasks[key] for key in self.sample(size)), evaluator)[0]

    def snapshot(self, path: Path, *, runtime=None):
        """Atomically replace private backend state, including validated synthetic SQL.

        Do not add this file to the rollout data or a model prompt.
        """
        state = dict(schema=1, original=sorted(self.initial),
                     synthetic={k: asdict(self.tasks[k]) for k in self.parents
                                if k.startswith("bird-train-synthetic-")},
                     stats={k: asdict(v) for k, v in self.stats.items()},
                     practice=list(self.practice.items()), parents=self.parents,
                     seed=self.seed, cursor=self.cursor, event=self.event, version=self.version,
                     iteration=self.last_iteration, checkpoints=sorted(self.checkpoints),
                     diagnoses=self.diagnoses, last_checkpoint=self.last_checkpoint, confirmed=self.confirmed)
        reserve = {k: asdict(self.tasks[k]) for k in self.parents if k.startswith("bird-train-reserve-")}
        if reserve:
            state["reserve"] = reserve
        if runtime is not None:
            state["runtime"] = runtime
        with atomic_text(path) as dst:
            json.dump(state, dst)


    @classmethod
    def restore(cls, path, originals, *, expected_sha256=None, expected_checkpoint=None):
        content = path.read_bytes()
        if expected_sha256 is not None and hashlib.sha256(content).hexdigest() != expected_sha256:
            raise ValueError("flywheel snapshot digest mismatch")
        data = json.loads(content)
        if expected_checkpoint is not None and data.get("last_checkpoint") != expected_checkpoint:
            raise ValueError("flywheel snapshot checkpoint mismatch")
        if data["schema"] != 1 or data["original"] != sorted(originals):
            raise ValueError("incompatible flywheel snapshot or trusted registry")
        wheel = cls(originals, seed=data["seed"])
        reserve = data.get("reserve", {})
        if set(data["synthetic"]) | set(reserve) != set(data["parents"]):
            raise ValueError("invalid synthetic provenance")
        for key, row in reserve.items():
            task = Task(Question(**row["question"]), row["gold_sql"])
            if (key != task.question.task_id or not key.startswith("bird-train-reserve-")
                    or task.question.db_id not in wheel.databases or key in wheel.tasks):
                raise ValueError("invalid reserve backend registry")
            wheel.tasks[key] = task
        for key, row in data["synthetic"].items():
            task = Task(Question(**row["question"]), row["gold_sql"])
            if (key != task.question.task_id or not key.startswith("bird-train-synthetic-")
                    or task.question.db_id not in wheel.databases or key in wheel.tasks):
                raise ValueError("invalid synthetic backend registry")
            wheel.tasks[key] = task
        if set(data["stats"]) != set(wheel.tasks):
            raise ValueError("invalid task statistics")
        wheel.practice = dict(data["practice"])
        if not set(wheel.practice) <= set(wheel.tasks) or any(
            type(x) is not int or not 0 <= x < 3 for x in wheel.practice.values()
        ):
            raise ValueError("invalid practice queue")
        wheel.stats = {k: Stats(**v) for k, v in data["stats"].items()}
        wheel.parents = data["parents"]
        wheel.cursor, wheel.event, wheel.version = data["cursor"], data["event"], data["version"]
        wheel.last_iteration = data["iteration"]
        wheel.checkpoints = set(data["checkpoints"])
        wheel.last_checkpoint = data.get("last_checkpoint")
        wheel.diagnoses = data["diagnoses"]
        wheel.confirmed = data.get("confirmed", {})
        return wheel
