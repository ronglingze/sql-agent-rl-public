"""Private BIRD Train candidates for practice slots left open by active retrieval."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import hashlib

from sqlglot.errors import SqlglotError

from ...environment.bird import load_tasks
from ...revisions import RAW_TRAIN_SHA256
from ...utils.artifact_io import file_sha256
from ...utils.split import check_training_task
from .state import _parse, _signature


class ReservePool:
    digest = RAW_TRAIN_SHA256

    def __init__(self, source, originals):
        path = Path(source)
        if file_sha256(path) != RAW_TRAIN_SHA256:
            raise ValueError("expected the pinned original BIRD Train JSON")
        self.tasks = {}
        self.skills = defaultdict(list)
        databases = {t.question.db_id for t in originals.values()}
        questions, queries = (set(items) for items in zip(*map(_signature, originals.values())))
        for row in load_tasks(path, "train"):
            q = row.question
            if q.db_id not in databases or row.gold_sql.strip().casefold() in (
                    q.question + " " + q.evidence).casefold():
                continue
            try:
                question, query = _signature(row)
                kinds = {type(node) for node in _parse(row.gold_sql).walk()}
            except (SqlglotError, ValueError):
                continue
            if question in questions or query in queries:
                continue
            digest = hashlib.sha256(f"{RAW_TRAIN_SHA256}:{q.task_id}".encode()).hexdigest()
            key = "bird-train-reserve-" + digest[:32]
            self.tasks[key] = replace(row, question=replace(q, task_id=key))
            for kind in kinds:
                self.skills[kind].append(key)
            questions.add(question)
            queries.add(query)

    def candidates(self, parent, kind, active, index, minimum, evaluator, max_prompt_tokens):
        eligible = [k for k in self.skills.get(kind, ()) if k not in active]
        ranked = index.rank_with_scores(parent, eligible, min_score=minimum)
        for key, _ in ranked[:5]:
            task = self.tasks[key]
            checked = check_training_task(task, evaluator.verifier, evaluator.template,
                                          max_prompt_tokens=max_prompt_tokens)
            if checked.eligible:
                yield task
