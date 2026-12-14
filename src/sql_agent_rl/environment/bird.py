"""Load BIRD rows and bind trusted database IDs to local files."""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    task_id: str
    db_id: str
    question: str
    evidence: str = ""


@dataclass(frozen=True)
class Task:
    question: Question
    gold_sql: str


def load_tasks(path: Path, split: str) -> list[Task]:
    if split not in {"train", "dev"}:
        raise ValueError("expected train or dev")
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in stream if line.strip()]
        else:
            rows = json.load(stream)
    if not isinstance(rows, list):
        raise ValueError("expected a BIRD JSON array")
    tasks = []
    ids = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"invalid BIRD row {index}")
        db_id = row.get("db_id")
        question = row.get("question")
        gold = row.get("SQL")
        evidence = row.get("evidence", "")
        if not all(isinstance(value, str) and value.strip() for value in (db_id, question, gold)):
            raise ValueError(f"invalid BIRD row {index}")
        if not isinstance(evidence, str):
            raise ValueError(f"invalid BIRD evidence at row {index}")
        task_id = f"bird-{split}-{row.get('question_id', index)}"
        if task_id in ids:
            raise ValueError(f"duplicate BIRD question ID: {task_id}")
        ids.add(task_id)
        tasks.append(Task(Question(task_id, db_id, question, evidence), gold))
    return tasks


class Databases:
    """Bind IDs from trusted metadata once for an immutable SQLite snapshot."""

    def __init__(self, root: Path, db_ids):
        root = root.resolve(strict=True)
        self._paths = {}
        for db_id in sorted(set(db_ids)):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", db_id):
                raise ValueError(f"invalid database ID: {db_id!r}")
            expected = root / db_id / f"{db_id}.sqlite"
            path = expected.resolve(strict=True)
            if path != expected or not path.is_file():
                raise ValueError(f"unexpected database path for {db_id}")
            if any(path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-journal")):
                raise ValueError(f"database must be a clean SQLite snapshot: {db_id}")
            self._paths[db_id] = path

    def path(self, db_id: str) -> Path:
        return self._paths[db_id]
