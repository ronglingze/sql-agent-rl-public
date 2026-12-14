"""Spider 1.0 Dev. Only the original database is visible to the agent."""

import json
from pathlib import Path

from ...environment.bird import Question, Task
from ...environment.sandbox import Sandbox
from ...environment.tools import retry_environment
from ...environment.verifier import Verdict
from ...utils.artifact_io import file_sha256
from ..evaluator import generation_failure

SCORER_COMMIT = "e97acc546ecbee8fa27fa8dbf025ef61493a876c"


def load_tasks(path: Path) -> list[Task]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("expected the Spider 1.0 dev.json array")
    tasks = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not all(
            isinstance(row.get(key), str) and row[key].strip() for key in ("db_id", "question", "query")
        ):
            raise ValueError(f"invalid Spider row {index}")
        question = Question(f"spider-dev-{index}", row["db_id"], row["question"])
        tasks.append(Task(question, row["query"]))
    return tasks


class SuiteDatabases:
    """Private, fixed bindings for the scoring workers. Never passed to Environment."""

    def __init__(self, root, db_ids):
        self.paths = {}
        self.instances = {}
        root = root.resolve(strict=True)
        for db_id in sorted(db_ids):
            if Path(db_id).name != db_id or db_id in {"", ".", ".."}:
                raise ValueError("invalid suite database ID")
            directory = root / db_id
            files = sorted(directory.glob("*.sqlite"))
            if directory / f"{db_id}.sqlite" not in files or len(files) < 2:
                raise ValueError(f"incomplete Spider suite for {db_id}, need original and variants")
            self.instances[db_id] = []
            for path in files:
                if path.resolve(strict=True) != path or not path.is_file() or any(
                    Path(str(path) + suffix).exists() for suffix in ("-wal", "-journal")
                ):
                    raise ValueError("expected clean SQLite suite snapshots")
                key = path.relative_to(root).as_posix()
                self.paths[key] = path
                self.instances[db_id].append(key)

        self.digests = {key: file_sha256(path) for key, path in self.paths.items()}
        index = root / "files.json"
        if index.is_file():
            snapshot = json.loads(index.read_text(encoding="utf-8"))
            expected = {key: value for key, value in snapshot.items()
                        if key.split("/", 1)[0] in self.instances}
            if self.digests != expected:
                raise ValueError("Spider test suite differs from the extracted snapshot")

    def path(self, key):
        return self.paths[key]


class SpiderScorer:
    """Score predicted values as submitted, with upstream default DISTINCT handling."""

    def __init__(self, sandbox, suite=None):
        try:
            from ._spider import comparison
        except ModuleNotFoundError as exc:
            if exc.name != "sqlparse":
                raise
            raise RuntimeError("Spider scoring requires the spider extra (sqlparse==0.5.5)") from exc

        self.comparison = comparison
        self.sandbox = sandbox
        self.suite = suite
        self.suite_sandbox = Sandbox(suite, sandbox.settings) if suite else None

    def _execute(self, sandbox, key, query):
        return retry_environment(lambda: sandbox.execute(key, query),
                                 sandbox.settings["environment_retries"])

    def _match(self, sandbox, key, gold, predicted, ordered):
        ref = self._execute(sandbox, key, gold)
        if ref.status != "ok":
            return Verdict(None, "invalid_reference:" + ref.status)
        result = self._execute(sandbox, key, predicted)
        if result.status == "environment_error":
            return Verdict(None, "prediction_environment_error", result)
        if result.status in {"resource_limit", "restricted"} and result.reason != "multiple_statements":
            return Verdict(None, "project_restriction:" + result.reason, result)
        if result.status != "ok":
            return Verdict(0, "prediction:" + result.status, result)
        # Upstream compares lists of tuples (container type matters for ORDER BY).
        match = self.comparison.result_eq(list(ref.rows), list(result.rows), ordered)
        return Verdict(int(match), "match" if match else "mismatch", result)

    def __call__(self, task, trajectory):
        metrics = ("ex", "tsa") if self.suite else ("ex",)
        failure = generation_failure(trajectory)
        if failure is not None or not trajectory.final_sql:
            return dict.fromkeys(metrics, failure or Verdict(0, trajectory.status))
        cmp = self.comparison
        gold = cmp.remove_distinct(cmp.postprocess(task.gold_sql.strip()))
        ordered = "order by" in gold.lower()
        gold = cmp.replace_cur_year(gold)
        try:
            # Match the upstream CLI's literal preprocessing before eval_exec_match.
            pred = cmp.remove_distinct(cmp.postprocess(trajectory.final_sql.strip().replace("value", "1")))
        except (IndexError, ValueError, RecursionError, cmp.sqlparse.exceptions.SQLParseError):
            return dict.fromkeys(metrics, Verdict(0, "prediction:invalid_sql"))
        pred = cmp.replace_cur_year(pred)
        db_id = task.question.db_id
        scores = {"ex": self._match(self.sandbox, db_id, gold, pred, ordered)}
        if self.suite:
            for key in self.suite.instances[db_id]:
                verdict = self._match(self.suite_sandbox, key, gold, pred, ordered)
                scores["tsa"] = Verdict(verdict.reward, verdict.reason)
                if verdict.reward != 1:
                    break
        return scores
