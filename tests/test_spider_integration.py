"""Spider 1.0 adaptation using tiny, independently created SQLite snapshots."""

from contextlib import closing
import json
import sqlite3

import pytest

from sql_agent_rl.environment.agent import Trajectory
from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.environment.sandbox import Sandbox
from sql_agent_rl.evaluation.benchmarks.spider import SpiderScorer, SuiteDatabases, load_tasks


def test_spider_loader_keeps_reference_separate(tmp_path):
    data = tmp_path / "dev.json"
    data.write_text(json.dumps([{"question": "List pupils", "db_id": "school", "query": "SELECT 123",
                                "query_toks": ["private"]}]))
    task, = load_tasks(data)
    assert task.question == Question("spider-dev-0", "school", "List pupils")
    assert task.gold_sql == "SELECT 123"
    data.write_text('[{"db_id":"school","query":"SELECT 1"}]')
    with pytest.raises(ValueError, match="Spider row"):
        load_tasks(data)


def test_suite_does_not_accept_original_only(school, tmp_path):
    with pytest.raises(ValueError, match="incomplete"):
        SuiteDatabases(tmp_path, ["school"])


def test_spider_comparator_order_duplicates_and_column_permutation():
    pytest.importorskip("sqlparse")
    from sql_agent_rl.evaluation.benchmarks._spider.comparison import result_eq
    a = [(1, "a"), (2, "b")]
    b = [("b", 2), ("a", 1)]
    assert result_eq(a, b, False)
    assert not result_eq(a, b, True)
    assert result_eq(a, b[::-1], True)
    assert not result_eq(a + [a[0]], a + [a[1]], False)


@pytest.mark.integration
def test_spider_suite_can_reject_single_db_match(school, settings, tmp_path):
    pytest.importorskip("sqlparse")
    folder = tmp_path / "suite/school"
    folder.mkdir(parents=True)
    for i, name in enumerate(["school.sqlite", "school_1.sqlite"]):
        with closing(sqlite3.connect(folder / name)) as db, db:
            db.execute("CREATE TABLE pupils (id INTEGER PRIMARY KEY)")
            db.executemany("INSERT INTO pupils VALUES (?)", [(n,) for n in range(1, 5 + i)])
    suite = SuiteDatabases(tmp_path / "suite", ["school"])
    scorer = SpiderScorer(Sandbox(school, settings["execution"]), suite)
    task = Task(Question("spider-dev-0", "school", "List pupils"), "SELECT id FROM pupils")
    traj = Trajectory("spider-dev-0", "school", "test", [], status="submitted",
                      final_sql="SELECT id FROM pupils WHERE id <= 4")
    scores = scorer(task, traj)
    assert scores["ex"].reward == 1 and scores["tsa"].reward == 0
    traj.final_sql = "SELECT id FROM pupils"
    assert scorer(task, traj)["tsa"].reward == 1
    traj.status = "environment_error"
    assert all(v.reward is None for v in scorer(task, traj).values())
    traj.final_sql = None
    traj.status = "parse_error"
    assert all(v.reward == 0 for v in scorer(task, traj).values())


@pytest.mark.integration
def test_pinned_spider_dev_and_upstream_parity(monkeypatch):
    """No API or model. Use backend-only references to exercise the official scorer."""
    import importlib.util
    import sys
    from helpers import asset
    from sql_agent_rl.environment.bird import Databases
    from sql_agent_rl.config import load_config
    from pathlib import Path

    pytest.importorskip("sqlparse")
    root = asset("SQL_AGENT_SPIDER_DEV")
    upstream = asset("SQL_AGENT_SPIDER_SCORER")
    tasks = load_tasks(root / "dev.json")
    assert len(tasks) == 1034 and len({t.question.db_id for t in tasks}) == 20
    task = tasks[0]
    db_id = task.question.db_id
    databases = Databases(root / "database", [db_id])
    settings = load_config(Path(__file__).parents[1] / "configs/environment.toml")
    scorer = SpiderScorer(Sandbox(databases, settings["execution"]))

    # Use the pinned reference implementation only on controlled SQL and local fixtures.
    for name in ("parse", "exec_eval"):
        spec = importlib.util.spec_from_file_location(name, upstream / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    for sql, expected in [(task.gold_sql, 1), ("SELECT 'wrong', 0", 0)]:
        trajectory = Trajectory(task.question.task_id, db_id, "test", [], final_sql=sql, status="submitted")
        official = module.eval_exec_match(str(databases.path(db_id)), sql.replace("value", "1"),
                                          task.gold_sql, False, False, False)
        actual = scorer(task, trajectory)["ex"].reward
        assert expected == actual == official


@pytest.mark.integration
def test_pinned_spider_tsa_real_variant_rejects_wrong_answer(settings):
    from helpers import asset
    from sql_agent_rl.environment.bird import Databases

    pytest.importorskip("sqlparse")
    root = asset("SQL_AGENT_SPIDER_DEV")
    task = load_tasks(root / "dev.json")[0]
    db_id = task.question.db_id
    databases = Databases(root / "database", [db_id])
    suite = SuiteDatabases(asset("SQL_AGENT_SPIDER_SUITE"), [db_id])
    scorer = SpiderScorer(Sandbox(databases, settings["execution"]), suite)
    trajectory = Trajectory(task.question.task_id, db_id, "test", [], final_sql="SELECT 'wrong', 0",
                            status="submitted")
    scores = scorer(task, trajectory)
    assert scores["ex"].reward == 0 and scores["tsa"].reward == 0


@pytest.mark.integration
@pytest.mark.mock
def test_spider_cli_separates_prediction_and_suite(school, tmp_path, monkeypatch):
    pytest.importorskip("sqlparse")
    from helpers import CharacterTemplate, answer, script
    from sql_agent_rl.evaluation import cli

    data = tmp_path / "dev.json"
    data.write_text(json.dumps([{"db_id": "school", "question": "List IDs.",
                                "query": "SELECT id FROM pupils ORDER BY id"}]))
    output = tmp_path / "result"
    template = CharacterTemplate()
    prompts = []
    monkeypatch.setattr(cli, "_generator", lambda *_: (
        template, script(template, [answer("submit_sql", "sql", "SELECT id FROM pupils ORDER BY id DESC")], prompts)))
    flags = ["--benchmark", "spider", "--tasks", str(data), "--databases", str(tmp_path),
             "--data-revision", "test", "--output", str(output)]
    cli.run([*flags, "--stage", "predict", "--model", "test", "--model-revision", "rev",
             "--tokenizer", "test", "--tokenizer-revision", template.revision])
    assert len(prompts) == 1 and "SELECT id FROM pupils" not in prompts[0]
    assert not (output / "metrics.json").exists()
    summary = cli.run([*flags, "--stage", "score"])
    assert set(summary["metrics"]) == {"ex"}
    assert summary["metrics"]["ex"]["accuracy"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        cli.run([*flags, "--stage", "score", "--test-suite", str(tmp_path)])


def test_suite_rejects_lost_snapshot_member(tmp_path):
    folder = tmp_path / "toy"
    folder.mkdir()
    for name in ("toy", "x", "y"):
        (folder / f"{name}.sqlite").write_bytes(b"fixture")
    suite = SuiteDatabases(tmp_path, ["toy"])
    (tmp_path / "files.json").write_text(json.dumps(suite.digests))
    (folder / "x.sqlite").unlink()
    with pytest.raises(ValueError, match="snapshot"):
        SuiteDatabases(tmp_path, ["toy"])
