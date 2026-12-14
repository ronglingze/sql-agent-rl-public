import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.environment.sandbox import QueryResult
from sql_agent_rl.environment.tools import Environment, ToolResult, feedback
from sql_agent_rl.environment.verifier import Verifier


@pytest.fixture
def environment(school, settings):
    return Environment(school, settings)


@pytest.fixture
def question():
    return Question("test-1", "school", "List the given names.", "Use pupils.")


@pytest.mark.integration
def test_four_tools_and_structured_errors(environment, question):
    assert environment.call(question, "list_tables", {}).data == {"tables": ["classes", "pupils"]}
    assert "Primary Key" in environment.call(question, "get_schema", {"tables": ["pupils"]}).data["schema"]
    assert environment.call(question, "get_schema", {"tables": ["absent"]}).data["error"] == "unknown_table"
    assert environment.call(question, "get_schema", {"tables": "pupils"}).data["error"] == "invalid_tables_argument"
    assert environment.call(question, "unknown", {}).data["error"] == "unknown_tool"
    assert environment.call(question, "list_tables", {"db_id": "secret"}).data["error"] == "invalid_arguments"
    assert environment.call(question, "submit_sql", {"sql": "  "}).data["error"] == "invalid_sql_argument"
    assert environment.call(question, "submit_sql", {"sql": "SELECT 1"}).submission == "SELECT 1"
    result = environment.call(question, "execute_sql", {"sql": "SELECT absent FROM pupils"})
    assert result.data["error"] == "sql_error"


@pytest.mark.integration
def test_preview_only_tracks_complete_visible_cells(environment, question):
    result = environment.call(question, "execute_sql",
                              {"sql": "SELECT name, zeroblob(1024) AS large FROM pupils ORDER BY id"})
    content, visible = feedback(result, 2, 2, lambda text: len(text) <= 1500)
    assert len(result.query.rows) == 4
    data = json.loads(content)
    assert data["truncated"] and data["remaining_tool_turns"] == 2
    assert len(data["rows"]) == 1
    assert visible == [{"row": 0, "column": 0, "value": "Ada"}]
    content, visible = feedback(result, 0, 2, lambda text: len(text) < 80)
    assert json.loads(content)["truncated"] and visible == []


@pytest.mark.integration
def test_ex_set_comparison_and_dev_empty_gold(environment, question):
    verifier = Verifier(environment.sandbox)
    task = Task(question, "SELECT id, name FROM pupils")
    assert verifier.score(task, "SELECT id, name FROM pupils UNION ALL SELECT id, name FROM pupils"
                                " ORDER BY id DESC", training=True).reward == 1
    assert verifier.score(task, "SELECT name, id FROM pupils").reward == 0
    assert verifier.score(task, None).reason == "not_submitted"
    empty = Task(question, "SELECT id FROM pupils WHERE 0")
    assert verifier.score(empty, "SELECT name FROM pupils WHERE 0").reward == 1
    assert verifier.score(empty, "SELECT id FROM pupils WHERE 0", training=True).reward is None


@pytest.mark.integration
def test_infrastructure_invalid_gold_and_dev_restrictions(environment, question):
    verifier = Verifier(environment.sandbox)
    task = Task(question, "SELECT id FROM pupils WHERE id=1")
    assert verifier.score(task, "SELECT absent FROM pupils").reward == 0
    assert verifier.score(task, "SELCT id FROM pupils").reward == 0
    assert verifier.score(task, "SELECT 1; SELECT 2").reward == 0
    limit = environment.sandbox.settings
    limit["max_result_rows"] = 1
    assert verifier.score(task, "SELECT id FROM pupils").reason == "project_restriction:result_limit"
    assert verifier.score(task, "SELECT id FROM pupils", training=True).reward == 0
    assert verifier.score(Task(question, "SELECT bad_gold FROM pupils"), "SELECT 1").reason.startswith(
        "invalid_reference:"
    )
    assert verifier.score(Task(question, "SELECT random()"), "SELECT 1", training=True).reason == (
        "invalid_reference:volatile_query"
    )
    environment.sandbox.databases.path("school").unlink()
    verdict = verifier.score(task, "SELECT 1", training=True)
    assert verdict.reward is None and "environment_error" in verdict.reason


@pytest.mark.integration
def test_preview_marks_unretained_rows_as_truncated(environment, question):
    environment.sandbox.settings["preview_rows"] = 2
    result = environment.call(question, "execute_sql", {"sql": "SELECT id FROM pupils ORDER BY id"})
    assert result.query.rows == ((1,), (2,))
    assert result.query.total_rows == 4
    content, visible = feedback(result, 1, 2, lambda _: True)
    assert json.loads(content)["truncated"] is True
    assert [cell["value"] for cell in visible] == [1, 2]
    task = Task(question, "SELECT id FROM pupils")
    assert Verifier(environment.sandbox).score(task, "SELECT id FROM pupils", training=True).reward == 1


@pytest.mark.integration
def test_reference_queue_timeout_is_not_invalid_gold(environment, question):
    sandbox = environment.sandbox
    for _ in range(sandbox.settings["workers"]):
        assert sandbox._slots.acquire(blocking=False)
    try:
        verdict = Verifier(sandbox).score(Task(question, "SELECT 1"), "SELECT 1",
                                         training=True, deadline=time.monotonic() + 0.1)
        assert (verdict.reward, verdict.reason) == (None, "reference_environment_error")
    finally:
        for _ in range(sandbox.settings["workers"]):
            sandbox._slots.release()


def test_preview_reuses_accepted_prefix_and_keeps_visible_cells():
    query = QueryResult("ok", ("value",), (("a",), ("b",), ("c",)), total_rows=4)
    seen = []

    def fits(content):
        seen.append(content)
        return len(json.loads(content)["rows"]) <= 2

    content, visible = feedback(ToolResult({}, query=query), 1, 3, fits)
    assert [len(json.loads(candidate)["rows"]) for candidate in seen] == [1, 2, 3]
    assert json.loads(content) == {
        "columns": ["value"], "rows": [["a"], ["b"]],
        "remaining_tool_turns": 1, "truncated": True,
    }
    assert visible == [
        {"row": 0, "column": 0, "value": "a"},
        {"row": 1, "column": 0, "value": "b"},
    ]


def test_preview_reuses_full_result_and_excludes_truncated_cells():
    query = QueryResult("ok", ("id", "value"), ((1, "x" * 513), (2, "<tool_call>")))
    seen = []
    content, visible = feedback(ToolResult({}, query=query), 0, 30,
                                lambda value: seen.append(value) or True)
    assert len(seen) == 2
    assert json.loads(content)["truncated"] is True
    assert json.loads(content)["rows"][0][1] == {"prefix": "x" * 512, "truncated": True}
    assert "<tool_call>" not in content
    assert visible == [
        {"row": 0, "column": 0, "value": 1},
        {"row": 1, "column": 0, "value": 2},
        {"row": 1, "column": 1, "value": "<tool_call>"},
    ]


def _task(sql="SELECT 1"):
    return Task(Question("test", "db", "Question"), sql)


def _sandbox(execute):
    return SimpleNamespace(settings={"environment_retries": 0, "max_result_bytes": 65536},
                           execute=execute)


@pytest.mark.mock
def test_concurrent_gold_requests_share_one_reference():
    started, release = Event(), Event()
    calls = []

    def execute(db_id, sql, **kwargs):
        calls.append(sql)
        started.set()
        assert release.wait(5)
        return QueryResult("ok", ("id",), ((1,),))

    verifier = Verifier(_sandbox(execute))
    task = _task()
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(verifier.score, task, None, training=True)
        try:
            assert started.wait(5)
            second = pool.submit(verifier.score, task, None, training=True)
            expired = verifier.score(task, None, training=True, deadline=time.monotonic())
            assert (expired.reward, expired.reason) == (None, "reference_environment_error")
        finally:
            release.set()
        assert first.result(timeout=5).reason == "not_submitted"
        assert second.result(timeout=5).reason == "not_submitted"
    assert calls == ["SELECT 1"]


@pytest.mark.mock
def test_reference_cache_entry_and_byte_limits():
    calls = []

    def execute(db_id, sql, **kwargs):
        calls.append(sql)
        return QueryResult("ok", ("id",), ((1,),))

    sandbox = _sandbox(execute)
    verifier = Verifier(sandbox, cache_entries=2)
    for sql in ("a", "b", "a", "c", "b"):
        assert verifier.score(_task(sql), None, training=True).reason == "not_submitted"
    assert calls == ["a", "b", "c", "b"]
    assert len(verifier._references) == 2
    assert 0 < verifier._retained_bytes <= verifier._cache_bytes
    calls.clear()
    verifier = Verifier(sandbox, cache_bytes=1)
    for _ in range(2):
        verifier.score(_task(), None, training=True)
    assert calls == ["SELECT 1", "SELECT 1"]
    assert not verifier._references and verifier._retained_bytes == 0


@pytest.mark.mock
def test_failed_reference_is_not_cached():
    responses = iter((QueryResult("environment_error", reason="worker_exit"),
                      QueryResult("ok", ("id",), ((1,),))))
    verifier = Verifier(_sandbox(lambda *args, **kwargs: next(responses)))
    assert verifier.score(_task(), None, training=True).reason == "reference_environment_error"
    assert verifier.score(_task(), None, training=True).reason == "not_submitted"
