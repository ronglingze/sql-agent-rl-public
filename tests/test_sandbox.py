import multiprocessing
from concurrent.futures import ThreadPoolExecutor

import pytest

from sql_agent_rl.environment.sandbox import Sandbox

pytestmark = pytest.mark.integration


@pytest.fixture
def sandbox(school, settings):
    return Sandbox(school, settings["execution"])


def test_executes_cte_and_returns_typed_full_result(sandbox):
    output = sandbox.execute("school", """
        WITH chosen AS (SELECT name FROM pupils WHERE id <= 2)
        SELECT name, X'CAFE', NULL FROM chosen ORDER BY name;
    """)
    assert output.status == "ok", output.reason
    assert output.rows == (("Ada", b"\xca\xfe", None), ("Bea", b"\xca\xfe", None))


@pytest.mark.parametrize("sql", [
    "DELETE FROM pupils", "ATTACH DATABASE ':memory:' AS other", "PRAGMA query_only=OFF",
    "SELECT 1; SELECT 2", "SELECT load_extension('any')", "SELECT * FROM pragma_database_list",
])
def test_disallowed_sql(sandbox, sql):
    assert sandbox.execute("school", sql).status == "restricted"
    # Verify the attempted write had no effect. Other cases are independently
    # checked for rejection; worker recovery has its own dedicated tests.
    if sql == "DELETE FROM pupils":
        assert sandbox.execute("school", "SELECT count(*) FROM pupils").rows == ((4,),)


def test_deadline_and_worker_recovery(school, settings):
    settings["execution"].update(workers=2, query_timeout_seconds=0.15)
    sandbox = Sandbox(school, settings["execution"])
    slow = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT MAX(x) FROM n"
    before = {child.pid for child in multiprocessing.active_children()}
    assert sandbox.execute("school", slow).status == "timeout"
    assert {child.pid for child in multiprocessing.active_children()} == before
    # Keep the deliberate timeout short, but give recovery queries time to
    # start and queue their separate workers on a shared machine.
    settings["execution"]["query_timeout_seconds"] = 1
    with ThreadPoolExecutor(4) as pool:
        counts = list(pool.map(lambda _: sandbox.execute("school", "SELECT count(*) FROM pupils"), range(8)))
    assert all(item.rows == ((4,),) for item in counts)


@pytest.mark.mock
def test_early_join_does_not_turn_worker_exit_into_query_timeout(sandbox, monkeypatch):
    from unittest.mock import Mock

    worker = Mock(exitcode=17)
    # Concurrent child cleanup can publish the exit status after join returns.
    worker.is_alive.side_effect = lambda: worker.join.call_count < 2

    def process(*, target, args):
        ready = args[2]
        worker.start.side_effect = ready.set
        return worker

    monkeypatch.setattr(sandbox._context, "Process", process)
    result = sandbox.execute("school", "SELECT 1")
    assert (result.status, result.reason) == ("environment_error", "worker_exit")
    worker.terminate.assert_not_called()


def test_row_and_byte_limits_do_not_return_partial_result(sandbox):
    sandbox.settings["max_result_rows"] = 2
    output = sandbox.execute("school", "SELECT name FROM pupils")
    assert (output.status, output.rows) == ("resource_limit", ())
    sandbox.settings["max_result_bytes"] = 10000
    output = sandbox.execute("school", "SELECT zeroblob(1000000)")
    assert (output.status, output.rows) == ("resource_limit", ())


def test_runtime_failures_are_distinct(sandbox):
    assert sandbox.execute("school", "SELECT missing FROM pupils").status == "sql_error"
    assert sandbox.execute("school", "SELECT datetime('n'||'ow')", training=True).status == "unstable"
    assert sandbox.execute("school", "SELECT random()", training=True).status == "unstable"
    assert sandbox.execute("school", "SELECT date(birthday) FROM pupils", training=True).status == "ok"
    sandbox.databases.path("school").unlink()
    assert sandbox.execute("school", "SELECT 1").status == "environment_error"


def _probe_landlock(database, other, sink):
    from sql_agent_rl.environment.sandbox import _restrict_files

    with sink.open("w") as report:
        _restrict_files(database)
        with database.open("rb") as stream:
            assert stream.read(16) == b"SQLite format 3\x00"
        for path, mode in ((other, "rb"), (database, "r+b")):
            try:
                with path.open(mode):
                    pass
            except PermissionError:
                report.write("denied\n")


def test_worker_filesystem_only_allows_bound_database(school, tmp_path):
    secret = tmp_path / "other"
    secret.write_text("unrelated")
    report = tmp_path / "report"
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=_probe_landlock, args=(school.path("school"), secret, report))
    process.start()
    try:
        process.join(5)
        if process.is_alive():
            pytest.fail("filesystem probe exceeded its deadline")
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join(2)
        process.close()
    assert report.read_text() == "denied\ndenied\n"


def _exit_before_reporting(*_):
    import os

    os._exit(17)


@pytest.mark.mock
def test_abnormal_worker_is_classified_and_replaced(sandbox, monkeypatch):
    from sql_agent_rl.environment import sandbox as implementation

    with monkeypatch.context() as patch:
        patch.setattr(implementation, "_worker", _exit_before_reporting)
        result = sandbox.execute("school", "SELECT 1")
        assert result.status == "environment_error" and result.reason == "worker_exit"
    assert sandbox.execute("school", "SELECT 1").rows == ((1,),)


def test_preview_retains_head_but_counts_and_checks_all_rows(sandbox):
    sandbox.settings["preview_rows"] = 2
    sql = "SELECT id FROM pupils ORDER BY id"
    preview = sandbox.preview("school", sql)
    assert preview.status == "ok"
    assert preview.rows == ((1,), (2,)) and preview.total_rows == 4
    full = sandbox.execute("school", sql)
    assert full.rows == ((1,), (2,), (3,), (4,))
    assert full.total_rows is None
    sandbox.settings["max_result_rows"] = 3
    limited = sandbox.preview("school", sql)
    assert (limited.status, limited.rows) == ("resource_limit", ())


def test_queue_and_dispatch_deadlines_are_environment_errors(sandbox):
    import time

    for _ in range(sandbox.settings["workers"]):
        assert sandbox._slots.acquire(blocking=False)
    try:
        result = sandbox.execute("school", "SELECT 1", deadline=time.monotonic())
        assert (result.status, result.reason) == ("environment_error", "worker_queue_timeout")
    finally:
        for _ in range(sandbox.settings["workers"]):
            sandbox._slots.release()
    result = sandbox.execute("school", "SELECT 1", deadline=time.monotonic() - 1)
    assert (result.status, result.reason) == ("environment_error", "worker_dispatch_deadline")
