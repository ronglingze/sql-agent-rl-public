import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from sql_agent_rl.environment.bird import Databases, load_tasks
from sql_agent_rl.environment.schema import SchemaCache


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_load_separates_question_from_reference(tmp_path, suffix):
    row = dict(db_id="school", question="Who?", evidence="first name", SQL="SELECT name FROM pupils")
    path = tmp_path / f"bird.{suffix}"
    path.write_text(json.dumps([row] if suffix == "json" else row))
    task, = load_tasks(path, "train")
    assert task.question.task_id == "bird-train-0"
    assert not hasattr(task.question, "gold_sql")
    assert task.gold_sql == row["SQL"]


def test_binding_rejects_unknown_ids_and_symlinks(school, tmp_path):
    with pytest.raises(KeyError):
        school.path("../school")
    with pytest.raises(ValueError):
        Databases(tmp_path, ["../school"])
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "other.sqlite").symlink_to(school.path("school"))
    with pytest.raises(ValueError, match="unexpected database path"):
        Databases(tmp_path, ["other"])


@pytest.mark.integration
def test_real_sqlite_mschema_and_cache(school, settings):
    cache = SchemaCache(school, settings["schema"], settings["execution"])
    assert cache.tables("school") == ("classes", "pupils")
    cache.warm("school")
    first = cache.get("school", ["PUPILS"])
    assert "# Table: classes" not in first
    assert "Primary Key" in first and "Pupil's given name" in first
    assert "pupils.class_id=classes.id" in first
    assert "Examples: [Ada, Bea, Cia]" in first and "Dee" not in first
    assert "Examples: [2000-01-01]" in first
    school.path("school").unlink()
    assert cache.get("school", ["pupils"]) == first


@pytest.mark.mock
def test_schema_locks_do_not_block_unrelated_databases():
    databases = SimpleNamespace(path=lambda db_id: db_id)
    schema = SchemaCache(databases, {}, {})
    entered, release = Event(), Event()

    def hold_first():
        with schema._locked("first", None):
            entered.set()
            assert release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(hold_first)
        try:
            assert entered.wait(5)
            with schema._locked("second", time.monotonic() + 1):
                pass
            with pytest.raises(TimeoutError):
                with schema._locked("first", time.monotonic()):
                    pytest.fail("same DB lock should be held by the first thread")
        finally:
            release.set()
        future.result(timeout=5)
