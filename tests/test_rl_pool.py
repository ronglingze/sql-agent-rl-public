import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.revisions import TRAIN_SHA256
from sql_agent_rl.rl.flywheel import pool


def fixtures():
    return {key: Task(Question(key, "train_db", "Count the items"), "BACKEND_SQL")
            for key in (f"bird-train-{i}" for i in range(4))}


def test_pool_metadata_does_not_contain_reference(monkeypatch):
    tasks = fixtures()
    monkeypatch.setattr(pool, "check_training_task",
                        lambda *args, **kwargs: SimpleNamespace(eligible=True, prompt_tokens=10))
    rows, counts = pool.pool_rows(tasks.values(), SimpleNamespace(verifier=None, template=None))
    assert set(counts) == set(tasks)
    assert "BACKEND_SQL" not in json.dumps(rows)
    assert rows[0]["extra_info"] == {"index": 0, "task_id": "bird-train-0"}
    assert rows[0]["agent_name"] == pool.AGENT_NAME


def test_pool_rejects_holdout_and_sft_overlap(monkeypatch):
    tasks = fixtures()
    monkeypatch.setattr(pool, "pinned_train_tasks", lambda _: tasks)
    assert pool.select_tasks(Path("source"), list(tasks), {"bird-train-5"}) == list(tasks.values())
    with pytest.raises(ValueError, match="overlap"):
        pool.select_tasks(Path("source"), list(tasks), {"bird-train-0"})
    with pytest.raises(ValueError, match="Train DB training partition"):
        pool.select_tasks(Path("source"), [*list(tasks)[:3], "bird-dev-0"], set())


def test_pool_rejects_changed_artifacts_and_unpinned_train(tmp_path):
    (tmp_path / "tasks.parquet").write_bytes(b"bad")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"kind": "bird_train_dapo_smoke", "split": "train",
                                    "train_sha256": TRAIN_SHA256, "parquet_sha256": "wrong"}))
    with pytest.raises(ValueError, match="parquet digest mismatch"):
        pool.load_pool(manifest)
    with pytest.raises(ValueError, match="pinned BIRD Train"):
        pool.pinned_train_tasks(manifest)


def test_parallel_preflight_preserves_order_skips_and_first_failure(monkeypatch):
    from threading import Barrier

    tasks = fixtures()
    evaluator = SimpleNamespace(verifier=None, template=None)

    def preflight(task, *_args, **_kwargs):
        index = int(task.question.task_id.rsplit("-", 1)[-1])
        return SimpleNamespace(eligible=index not in {1, 3}, prompt_tokens=index + 10, reason="test_skip")

    monkeypatch.setattr(pool, "check_training_task", preflight)
    serial = pool.pool_rows(iter(tasks.values()), evaluator, skip_ineligible=True)
    barrier = Barrier(len(tasks))

    def parallel(task, *args, **kwargs):
        barrier.wait(timeout=5)
        return preflight(task, *args, **kwargs)

    monkeypatch.setattr(pool, "check_training_task", parallel)
    assert pool.pool_rows(iter(tasks.values()), evaluator, skip_ineligible=True, workers=4) == serial
    assert list(serial[1]) == ["bird-train-0", "bird-train-2"]
    assert [row["extra_info"]["index"] for row in serial[0]] == [0, 1]
    with pytest.raises(ValueError, match="bird-train-1 failed.*test_skip"):
        pool.pool_rows(iter(tasks.values()), evaluator, workers=4)
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            pool.pool_rows(iter(tasks.values()), evaluator, workers=invalid)


def test_preflight_more_than_four_workers_and_progress(monkeypatch):
    from threading import Barrier, Lock

    tasks = [Task(Question(f"bird-train-{i}", "train_db", "Count the items"), "BACKEND_SQL")
             for i in range(8)]
    evaluator = SimpleNamespace(verifier=None, template=None)
    barrier = Barrier(8)
    completed = {}
    lock = Lock()

    def preflight(task, *_args, **_kwargs):
        barrier.wait(timeout=5)
        i = int(task.question.task_id.rsplit("-", 1)[-1])
        return SimpleNamespace(eligible=i % 2 == 0, prompt_tokens=i + 10, reason="test")

    def progress(task, result):
        with lock:
            assert task.question.task_id not in completed
            completed[task.question.task_id] = result.eligible

    monkeypatch.setattr(pool, "check_training_task", preflight)
    rows, counts = pool.pool_rows(tasks, evaluator, skip_ineligible=True,
                                  workers=8, on_checked=progress)
    assert completed == {f"bird-train-{i}": i % 2 == 0 for i in range(8)}
    assert list(counts) == [f"bird-train-{i}" for i in range(0, 8, 2)]
    assert [row["extra_info"]["index"] for row in rows] == list(range(4))
