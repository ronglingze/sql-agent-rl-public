from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from threading import Barrier

import pytest

from sql_agent_rl.sft.data.components.draw_pool import (
    RolloutPool, validate_endpoint, validate_rollout_concurrency,
)

A = "http://127.0.0.1:8000/v1/completions"
B = "http://127.0.0.1:8001/v1/completions"


def test_shared_rollout_pool_preserves_context_and_order():
    scope = ContextVar("test_task")
    barrier = Barrier(16, timeout=10)
    with RolloutPool(16) as draws, ThreadPoolExecutor(max_workers=4) as tasks:
        def task(task_id):
            token = scope.set(task_id)
            try:
                def draw(index):
                    barrier.wait()
                    assert scope.get() == task_id
                    return index, task_id
                return draws.map(draw, range(4))
            finally:
                scope.reset(token)

        results = list(tasks.map(task, range(4)))
    assert results == [tuple((i, task) for i in range(4)) for task in range(4)]


def test_single_slot_released_after_exception():
    with RolloutPool(1) as draws:
        completed = []
        def fail(index):
            completed.append(index)
            if index == 0:
                raise RuntimeError("failed draw")
        with pytest.raises(RuntimeError, match="failed draw"):
            draws.map(fail, range(2))
        assert completed == [0, 1]
        assert draws.map(lambda i: i, range(2)) == (0, 1)


@pytest.mark.parametrize("value", [0, 65, True, 1.5])
def test_invalid_width(value):
    with pytest.raises(ValueError, match="max_concurrent_rollouts"):
        validate_rollout_concurrency(value)


@pytest.mark.parametrize("value", ["", f"{A},{A}", f"{A},{B}", f"{A},",
                                  "ftp://localhost/x", "http://user:secret@localhost/x",
                                  "http://localhost/v1/chat/completions"])
def test_invalid_endpoint(value):
    with pytest.raises(ValueError):
        validate_endpoint(value)


def test_single_endpoint():
    assert validate_endpoint(A) == A
