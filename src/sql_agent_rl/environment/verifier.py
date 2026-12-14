"""Backend EX scoring for training and BIRD Dev."""

import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

from ._bird.ex import execution_match
from .bird import Task
from .sandbox import QueryResult, Sandbox
from .tools import retry_environment


@dataclass(frozen=True)
class Verdict:
    reward: int | None
    reason: str
    prediction: QueryResult | None = None


def _reference_size(key, result):
    """Approximate retained Python object bytes, conservatively counting shared cells."""
    size = sys.getsizeof(key) + sum(map(sys.getsizeof, key)) + sys.getsizeof(result)
    size += sys.getsizeof(result.columns) + sum(map(sys.getsizeof, result.columns))
    size += sys.getsizeof(result.rows)
    size += sum(sys.getsizeof(row) + sum(map(sys.getsizeof, row)) for row in result.rows)
    return size


class Verifier:
    def __init__(self, sandbox: Sandbox, *, cache_entries=256, cache_bytes=None):
        self.sandbox = sandbox
        self.retries = sandbox.settings["environment_retries"]
        self._cache_entries = cache_entries
        self._cache_bytes = (sandbox.settings["max_result_bytes"] if cache_bytes is None else cache_bytes)
        if cache_entries < 0 or self._cache_bytes < 0:
            raise ValueError("reference cache limits must be nonnegative")
        self._references = OrderedDict()
        self._retained_bytes = 0
        self._cache_lock = Lock()
        # A bounded set of locks prevents a cache stampede without allocating a
        # lock for every task or holding the global cache lock during SQL.
        self._reference_locks = tuple(Lock() for _ in range(64))

    def _cached(self, key):
        with self._cache_lock:
            entry = self._references.get(key)
            if entry is not None:
                self._references.move_to_end(key)
                return entry[0]
        return None

    def _remember(self, key, result):
        if not self._cache_entries or not self._cache_bytes:
            return
        size = _reference_size(key, result)
        if size > self._cache_bytes:
            return
        with self._cache_lock:
            self._references[key] = result, size
            self._retained_bytes += size
            while (len(self._references) > self._cache_entries
                   or self._retained_bytes > self._cache_bytes):
                _, (_, evicted_size) = self._references.popitem(last=False)
                self._retained_bytes -= evicted_size

    def _reference(self, task, training, deadline):
        key = task.question.db_id, task.gold_sql, training
        if (cached := self._cached(key)) is not None:
            return cached
        lock = self._reference_locks[hash(key) % len(self._reference_locks)]
        acquired = (lock.acquire() if deadline is None else
                    lock.acquire(timeout=max(0, deadline - time.monotonic())))
        if not acquired:
            return QueryResult("environment_error", reason="reference_cache_wait_timeout")
        try:
            if (cached := self._cached(key)) is not None:
                return cached
            if deadline is not None and time.monotonic() >= deadline:
                return QueryResult("environment_error", reason="reference_cache_wait_timeout")
            gold = retry_environment(
                lambda: self.sandbox.execute(key[0], key[1], training=training, deadline=deadline),
                self.retries, deadline,
            )
            if gold.status == "ok":
                # Dev still executes the official prediction/Gold pair; only
                # the preflight validity check is cached for that split.
                self._remember(key, gold if training else QueryResult("ok"))
            return gold
        finally:
            lock.release()

    def score(self, task: Task, submission: str | None, *, training=False,
              deadline=None) -> Verdict:
        ref = self._reference(task, training, deadline)
        if ref.status == "environment_error" or (
            ref.status == "timeout" and deadline is not None and time.monotonic() >= deadline
        ):
            return Verdict(None, "reference_environment_error")
        if ref.status != "ok":
            return Verdict(None, f"invalid_reference:{ref.reason}")
        if training and not ref.rows:
            return Verdict(None, "invalid_reference:empty")
        if submission is None:
            return Verdict(0, "not_submitted")

        db_id = task.question.db_id
        if training:
            predicted = retry_environment(
                lambda: self.sandbox.execute(db_id, submission, training=True, deadline=deadline),
                self.retries, deadline,
            )
        else:
            pair = retry_environment(
                lambda: self.sandbox.pair(db_id, submission, task.gold_sql, deadline=deadline),
                self.retries, deadline,
            )
            predicted = pair[0]
            if predicted.reason == "gold_pair_timeout":
                return Verdict(0, "official_pair_timeout")
            if len(pair) == 2:
                ref = pair[1]
                if ref.status == "timeout":
                    return Verdict(0, "official_pair_timeout", predicted)
                if ref.status != "ok":
                    return Verdict(None, f"paired_reference:{ref.reason}", predicted)
        if predicted.status == "environment_error":
            return Verdict(None, "prediction_environment_error", predicted)
        if predicted.reason == "multiple_statements":
            return Verdict(0, "prediction:multiple_statements", predicted)
        if not training and predicted.status in {"restricted", "resource_limit"}:
            return Verdict(None, f"project_restriction:{predicted.reason}", predicted)
        if predicted.status != "ok":
            return Verdict(0, f"prediction:{predicted.reason}", predicted)
        reward = execution_match(predicted.rows, ref.rows)
        return Verdict(reward, "match" if reward else "mismatch", predicted)
