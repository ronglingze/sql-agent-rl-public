"""Bounded SQLite execution using disposable Linux workers."""

import ctypes
import math
import multiprocessing
import os
import pickle
import platform
import resource
import signal
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from sqlglot import Dialect, errors, exp, parse

from .bird import Databases

Cell = int | float | str | bytes | None
Status = Literal["ok", "sql_error", "timeout", "resource_limit", "restricted",
                 "unstable", "environment_error"]


@dataclass(frozen=True)
class QueryResult:
    status: Status
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[Cell, ...], ...] = ()
    reason: str = ""
    total_rows: int | None = None  # Present only for bounded previews.


def _restrict_files(path: Path) -> None:
    # UAPI syscall numbers are shared by the supported x86_64/aarch64 hosts.
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise OSError("SQL workers require Linux x86_64/aarch64 with Landlock")
    libc = ctypes.CDLL(None, use_errno=True)

    def checked(result):
        if result < 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        return result

    create, add, restrict = 444, 445, 446
    abi = checked(libc.syscall(create, None, 0, 1))
    read_file = 1 << 2
    # ABI 1 filesystem access bits, plus REFER and TRUNCATE where supported.
    mask = (1 << (13 if abi == 1 else 14 if abi == 2 else 15)) - 1
    rules = ctypes.c_uint64(mask)

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("parent", ctypes.c_int32)]

    rule_fd = checked(libc.syscall(create, ctypes.byref(rules), ctypes.sizeof(rules), 0))
    try:
        db_fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = PathRule(read_file, db_fd)
            checked(libc.syscall(add, rule_fd, 1, ctypes.byref(rule), 0))
        finally:
            os.close(db_fd)
        checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall(restrict, rule_fd, 0))
    finally:
        os.close(rule_fd)


_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
            sqlite3.SQLITE_RECURSIVE}
_BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "fts3_tokenizer"}
_VOLATILE = {"random", "randomblob", "current_date", "current_time", "current_timestamp"}


def _query(db, sql, limits, training, unstable, preview_rows=None) -> QueryResult:
    denied = False

    def authorize(action, name, arg, _database, _source):
        nonlocal denied
        if action == sqlite3.SQLITE_FUNCTION:
            function = (arg or "").lower()
            if function in _BLOCKED_FUNCTIONS:
                denied = True
                return sqlite3.SQLITE_DENY
            if training and function in _VOLATILE:
                unstable[0] = True
                return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and (name or "").lower().startswith("pragma_"):
            denied = True
            return sqlite3.SQLITE_DENY
        if action not in _ALLOWED:
            denied = True
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    db.set_authorizer(authorize)
    try:
        try:
            statements = [node for node in parse(sql, read="sqlite")
                          if node is not None and not isinstance(node, exp.Semicolon)]
        except (errors.SqlglotError, RecursionError):
            statements = []
        if len(statements) != 1 or not isinstance(statements[0], (exp.Query, exp.Values)):
            # Prepare only, under the same authorizer. This distinguishes SQL
            # syntax errors from valid SQLite constructs blocked by the policy.
            db.execute("EXPLAIN " + sql)
            return QueryResult("restricted", reason="single_read_only_query_required")
        cursor = db.execute(sql)
        columns = tuple(column[0] for column in cursor.description)
        rows = []
        row_count = 0
        total = len(pickle.dumps(columns))
        if total > limits["max_result_bytes"]:
            return QueryResult("resource_limit", reason="result_limit")
        while batch := cursor.fetchmany(16):
            for row in batch:
                total += len(pickle.dumps(row))
                if total > limits["max_result_bytes"] or row_count == limits["max_result_rows"]:
                    return QueryResult("resource_limit", reason="result_limit")
                row_count += 1
                if preview_rows is None or len(rows) < preview_rows:
                    rows.append(row)
        return QueryResult("ok", columns, tuple(rows),
                           total_rows=row_count if preview_rows is not None else None)
    except MemoryError:
        return QueryResult("resource_limit", reason="worker_memory")
    except sqlite3.Error as exc:
        code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        if unstable[0]:
            return QueryResult("unstable", reason="volatile_query")
        if code == sqlite3.SQLITE_INTERRUPT:
            return QueryResult("timeout", reason="query_timeout")
        if code in {sqlite3.SQLITE_NOMEM, sqlite3.SQLITE_TOOBIG}:
            return QueryResult("resource_limit", reason="sqlite_limit")
        if code in {sqlite3.SQLITE_IOERR, sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB,
                    sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            return QueryResult("environment_error", reason="sqlite_access")
        if denied or code in {sqlite3.SQLITE_AUTH, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_PERM}:
            return QueryResult("restricted", reason="sqlite_authorizer")
        if len(statements) > 1:
            return QueryResult("restricted", reason="multiple_statements")
        return QueryResult("sql_error", reason=str(exc))


def _guard_dates(db, calendar, unstable):
    def evaluate(name, args):
        date_args = args[1:] if name == "strftime" else args
        normalized = [arg.strip().lower() if isinstance(arg, str) else arg for arg in date_args]
        times = normalized if name == "timediff" else normalized[:1]
        if (not times or any(arg in {"now", "subsec", "subsecond"} for arg in times)
                or any(arg in {"localtime", "utc"} for arg in normalized[1:])):
            unstable[0] = True
            raise ValueError("unstable datetime")
        placeholders = ",".join("?" for _ in args)
        return calendar.execute(f"SELECT {name}({placeholders})", args).fetchone()[0]

    for name in ("date", "time", "datetime", "julianday", "unixepoch", "strftime", "timediff"):
        db.create_function(name, -1, lambda *args, name=name: evaluate(name, args))


def _worker(path, spool, ready, progress, statements, limits, timeout, training, preview_rows):
    with spool.open("wb") as output:
        try:
            resource.setrlimit(resource.RLIMIT_AS, (limits["worker_address_space_bytes"],) * 2)
            cpu = max(1, math.ceil(timeout))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
            # Load the SQLite dialect before confining file access.
            Dialect.get_or_raise("sqlite")
            # SQL workers never initialize Ray.
            import atexit
            import sys

            ray = sys.modules.get("ray")
            if ray is not None and not ray.is_initialized():
                atexit.unregister(ray.shutdown)

            _restrict_files(path)
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True,
                                         timeout=limits["connection_timeout_seconds"])) as db, \
                    closing(sqlite3.connect(":memory:")) as calendar:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA query_only=ON")
                db.execute("PRAGMA temp_store=MEMORY")
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, limits["max_result_bytes"])
                unstable = [False]
                if training:
                    _guard_dates(db, calendar, unstable)
                deadline = time.monotonic() + timeout
                db.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)
                ready.set()
                results = []
                for sql in statements:
                    result = _query(db, sql, limits, training, unstable, preview_rows)
                    results.append(result)
                    progress.value = len(results)
                    if result.status != "ok":
                        break
        except (OSError, sqlite3.Error, ValueError, MemoryError):
            results = [QueryResult("environment_error", reason="worker_setup")]
        pickle.dump(tuple(results), output, protocol=5)


class Sandbox:
    """A fixed-size pool of slots, each running one isolated job at a time."""

    def __init__(self, databases: Databases, settings: dict):
        self.databases = databases
        self.settings = settings
        self._context = multiprocessing.get_context("spawn")
        self._slots = threading.BoundedSemaphore(settings["workers"])

    def execute(self, db_id: str, sql: str, *, training=False, deadline=None) -> QueryResult:
        return self._run(db_id, (sql,), training, deadline)[0]

    def preview(self, db_id: str, sql: str, *, training=False, deadline=None) -> QueryResult:
        """Retain only visible head rows, but check limits against the full query."""
        return self._run(db_id, (sql,), training, deadline,
                         preview_rows=self.settings["preview_rows"])[0]

    def pair(self, db_id: str, prediction: str, gold: str, *, deadline=None) -> tuple[QueryResult, ...]:
        return self._run(db_id, (prediction, gold), False, deadline)

    def _run(self, db_id, statements, training, deadline, *, preview_rows=None):
        try:
            path = self.databases.path(db_id)
        except KeyError:
            return (QueryResult("environment_error", reason="unbound_database"),)
        wait = None if deadline is None else max(0, deadline - time.monotonic())
        if not self._slots.acquire(timeout=wait):
            return (QueryResult("environment_error", reason="worker_queue_timeout"),)
        try:
            return self._spawn(path, statements, training, deadline, preview_rows)
        except OSError:
            return (QueryResult("environment_error", reason="worker_infrastructure"),)
        finally:
            self._slots.release()

    def _spawn(self, path, statements, training, deadline, preview_rows):
        settings = self.settings
        timeout = settings["query_timeout_seconds"]
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
        if timeout <= 0:
            return (QueryResult("environment_error", reason="worker_dispatch_deadline"),)
        with tempfile.TemporaryDirectory(prefix="sql-agent-worker-") as directory:
            spool = Path(directory) / "result"
            ready = self._context.Event()
            progress = self._context.RawValue("i", 0)
            worker = self._context.Process(target=_worker, args=(
                path, spool, ready, progress, statements, settings, timeout, training, preview_rows))
            try:
                worker.start()
            except OSError:
                worker.close()
                return (QueryResult("environment_error", reason="worker_start"),)
            try:
                startup_end = time.monotonic() + settings["connection_timeout_seconds"]
                if deadline is not None:
                    startup_end = min(startup_end, deadline)
                while worker.is_alive() and not ready.is_set() and time.monotonic() < startup_end:
                    worker.join(0.01)
                end = time.monotonic() + timeout + 0.1
                if deadline is not None:
                    end = min(end, deadline)
                if ready.is_set():
                    # Concurrent spawn cleanup can reap the child before join()
                    # observes its exit code. Keep the original absolute deadline.
                    while worker.is_alive() and (remaining := end - time.monotonic()) > 0:
                        worker.join(remaining)
                if worker.is_alive():
                    if not ready.is_set():
                        return (QueryResult("environment_error", reason="worker_start_timeout"),)
                    reason = "gold_pair_timeout" if progress.value == 1 and len(statements) == 2 else "query_timeout"
                    return (QueryResult("timeout", reason=reason),)
                if worker.exitcode == -signal.SIGXCPU:
                    reason = "gold_pair_timeout" if progress.value == 1 and len(statements) == 2 else "worker_cpu_timeout"
                    return (QueryResult("timeout", reason=reason),)
                if worker.exitcode:
                    return (QueryResult("environment_error", reason="worker_exit"),)
                with spool.open("rb") as stream:
                    return pickle.load(stream)  # Private directory, written only by this worker.
            except (OSError, EOFError, pickle.UnpicklingError):
                return (QueryResult("environment_error", reason="worker_result"),)
            finally:
                if worker.is_alive():
                    worker.terminate()
                    worker.join(settings["terminate_wait_seconds"])
                if worker.is_alive():
                    worker.kill()
                    worker.join(settings["kill_wait_seconds"])
                if not worker.is_alive():
                    worker.close()
