"""Build table-level M-Schema from trusted SQLite metadata and BIRD CSVs."""

import csv
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path

from ._mschema.m_schema import MSchema
from .bird import Databases


def _identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _descriptions(path: Path) -> dict[str, str]:
    if not path.is_file() or path.resolve() != path:
        return {}
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("cp1252", errors="replace")
    result = {}
    for row in csv.DictReader(content.splitlines(keepends=True)):
        fields = {key.strip().lower(): (value or "").strip()
                  for key, value in row.items() if key is not None}
        name = fields.get("original_column_name") or fields.get("column_name")
        if name:
            parts = (fields.get("column_description"), fields.get("value_description"))
            result[name.casefold()] = " ".join(dict.fromkeys(p for p in parts if p))
    return result


class SchemaCache:
    def __init__(self, databases: Databases, settings: dict, execution: dict):
        self.databases = databases
        self.settings = settings
        self.execution = execution
        self._tables = {}
        self._schema = {}
        self._db_locks = {}
        self._registry_lock = threading.Lock()

    @contextmanager
    def _locked(self, db_id, deadline):
        # A slow DISTINCT on one database must not block unrelated databases.
        # Validate the ID before registering a lock to keep the registry bounded.
        self.databases.path(db_id)
        with self._registry_lock:
            lock = self._db_locks.get(db_id)
            if lock is None:
                lock = self._db_locks[db_id] = threading.RLock()
        if deadline is None:
            acquired = lock.acquire()
        else:
            acquired = lock.acquire(timeout=max(0, deadline - time.monotonic()))
        if not acquired:
            raise TimeoutError("schema cache deadline")
        try:
            yield
        finally:
            lock.release()

    def _connect(self, db_id, trajectory_deadline):
        path = self.databases.path(db_id)
        deadline = time.monotonic() + self.execution["query_timeout_seconds"]
        if trajectory_deadline is not None:
            deadline = min(deadline, trajectory_deadline)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("schema query deadline")
        connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True,
                                     timeout=min(remaining, self.execution["connection_timeout_seconds"]))
        connection.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)
        connection.execute("PRAGMA trusted_schema=OFF")
        connection.execute("PRAGMA query_only=ON")
        return connection

    def tables(self, db_id: str, *, deadline=None) -> tuple[str, ...]:
        with self._locked(db_id, deadline):
            if db_id not in self._tables:
                with closing(self._connect(db_id, deadline)) as db:
                    rows = db.execute(
                        "SELECT name FROM pragma_table_list "
                        "WHERE schema='main' AND type IN ('table', 'view', 'virtual') "
                        "AND substr(name, 1, 7) <> 'sqlite_' ORDER BY name"
                    )
                    self._tables[db_id] = tuple(row[0] for row in rows)
            return self._tables[db_id]

    def _table(self, db_id, table, deadline):
        key = db_id, table
        if key in self._schema:
            return self._schema[key]
        descriptions = self.databases.path(db_id).parent / "database_description"
        # Use only a basename for metadata filenames.
        comments = _descriptions(descriptions / f"{table}.csv") if Path(table).name == table else {}
        model = MSchema(db_id)
        model.add_table(table)
        with closing(self._connect(db_id, deadline)) as db:
            columns = db.execute("SELECT name, type, pk FROM pragma_table_xinfo(?) WHERE hidden != 1",
                                 (table,)).fetchall()
            for name, kind, pk in columns:
                column = _identifier(name)
                # Bound example allocations and omit binary values.
                values = db.execute(
                    f"SELECT DISTINCT {column} FROM {_identifier(table)} WHERE {column} IS NOT NULL "
                    f"AND typeof({column}) != 'blob' AND length({column}) <= 4096 LIMIT ?",
                    (self.settings["collected_example_values"],),
                )
                model.add_field(table, name, kind, primary_key=bool(pk),
                                comment=comments.get(name.casefold(), ""),
                                examples=[row[0] for row in values])
            for seq, target, column, target_column in db.execute(
                'SELECT seq, "table", "from", "to" FROM pragma_foreign_key_list(?)', (table,)
            ):
                if target_column is None:
                    pk = db.execute("SELECT name FROM pragma_table_info(?) WHERE pk = ?",
                                    (target, seq + 1)).fetchone()
                    target_column = pk[0] if pk else None
                if target_column is not None:
                    model.add_foreign_key(table, column, None, target, target_column)
        block = model.single_table_mschema(table, example_num=self.settings["displayed_example_values"])
        keys = [f"{src}.{col}={target}.{dst}" for src, col, _, target, dst in model.foreign_keys]
        self._schema[key] = block, keys
        return self._schema[key]

    def get(self, db_id: str, tables: list[str], *, deadline=None) -> str:
        with self._locked(db_id, deadline):
            names = {name.casefold(): name for name in self.tables(db_id, deadline=deadline)}
            selected = [names[table.casefold()] for table in tables]
            blocks, keys = [], []
            for table in dict.fromkeys(selected):
                block, foreign_keys = self._table(db_id, table, deadline)
                blocks.append(block)
                keys.extend(foreign_keys)
            if keys:
                blocks.extend(["【Foreign keys】", *keys])
            return "\n".join([f"【DB_ID】 {db_id}", "【Schema】", *blocks])

    def warm(self, db_id: str) -> None:
        self.get(db_id, list(self.tables(db_id)))
