"""The model-visible tool contract and structured result previews."""

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from typing import Callable

from .bird import Databases, Question
from .sandbox import Cell, QueryResult, Sandbox
from .schema import SchemaCache

TOOL_VERSION = "sql-environment-v1"
SYSTEM_PROMPT = (
    "You are an expert Text-to-SQL agent. Your goal is to generate a correct read-only SQLite query "
    "that answers the user's question.\n\n"
    "- Use the available tools to explore relevant tables, columns, relationships, and data values.\n"
    "- Interpret the question and evidence carefully. Do not invent database information.\n"
    "- Test and refine your SQL using actual execution feedback. Avoid redundant exploration.\n"
    "- Return only the columns requested by the question.\n"
    "- Call one tool per turn.\n"
    "- Submit your final query using submit_sql. If remaining_tool_turns is 0, submit on your next turn."
)

_TOOL_SPECS = {
    "list_tables": ("List the tables in the assigned database.", {}),
    "get_schema": ("Get M-Schema for the selected tables.",
                   {"tables": {"type": "array", "items": {"type": "string"}}}),
    "execute_sql": ("Run a read-only SQLite query and preview its results.", {"sql": {"type": "string"}}),
    "submit_sql": ("Submit your final read-only SQLite query.", {"sql": {"type": "string"}}),
}
TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties), "additionalProperties": False},
    }}
    for name, (description, properties) in _TOOL_SPECS.items()
]


@dataclass(frozen=True)
class ToolResult:
    data: dict
    query: QueryResult | None = None
    submission: str | None = None
    environment_error: bool = False


def retry_environment(call, retries, deadline=None):
    for _ in range(retries + 1):
        result = call()
        first = result if isinstance(result, QueryResult) else result[0]
        if first.status != "environment_error" and (
            isinstance(result, QueryResult) or all(item.status != "environment_error" for item in result)
        ):
            break
        if deadline is not None and time.monotonic() >= deadline:
            break
    return result


class Environment:
    def __init__(self, databases: Databases, config: dict):
        self.config = config
        self.schema = SchemaCache(databases, config["schema"], config["execution"])
        self.sandbox = Sandbox(databases, config["execution"])

    def call(self, question: Question, name: str, arguments: dict, *, training=False,
             deadline=None) -> ToolResult:
        if name not in _TOOL_SPECS:
            return ToolResult({"error": "unknown_tool"})
        if not isinstance(arguments, dict) or arguments.keys() != _TOOL_SPECS[name][1].keys():
            return ToolResult({"error": "invalid_arguments"})
        if name in {"execute_sql", "submit_sql"}:
            sql = arguments["sql"]
            if not isinstance(sql, str) or not sql.strip():
                return ToolResult({"error": "invalid_sql_argument"})
            if name == "submit_sql":
                return ToolResult({}, submission=sql)
            result = retry_environment(
                lambda: self.sandbox.preview(question.db_id, sql, training=training, deadline=deadline),
                self.config["execution"]["environment_retries"], deadline,
            )
            if result.status == "environment_error":
                return ToolResult({"error": "environment_error"}, query=result, environment_error=True)
            if result.status != "ok":
                return ToolResult({"error": result.status, "detail": result.reason}, query=result)
            return ToolResult({}, query=result)

        tables = arguments.get("tables")
        if name == "get_schema" and (not isinstance(tables, list) or not tables or
                                     any(not isinstance(table, str) or not table for table in tables)):
            return ToolResult({"error": "invalid_tables_argument"})
        for _ in range(self.config["execution"]["environment_retries"] + 1):
            try:
                available = self.schema.tables(question.db_id, deadline=deadline)
                if name == "list_tables":
                    return ToolResult({"tables": list(available)})
                if set(map(str.casefold, tables)) - set(map(str.casefold, available)):
                    return ToolResult({"error": "unknown_table"})
                return ToolResult({"schema": self.schema.get(question.db_id, tables, deadline=deadline)})
            except KeyError:
                break
            except (sqlite3.Error, OSError):
                if deadline is not None and time.monotonic() >= deadline:
                    break
        return ToolResult({"error": "environment_error"}, environment_error=True)


def json_cell(value: Cell):
    if isinstance(value, bytes):
        return {"blob_hex": value.hex()}
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": str(value)}
    return value


def feedback(result: ToolResult, remaining_turns: int, max_rows: int,
             fits: Callable[[str], bool]) -> tuple[str | None, list[dict]]:
    """Find a legal preview and report only complete displayed cells."""
    metadata = {"remaining_tool_turns": remaining_turns}

    def encode(data, truncated=False):
        payload = json.dumps(data | metadata | {"truncated": truncated}, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":"))
        return payload.replace("<", r"\u003c").replace(">", r"\u003e")

    def accepted(data, truncated=False):
        content = encode(data, truncated)
        return content if fits(content) else None

    query = result.query
    if query is None or query.status != "ok":
        if content := accepted(result.data):
            return content, []
        # Preserve structured errors or progressively shorten schema text.
        if result.data.get("error") and (content := accepted({"error": result.data["error"]}, True)):
            return content, []
        if "tables" in result.data:
            tables = result.data["tables"]
            while tables:
                tables = tables[:-1]
                if content := accepted({"tables": tables}, True):
                    return content, []
        if "schema" in result.data:
            schema = result.data["schema"]
            while len(schema) > 1:
                schema = schema[:len(schema) // 2]
                if content := accepted({"schema": schema}, True):
                    return content, []
        return accepted({}, True), []

    rows, visible = [], []
    total_rows = query.total_rows if query.total_rows is not None else len(query.rows)
    truncated_cell = False
    last_content = None
    last_truncated = None
    columns = list(query.columns)
    for row_index, row in enumerate(query.rows[:max_rows]):
        displayed = []
        complete = []
        for column_index, value in enumerate(row):
            if isinstance(value, (str, bytes)) and len(value) > 512:
                displayed.append({"prefix": json_cell(value[:512]), "truncated": True})
                truncated_cell = True
            else:
                cell = json_cell(value)
                displayed.append(cell)
                complete.append({"row": row_index, "column": column_index, "value": cell})
        data = {"columns": columns, "rows": [*rows, displayed]}
        truncated = truncated_cell or row_index + 1 < total_rows
        candidate = accepted(data, truncated)
        if candidate is None:
            break
        rows.append(displayed)
        visible.extend(complete)
        last_content, last_truncated = candidate, truncated
    truncated = truncated_cell or len(rows) < total_rows
    # Preserve the first-nonfitting-row rule (token counts need not be
    # monotonic). Do not serialize or validate an already accepted prefix again.
    if last_content is not None and last_truncated == truncated:
        return last_content, visible
    content = accepted({"columns": columns, "rows": rows}, truncated)
    if content is not None:
        return content, visible
    return accepted({"total_rows": total_rows}, True) or accepted({}, True), []
