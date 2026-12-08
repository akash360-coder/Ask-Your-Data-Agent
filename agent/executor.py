"""Read-only SQLite query execution."""

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


# Do not register custom SQLite functions: the authorizer cannot prevent
# side effects performed inside a function callback.
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)

_BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit"}


@dataclass(frozen=True)
class QueryResult:
    """Result table plus execution metadata."""

    df: pd.DataFrame
    truncated: bool
    seconds: float


def _readonly_authorizer(
    action: int, arg1: str | None, arg2: str | None, _database: str | None, _source: str | None
) -> int:
    """Allow only read actions and explicitly deny dangerous SQL functions."""
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        function_name = (arg2 or arg1 or "").casefold()
        if function_name in _BLOCKED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open a database using SQLite read-only mode and an authorizer."""
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.set_authorizer(_readonly_authorizer)
    return connection


def run_query(
    db_path: str | Path, sql: str, max_rows: int = 1000, timeout: float = 10
) -> QueryResult:
    """Execute one query with a row cap and SQLite virtual-machine timeout."""
    if max_rows < 1:
        raise ValueError("max_rows must be at least 1.")
    if timeout <= 0:
        raise ValueError("timeout must be greater than 0.")

    connection = connect_readonly(db_path)
    started = time.monotonic()
    deadline = started + timeout
    connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
    try:
        cursor = connection.execute(sql)
        columns = [description[0] for description in (cursor.description or [])]
        rows = cursor.fetchmany(max_rows + 1)
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Query exceeded the {timeout:g}-second timeout.")
        truncated = len(rows) > max_rows
        result_rows = rows[:max_rows]
        frame = pd.DataFrame.from_records(result_rows, columns=columns)
        return QueryResult(frame, truncated, time.monotonic() - started)
    except sqlite3.OperationalError as error:
        if "interrupted" in str(error).casefold() and time.monotonic() >= deadline:
            raise TimeoutError(f"Query exceeded the {timeout:g}-second timeout.") from error
        raise
    finally:
        connection.close()
