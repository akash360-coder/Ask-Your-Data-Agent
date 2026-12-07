"""Build temporary SQLite databases from user-provided CSV files."""

import os
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import IO

import pandas as pd


MAX_FILES = 5
MAX_ROWS_PER_FILE = 200_000


def _snake_case(value: str, fallback: str) -> str:
    """Convert a name to a safe, lowercase SQLite identifier."""
    name = re.sub(r"\W+", "_", value.lower(), flags=re.UNICODE).strip("_")
    if not name:
        name = fallback
    if name[0].isdigit():
        name = f"t_{name}"
    return name


def _unique_name(name: str, used_names: set[str]) -> str:
    """Make a sanitized name unique within its table or database."""
    candidate = name
    suffix = 2
    while candidate.casefold() in used_names:
        candidate = f"{name}_{suffix}"
        suffix += 1
    used_names.add(candidate.casefold())
    return candidate


def build_db_from_csvs(files: dict[str, str | os.PathLike[str] | IO[bytes] | IO[str]]) -> str:
    """Create a temporary SQLite database with one sanitized table per CSV."""
    if len(files) > MAX_FILES:
        raise ValueError(f"At most {MAX_FILES} CSV files can be uploaded.")
    if not files:
        raise ValueError("Upload at least one CSV file.")

    descriptor, db_path = tempfile.mkstemp(prefix="ask_your_data_", suffix=".sqlite")
    os.close(descriptor)
    used_tables: set[str] = set()
    try:
        connection = sqlite3.connect(db_path)
        try:
            for filename, source in files.items():
                frame = pd.read_csv(source, nrows=MAX_ROWS_PER_FILE + 1)
                if len(frame) > MAX_ROWS_PER_FILE:
                    raise ValueError(
                        f"'{filename}' exceeds the {MAX_ROWS_PER_FILE:,}-row limit."
                    )

                stem = Path(filename).stem
                table_name = _unique_name(
                    _snake_case(stem, "table"), used_tables
                )
                used_columns: set[str] = set()
                frame.columns = [
                    _unique_name(_snake_case(str(column), f"column_{index + 1}"), used_columns)
                    for index, column in enumerate(frame.columns)
                ]
                frame.to_sql(table_name, connection, index=False, if_exists="fail")
            connection.commit()
        finally:
            connection.close()
    except Exception:
        os.unlink(db_path)
        raise
    return db_path
