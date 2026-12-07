"""Read-only SQLite schema inspection helpers."""

from contextlib import closing
from pathlib import Path

import sqlglot
from sqlglot import exp

from .executor import connect_readonly


def list_tables(db_path: str | Path) -> list[str]:
    """Return non-internal table names in a SQLite database."""
    with closing(connect_readonly(db_path)) as connection:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    return [row[0] for row in rows]


def describe_schema(db_path: str | Path, sample_rows: int = 3) -> str:
    """Describe columns, row counts, and samples in prompt-ready text."""
    if sample_rows < 0:
        raise ValueError("sample_rows must not be negative.")

    sections: list[str] = []
    with closing(connect_readonly(db_path)) as connection:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        for table in tables:
            escaped_table = table.replace('"', '""')
            column_names = [
                description[0]
                for description in connection.execute(
                    f'SELECT * FROM "{escaped_table}" LIMIT 0'
                ).description
            ]
            count = connection.execute(f'SELECT COUNT(*) FROM "{escaped_table}"').fetchone()[0]
            definition = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
            ).fetchone()[0]
            table_definition = sqlglot.parse_one(definition, read="sqlite")
            column_def_type = getattr(exp, "ColumnDef", None)
            column_types: dict[str, str] = {}
            if isinstance(column_def_type, type):
                for column in table_definition.find_all(column_def_type):
                    kind = column.args.get("kind")
                    if kind is not None:
                        column_types[column.name] = kind.sql(dialect="sqlite")
            column_text = ", ".join(
                f"{name} ({column_types.get(name) or 'UNKNOWN'})" for name in column_names
            )
            sample = connection.execute(
                f'SELECT * FROM "{escaped_table}" LIMIT ?', (sample_rows,)
            ).fetchall()
            sample_text = []
            for row in sample:
                values = [str(value)[:40] for value in row]
                sample_text.append("(" + ", ".join(values) + ")")
            sections.append(
                f"Table: {table}\nColumns: {column_text}\nRow count: {count}\n"
                f"Sample rows: {', '.join(sample_text) if sample_text else '(none)'}"
            )
    return "\n\n".join(sections)
