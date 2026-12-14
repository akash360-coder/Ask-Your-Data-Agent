"""Generate, validate, and execute SQL for a natural-language question."""

import sqlite3
from dataclasses import dataclass
from typing import Callable

import pandas as pd
import sqlglot
from sqlglot import exp

from . import llm
from .executor import run_query
from .guard import validate_sql
from .schema import describe_schema, list_tables


@dataclass(frozen=True)
class Answer:
    """Structured result of one question handled by the agent."""

    status: str
    question: str
    sql: str
    explanation: str
    chart_type: str
    df: pd.DataFrame | None
    message: str
    truncated: bool
    attempts: int
    model_error: bool = False


GenerateFunction = Callable[..., dict[str, object]]


def _references_internal_table(sql: str) -> bool:
    """Return whether a parsed query mentions a SQLite internal table."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except (sqlglot.errors.ParseError, ValueError):
        return False
    return any(
        isinstance(table, exp.Table) and table.name.casefold().startswith("sqlite_")
        for table in tree.find_all(exp.Table)
    )


def ask(
    question: str,
    db_path: str,
    schema: str | None = None,
    notes: str = "",
    generate: GenerateFunction = llm.generate_sql,
    api_key: str | None = None,
) -> Answer:
    """Generate SQL, refuse unsafe requests, and retry database errors twice."""
    if len(question) > 500:
        return Answer(
            "refused", question, "", "", "table", None,
            "Questions must be 500 characters or fewer.", False, 0,
        )

    try:
        schema_text = schema if schema is not None else describe_schema(db_path)
        allowed_tables = list_tables(db_path)
    except (OSError, sqlite3.Error, ValueError) as error:
        return Answer(
            "error", question, "", "", "table", None,
            f"Could not inspect the database: {error}", False, 0,
        )

    history_error: dict[str, str] | None = None
    last_sql = ""
    last_explanation = ""
    last_chart_type = "table"

    for attempt in range(1, 4):
        try:
            generate_options: dict[str, object] = {
                "history_error": history_error,
                "notes": notes,
            }
            if api_key is not None:
                generate_options["api_key"] = api_key
            generated = generate(
                question,
                schema_text,
                **generate_options,
            )
        except RuntimeError as error:
            error_message = str(error)
            if not error_message.startswith(("DAILY_QUOTA:", "AUTH_ERROR:")):
                error_message = f"Could not generate SQL: {error_message}"
            return Answer(
                "error", question, last_sql, last_explanation, last_chart_type,
                None, error_message, False, attempt, True,
            )
        except ValueError as error:
            return Answer(
                "error", question, last_sql, last_explanation, last_chart_type,
                None, f"Could not generate SQL: {error}", False, attempt,
            )

        if generated.get("refuse") is True:
            reason = generated.get("reason", "The request was refused.")
            return Answer(
                "refused", question, "", "", "table", None,
                str(reason), False, attempt,
            )

        sql_value = generated.get("sql")
        explanation_value = generated.get("explanation")
        chart_value = generated.get("chart_type")
        if not isinstance(sql_value, str) or not sql_value.strip():
            return Answer(
                "error", question, "", "", "table", None,
                "The SQL generator returned no SQL.", False, attempt,
            )
        if not isinstance(explanation_value, str) or not isinstance(chart_value, str):
            return Answer(
                "error", question, sql_value, "", "table", None,
                "The SQL generator returned an incomplete answer.", False, attempt,
            )

        last_sql = sql_value
        last_explanation = explanation_value
        last_chart_type = chart_value
        validation = validate_sql(sql_value, allowed_tables=allowed_tables)
        if _references_internal_table(sql_value):
            return Answer(
                "refused", question, sql_value, explanation_value, chart_value,
                None, "Queries against SQLite internal tables are not allowed.",
                False, attempt,
            )
        if not validation.ok:
            return Answer(
                "refused", question, sql_value, explanation_value, chart_value,
                None, f"Generated SQL was blocked: {validation.reason}", False, attempt,
            )

        try:
            result = run_query(db_path, validation.sql)
        except (sqlite3.Error, TimeoutError) as error:
            if attempt == 3:
                return Answer(
                    "error", question, validation.sql, explanation_value, chart_value,
                    None, f"Query failed after 3 attempts: {error}", False, attempt,
                )
            history_error = {"sql": validation.sql, "error": str(error)}
            continue

        return Answer(
            "ok", question, validation.sql, explanation_value, chart_value,
            result.df, "", result.truncated, attempt,
        )

    return Answer(
        "error", question, last_sql, last_explanation, last_chart_type,
        None, "Query failed after 3 attempts.", False, 3,
    )
