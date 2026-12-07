"""Validate generated SQL before it is executed."""

from dataclasses import dataclass

import sqlglot
from sqlglot import exp


_BLOCKED_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Transaction",
    "Commit",
    "Rollback",
    "Merge",
    "Set",
)
_BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit"}


@dataclass(frozen=True)
class GuardResult:
    """Outcome of validating a SQL statement."""

    ok: bool
    reason: str
    sql: str


def _is_instance(node: exp.Expression, class_name: str) -> bool:
    """Check a sqlglot expression against a version-dependent node class."""
    expression_type = getattr(exp, class_name, None)
    return isinstance(expression_type, type) and isinstance(node, expression_type)


def _function_name(node: exp.Expression) -> str:
    """Return a normalized SQL function name when available."""
    name = getattr(node, "name", "")
    if not name:
        sql_name = getattr(node, "sql_name", None)
        if callable(sql_name):
            try:
                name = sql_name()
            except (TypeError, ValueError):
                name = ""
    return str(name).casefold()


def validate_sql(
    sql: str, allowed_tables: set[str] | list[str] | tuple[str, ...] | None = None
) -> GuardResult:
    """Accept only a single read-only SELECT-family statement."""
    if not sql or not sql.strip():
        return GuardResult(False, "SQL is empty.", "")

    try:
        statements = [statement for statement in sqlglot.parse(sql, read="sqlite") if statement]
    except (sqlglot.errors.ParseError, ValueError) as error:
        return GuardResult(False, f"SQL parse error: {error}", "")

    if not statements:
        return GuardResult(False, "SQL is empty.", "")
    if len(statements) != 1:
        return GuardResult(False, "Only one SQL statement is allowed.", "")

    tree = statements[0]
    allowed_roots = tuple(
        node_type
        for node_type in (
            getattr(exp, "Select", None),
            getattr(exp, "Union", None),
            getattr(exp, "Intersect", None),
            getattr(exp, "Except", None),
        )
        if isinstance(node_type, type)
    )
    if not isinstance(tree, allowed_roots):
        return GuardResult(False, "Only SELECT queries are allowed.", "")

    for node in tree.walk():
        for blocked_name in _BLOCKED_NODE_NAMES:
            if _is_instance(node, blocked_name):
                return GuardResult(False, f"{blocked_name.upper()} statements are not allowed.", "")

        if _is_instance(node, "Func") and _function_name(node) in _BLOCKED_FUNCTIONS:
            return GuardResult(False, f"Function {_function_name(node)} is not allowed.", "")

    if allowed_tables is not None:
        allowed = {table.casefold() for table in allowed_tables}
        cte_type = getattr(exp, "CTE", None)
        cte_names = set()
        if isinstance(cte_type, type):
            cte_names = {
                cte.alias_or_name.casefold()
                for cte in tree.find_all(cte_type)
                if getattr(cte, "alias_or_name", None)
            }
        table_type = getattr(exp, "Table", None)
        if isinstance(table_type, type):
            for table in tree.find_all(table_type):
                table_name = getattr(table, "name", "")
                if (
                    table_name
                    and table_name.casefold() not in allowed
                    and table_name.casefold() not in cte_names
                ):
                    return GuardResult(False, f"Table '{table_name}' is not allowed.", "")

    try:
        normalized_sql = tree.sql(dialect="sqlite")
    except (AttributeError, ValueError) as error:
        return GuardResult(False, f"Could not normalize SQL: {error}", "")
    return GuardResult(True, "SQL is read-only.", normalized_sql)
