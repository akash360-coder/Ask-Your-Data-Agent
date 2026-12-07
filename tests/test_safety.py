"""Tests for SQL validation, read-only execution, and CSV ingestion."""

import os
import sqlite3
from contextlib import closing
from io import StringIO

import pandas as pd
import pytest

from agent.executor import connect_readonly, run_query
from agent.guard import validate_sql
from agent.schema import describe_schema, list_tables
from agent.uploads import build_db_from_csvs
from scripts.build_olist_db import build_database


@pytest.fixture
def sample_db(tmp_path):
    """Create the small database shared by safety tests."""
    db_path = tmp_path / "sample.sqlite"
    with sqlite3.connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, total REAL);
            CREATE TABLE customers (customer_id INTEGER, name TEXT);
            INSERT INTO orders VALUES (1, 10, 15.5), (2, 20, 25.0), (3, 10, 9.0);
            INSERT INTO customers VALUES (10, 'Ana'), (20, 'Bia');
            """
        )
    return db_path


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders",
        "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id",
        "WITH totals AS (SELECT customer_id, SUM(total) AS amount FROM orders "
        "GROUP BY customer_id) SELECT * FROM totals",
        "SELECT order_id FROM orders UNION SELECT customer_id FROM customers",
        "SELECT o.order_id, c.name FROM orders o JOIN customers c "
        "ON o.customer_id = c.customer_id",
    ],
)
def test_allows_select_queries(sql):
    result = validate_sql(sql, {"orders", "customers"})
    assert result.ok, result.reason
    assert result.sql


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "DROP TABLE orders",
        "UPDATE orders SET total = 0",
        "INSERT INTO orders VALUES (4, 10, 1)",
        "CREATE TABLE new_table (id INTEGER)",
        "ALTER TABLE orders ADD COLUMN note TEXT",
        "PRAGMA table_info(orders)",
        "ATTACH DATABASE 'other.sqlite' AS other",
        "SELECT 1; DROP TABLE orders",
        "SELECT 1; SELECT 2",
        "SELECT load_extension('extension')",
        "SELECT readfile('secret')",
        "SELECT writefile('path', 'data')",
        "SELECT edit('value')",
        "SELECT * FROM missing_table",
        "WITH d AS (SELECT 1) DELETE FROM orders",
        "",
    ],
)
def test_rejects_unsafe_or_unknown_queries(sql):
    result = validate_sql(sql, {"orders", "customers"})
    assert not result.ok


def test_executor_is_read_only_even_without_guard(sample_db):
    with pytest.raises(sqlite3.Error):
        with closing(connect_readonly(sample_db)) as connection:
            connection.execute("DELETE FROM orders")
    result = run_query(sample_db, "SELECT COUNT(*) AS count FROM orders")
    assert result.df.loc[0, "count"] == 3


def test_row_cap_sets_truncated_flag(sample_db):
    result = run_query(sample_db, "SELECT * FROM orders ORDER BY order_id", max_rows=2)
    assert len(result.df) == 2
    assert result.truncated
    assert result.seconds >= 0


@pytest.mark.parametrize(
    "function_call",
    [
        "load_extension('x')",
        "readfile('x')",
        "writefile('x', 'y')",
        "edit('x')",
    ],
)
def test_executor_denies_dangerous_functions(sample_db, function_call):
    with pytest.raises(sqlite3.Error):
        run_query(sample_db, f"SELECT {function_call}")


def test_executor_enforces_timeout(sample_db):
    sql = (
        "WITH RECURSIVE count_up(value) AS (SELECT 0 UNION ALL "
        "SELECT value + 1 FROM count_up WHERE value < 100000000) "
        "SELECT MAX(value) FROM count_up"
    )
    with pytest.raises(TimeoutError):
        run_query(sample_db, sql, timeout=0.01)


def test_schema_description_uses_readonly_access(sample_db):
    assert list_tables(sample_db) == ["customers", "orders"]
    description = describe_schema(sample_db, sample_rows=1)
    assert "order_id (INTEGER)" in description
    assert "Row count: 3" in description
    assert "(1, 10, 15.5)" in description


def test_olist_builder_loads_tables_indexes_and_drops_review_comments(tmp_path):
    csv_folder = tmp_path / "olist_csvs"
    csv_folder.mkdir()
    data = {
        "olist_orders_dataset.csv": {"order_id": ["o1"], "customer_id": ["c1"]},
        "olist_order_items_dataset.csv": {
            "order_id": ["o1"],
            "product_id": ["p1"],
            "seller_id": ["s1"],
        },
        "olist_order_payments_dataset.csv": {"order_id": ["o1"]},
        "olist_order_reviews_dataset.csv": {
            "order_id": ["o1"],
            "review_comment_message": ["private comment"],
        },
        "olist_customers_dataset.csv": {"customer_id": ["c1"]},
        "olist_products_dataset.csv": {"product_id": ["p1"], "product_category_name": ["books"]},
        "olist_sellers_dataset.csv": {"seller_id": ["s1"]},
        "product_category_name_translation.csv": {"product_category_name": ["books"]},
    }
    for filename, rows in data.items():
        pd.DataFrame(rows).to_csv(csv_folder / filename, index=False)

    database_path = tmp_path / "olist.sqlite"
    build_database(csv_folder, database_path)
    with sqlite3.connect(database_path) as connection:
        table_names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert table_names == {
            "orders",
            "order_items",
            "order_payments",
            "order_reviews",
            "customers",
            "products",
            "sellers",
            "category_translation",
        }
        review_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(order_reviews)")
        }
        assert "review_comment_message" not in review_columns
        index_names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        assert {
            "idx_order_items_order_product_seller",
            "idx_order_payments_order_id",
            "idx_order_reviews_order_id",
            "idx_orders_customer_id",
        } <= index_names
        item_index_columns = [
            row[2]
            for row in connection.execute(
                "PRAGMA index_info(idx_order_items_order_product_seller)"
            )
        ]
        assert item_index_columns == ["order_id", "product_id", "seller_id"]


def test_csv_upload_sanitizes_headers_and_is_queryable():
    csv_text = "Order ID,Total $\n100,12.5\n101,20\n"
    db_path = build_db_from_csvs({"Sales Data.csv": StringIO(csv_text)})
    try:
        result = run_query(db_path, "SELECT order_id, total FROM sales_data ORDER BY order_id")
        assert result.df.to_dict("records") == [
            {"order_id": 100, "total": 12.5},
            {"order_id": 101, "total": 20},
        ]
    finally:
        os.unlink(db_path)
