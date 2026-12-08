"""Build the bundled SQLite database from the four synthetic demo CSVs."""

import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.uploads import build_db_from_csvs


_CSV_FILES = (
    "orders.csv",
    "rfm_segments.csv",
    "cohort_data.csv",
    "category_summary.csv",
)
_INDEX_STATEMENTS = (
    "CREATE INDEX idx_orders_customer_id ON orders(customer_id)",
    "CREATE INDEX idx_orders_order_status ON orders(order_status)",
    "CREATE INDEX idx_orders_product_category ON orders(product_category)",
    "CREATE INDEX idx_rfm_segments_customer_id ON rfm_segments(customer_id)",
    "CREATE INDEX idx_cohort_data_cohort_month ON cohort_data(cohort_month)",
)
_TABLES = ("orders", "rfm_segments", "cohort_data", "category_summary")


def build_demo_database(project_root: str | Path | None = None) -> Path:
    """Create data/demo.sqlite with sanitized tables, indexes, and row counts."""
    root = Path(project_root) if project_root is not None else ROOT
    raw_dir = root / "data" / "raw"
    missing = [name for name in _CSV_FILES if not (raw_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing demo CSV file(s): {', '.join(missing)}")

    database_path = root / "data" / "demo.sqlite"
    database_path.parent.mkdir(parents=True, exist_ok=True)
    source_path = Path(
        build_db_from_csvs({name: raw_dir / name for name in _CSV_FILES})
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="demo_", suffix=".sqlite", dir=database_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        with closing(sqlite3.connect(source_path)) as source, closing(
            sqlite3.connect(temporary_path)
        ) as target:
            source.backup(target)
            for statement in _INDEX_STATEMENTS:
                target.execute(statement)
            target.commit()
            target.execute("VACUUM")

        os.replace(temporary_path, database_path)
        with closing(sqlite3.connect(database_path)) as connection:
            for table in _TABLES:
                count = connection.execute(
                    f'SELECT COUNT(*) FROM "{table}"'
                ).fetchone()[0]
                print(f"{table}: {count:,} rows")
    finally:
        for path in (source_path, temporary_path):
            if path.exists():
                path.unlink()
    return database_path


def main() -> None:
    """Build the demo database in the repository's data directory."""
    build_demo_database()


if __name__ == "__main__":
    main()
