"""Build a SQLite database from the supported Olist Kaggle CSV files."""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd


SAMPLE_ORDERS: int | None = None

_FILES = {
    "olist_orders_dataset.csv": "orders",
    "olist_order_items_dataset.csv": "order_items",
    "olist_order_payments_dataset.csv": "order_payments",
    "olist_order_reviews_dataset.csv": "order_reviews",
    "olist_customers_dataset.csv": "customers",
    "olist_products_dataset.csv": "products",
    "olist_sellers_dataset.csv": "sellers",
    "product_category_name_translation.csv": "category_translation",
}
_COMMENT_COLUMNS = {"review_comment_title", "review_comment_message"}


def _sample_tables(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Keep a referentially consistent sample of orders and related records."""
    if SAMPLE_ORDERS is None:
        return tables

    orders = tables["orders"].head(SAMPLE_ORDERS).copy()
    order_ids = set(orders["order_id"])
    items = tables["order_items"]
    items = items[items["order_id"].isin(order_ids)].copy()
    products = tables["products"]
    sellers = tables["sellers"]
    customers = tables["customers"]
    tables["orders"] = orders
    tables["order_items"] = items
    tables["order_payments"] = tables["order_payments"][
        tables["order_payments"]["order_id"].isin(order_ids)
    ].copy()
    tables["order_reviews"] = tables["order_reviews"][
        tables["order_reviews"]["order_id"].isin(order_ids)
    ].copy()
    tables["customers"] = customers[
        customers["customer_id"].isin(orders["customer_id"])
    ].copy()
    tables["products"] = products[
        products["product_id"].isin(items["product_id"])
    ].copy()
    tables["sellers"] = sellers[sellers["seller_id"].isin(items["seller_id"])].copy()
    category_names = set(tables["products"]["product_category_name"].dropna())
    tables["category_translation"] = tables["category_translation"][
        tables["category_translation"]["product_category_name"].isin(category_names)
    ].copy()
    return tables


def build_database(csv_folder: Path, database_path: Path) -> None:
    """Load Olist CSV data, indexes, and report table row counts."""
    missing = [filename for filename in _FILES if not (csv_folder / filename).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required CSV file(s): {', '.join(missing)}")

    tables: dict[str, pd.DataFrame] = {}
    for filename, table_name in _FILES.items():
        frame = pd.read_csv(csv_folder / filename)
        frame = frame.drop(
            columns=[column for column in frame.columns if column in _COMMENT_COLUMNS],
            errors="ignore",
        )
        tables[table_name] = frame
    tables = _sample_tables(tables)

    database_path.parent.mkdir(parents=True, exist_ok=True)
    if database_path.exists():
        database_path.unlink()
    connection = sqlite3.connect(database_path)
    try:
        for table_name, frame in tables.items():
            frame.to_sql(table_name, connection, index=False, if_exists="replace")
        connection.executescript(
            """
            CREATE INDEX idx_order_items_order_product_seller
                ON order_items(order_id, product_id, seller_id);
            CREATE INDEX idx_order_payments_order_id ON order_payments(order_id);
            CREATE INDEX idx_order_reviews_order_id ON order_reviews(order_id);
            CREATE INDEX idx_orders_customer_id ON orders(customer_id);
            """
        )
        connection.commit()
        connection.execute("VACUUM")
        for table_name in tables:
            count = connection.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
            print(f"{table_name}: {count:,} rows")
    finally:
        connection.close()


def main() -> None:
    """Parse CLI arguments and build data/olist.sqlite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_folder", type=Path, help="Folder containing the Olist Kaggle CSVs")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    build_database(args.csv_folder, project_root / "data" / "olist.sqlite")


if __name__ == "__main__":
    main()
