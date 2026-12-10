"""SQLite database builder and historical data loader for BiteSpeed Hyperlocal.

Builds an in-memory or file-backed SQLite database from ``schema.sql`` and
populates ``customers``, ``orders``, and ``order_events`` from CSV data.
"""

import csv
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
from typing import Dict, List, Optional, Tuple

import pandas as pd

MODULE_DIR = Path(__file__).parent
SCHEMA_PATH = MODULE_DIR / "schema.sql"
QUERIES_PATH = MODULE_DIR / "queries.sql"
SAMPLE_DATA_PATH = MODULE_DIR / "sample_orders.csv"
FUNNEL_SUMMARY_PATH = MODULE_DIR / "funnel_summary.csv"

_CITIES: Tuple[str, str] = ("Bengaluru", "Hyderabad")


def create_connection(db_path: str = ":memory:") -> sqlite3.Connection:
    """Create a SQLite connection with foreign key enforcement enabled."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(
    conn: sqlite3.Connection,
    schema_path: Path = SCHEMA_PATH,
) -> None:
    """Execute DDL statements from schema.sql on the given connection."""
    schema_sql = schema_path.read_text(encoding="utf-8")
    conn.executescript(schema_sql)
    conn.execute("PRAGMA foreign_keys = ON;")


def _derive_customer_city(customer_id: str) -> str:
    """Deterministically assign Bengaluru or Hyderabad based on customer_id."""
    digits = "".join(ch for ch in customer_id if ch.isdigit())
    index = int(digits) % len(_CITIES) if digits else 0
    return _CITIES[index]


def _build_order_events(
    order_id: str,
    order_timestamp: str,
    prep_time_min: float,
    delivered_late: int,
) -> List[Tuple[str, str, str]]:
    """Generate lifecycle funnel events for an order with realistic drop-offs."""
    placed_at = datetime.fromisoformat(order_timestamp)
    assigned_at = placed_at + timedelta(minutes=2)
    picked_up_at = placed_at + timedelta(minutes=round(prep_time_min))

    order_num = int("".join(ch for ch in order_id if ch.isdigit()) or 0)
    events = [(order_id, "CREATED", placed_at.isoformat(sep=" "))]

    # Simulate deterministic stage drop-offs on a small subset of orders
    if order_num % 15 == 0:
        return events

    events.append((order_id, "ASSIGNED", assigned_at.isoformat(sep=" ")))
    if order_num % 20 == 0:
        return events

    events.append((order_id, "PICKED_UP", picked_up_at.isoformat(sep=" ")))
    if order_num % 25 == 0:
        return events

    if delivered_late == 1:
        delayed_at = picked_up_at + timedelta(minutes=25)
        delivered_at = picked_up_at + timedelta(minutes=45)
        events.append((order_id, "DELAYED", delayed_at.isoformat(sep=" ")))
        events.append((order_id, "DELIVERED", delivered_at.isoformat(sep=" ")))
    else:
        delivered_at = picked_up_at + timedelta(minutes=15)
        events.append((order_id, "DELIVERED", delivered_at.isoformat(sep=" ")))

    return events


def load_sample_data(
    conn: sqlite3.Connection,
    csv_path: Path = SAMPLE_DATA_PATH,
) -> Dict[str, int]:
    """Load orders from CSV and populate customers, orders, and order_events."""
    customers_seen: Dict[str, Tuple[str, str, str]] = {}
    order_rows: List[Tuple[object, ...]] = []
    event_rows: List[Tuple[str, str, str]] = []

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            customer_id = row["customer_id"].strip()
            order_id = row["order_id"].strip()
            order_ts = row["order_timestamp"].strip()
            prep_time = float(row["order_prep_time_min"])
            delivered_late = int(row["delivered_late"])

            if customer_id not in customers_seen:
                customers_seen[customer_id] = (
                    customer_id,
                    _derive_customer_city(customer_id),
                    order_ts,
                )

            order_rows.append((
                order_id,
                customer_id,
                float(row["distance_km"]),
                float(row["driver_rating"]),
                prep_time,
                int(row["peak_hour_flag"]),
                float(row["order_amount"]),
                delivered_late,
                order_ts,
            ))

            event_rows.extend(
                _build_order_events(order_id, order_ts, prep_time, delivered_late)
            )

    with conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO customers (customer_id, city, created_at)
            VALUES (?, ?, ?)
            """,
            list(customers_seen.values()),
        )
        conn.executemany(
            """
            INSERT INTO orders (
                order_id,
                customer_id,
                distance_km,
                driver_rating,
                order_prep_time_min,
                peak_hour_flag,
                order_amount,
                delivered_late,
                order_timestamp
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            order_rows,
        )
        conn.executemany(
            """
            INSERT INTO order_events (order_id, event_type, event_timestamp)
            VALUES (?, ?, ?)
            """,
            event_rows,
        )

    return {
        "customers": len(customers_seen),
        "orders": len(order_rows),
        "order_events": len(event_rows),
    }


def build_database(
    db_path: str = ":memory:",
    schema_path: Path = SCHEMA_PATH,
    csv_path: Path = SAMPLE_DATA_PATH,
) -> sqlite3.Connection:
    """Create, initialize, and populate the SQLite analytics database."""
    conn = create_connection(db_path)
    init_schema(conn, schema_path=schema_path)
    load_sample_data(conn, csv_path=csv_path)
    return conn


def get_table_counts(conn: sqlite3.Connection) -> Dict[str, int]:
    """Return row counts for customers, orders, and order_events."""
    counts: Dict[str, int] = {}
    for table in ("customers", "orders", "order_events"):
        row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}").fetchone()
        counts[table] = int(row["cnt"])
    return counts


def run_retention_queries(
    conn: sqlite3.Connection,
    queries_path: Path = QUERIES_PATH,
) -> List[List[sqlite3.Row]]:
    """Execute SQL statements from queries.sql and return rows per statement."""
    sql_text = queries_path.read_text(encoding="utf-8")
    statements = [stmt.strip() for stmt in sql_text.split(";") if stmt.strip()]
    results: List[List[sqlite3.Row]] = []
    for stmt in statements:
        rows = conn.execute(stmt).fetchall()
        results.append(rows)
    return results


def export_funnel_summary(
    conn: sqlite3.Connection,
    queries_path: Path = QUERIES_PATH,
    output_path: Path = FUNNEL_SUMMARY_PATH,
) -> List[sqlite3.Row]:
    """Run the funnel query and export summary metrics to funnel_summary.csv."""
    query_results = run_retention_queries(conn, queries_path=queries_path)
    funnel_rows = query_results[2] if len(query_results) > 2 else []

    fieldnames = [
        "stage",
        "stage_count",
        "conversion_from_created_pct",
        "stage_dropoff_pct",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in funnel_rows:
            writer.writerow({key: row[key] for key in fieldnames})

    return funnel_rows


def run_sql_analytics(
    conn: Optional[sqlite3.Connection] = None,
    db_path: str = ":memory:",
    queries_path: Path = QUERIES_PATH,
    export_funnel: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Execute queries.sql into pandas DataFrames, print KPI report, and return results."""
    owns_connection = conn is None
    active_conn = build_database(db_path=db_path) if conn is None else conn

    try:
        sql_text = queries_path.read_text(encoding="utf-8")
        statements = [stmt.strip() for stmt in sql_text.split(";") if stmt.strip()]

        query_keys = ("retention_orders", "cohort_summary", "funnel_summary")
        results: Dict[str, pd.DataFrame] = {}
        for index, stmt in enumerate(statements):
            key = query_keys[index] if index < len(query_keys) else f"query_{index + 1}"
            results[key] = pd.read_sql_query(stmt, active_conn)

        if export_funnel and "funnel_summary" in results:
            results["funnel_summary"].to_csv(FUNNEL_SUMMARY_PATH, index=False)

        counts = get_table_counts(active_conn)
        cohort_df = results.get("cohort_summary", pd.DataFrame())
        funnel_df = results.get("funnel_summary", pd.DataFrame())

        print("=" * 60)
        print("BITESPEED HYPERLOCAL - SQL ANALYTICS KPI REPORT")
        print("=" * 60)
        print(
            f"Database Loaded | Customers: {counts['customers']} | "
            f"Orders: {counts['orders']} | Events: {counts['order_events']}"
        )

        print("\n[1] Customer Cohort Retention & Repeat Gap:")
        if not cohort_df.empty:
            print(cohort_df.to_string(index=False))
        else:
            print("  No cohort retention data available.")

        print("\n[2] Order Lifecycle Conversion Funnel:")
        if not funnel_df.empty:
            print(funnel_df.to_string(index=False))
            delivered_row = funnel_df.loc[funnel_df["stage"] == "DELIVERED"]
            if not delivered_row.empty:
                overall_conv = delivered_row["conversion_from_created_pct"].iloc[0]
                print(f"\nOverall CREATED -> DELIVERED Conversion: {overall_conv}%")
        else:
            print("  No funnel data available.")
        print("=" * 60)

        return results
    finally:
        if owns_connection:
            active_conn.close()


def main() -> None:
    """Build the SQLite database and run the full SQL analytics KPI report."""
    run_sql_analytics()


if __name__ == "__main__":
    main()
