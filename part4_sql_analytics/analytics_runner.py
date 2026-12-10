"""SQLite database builder and historical data loader for BiteSpeed Hyperlocal.

Builds an in-memory or file-backed SQLite database from ``schema.sql`` and
populates ``customers``, ``orders``, and ``order_events`` from CSV data.
"""

import csv
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
from typing import Dict, List, Tuple

MODULE_DIR = Path(__file__).parent
SCHEMA_PATH = MODULE_DIR / "schema.sql"
QUERIES_PATH = MODULE_DIR / "queries.sql"
SAMPLE_DATA_PATH = MODULE_DIR / "sample_orders.csv"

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
    """Generate lifecycle funnel events for an order."""
    placed_at = datetime.fromisoformat(order_timestamp)
    preparing_at = placed_at + timedelta(minutes=2)
    picked_up_at = placed_at + timedelta(minutes=round(prep_time_min))

    events = [
        (order_id, "placed", placed_at.isoformat(sep=" ")),
        (order_id, "preparing", preparing_at.isoformat(sep=" ")),
        (order_id, "picked_up", picked_up_at.isoformat(sep=" ")),
    ]

    if delivered_late == 1:
        delayed_at = picked_up_at + timedelta(minutes=25)
        delivered_at = picked_up_at + timedelta(minutes=45)
        events.append((order_id, "delayed", delayed_at.isoformat(sep=" ")))
        events.append((order_id, "delivered", delivered_at.isoformat(sep=" ")))
    else:
        delivered_at = picked_up_at + timedelta(minutes=15)
        events.append((order_id, "delivered", delivered_at.isoformat(sep=" ")))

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


def main() -> None:
    """Build the in-memory SQLite database and print retention analytics."""
    conn = build_database()
    try:
        counts = get_table_counts(conn)
        print("SQLite analytics database initialized successfully.")
        for table, count in counts.items():
            print(f"  {table}: {count} rows")

        repeat_customers = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM (
                SELECT customer_id
                FROM orders
                GROUP BY customer_id
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()["cnt"]
        print(f"  repeat_customers (>1 order): {repeat_customers}")

        if QUERIES_PATH.exists():
            query_results = run_retention_queries(conn)
            order_rows = query_results[0] if len(query_results) > 0 else []
            cohort_rows = query_results[1] if len(query_results) > 1 else []
            print(f"\nRetention query rows: {len(order_rows)}")
            for row in order_rows[:5]:
                print(
                    f"  {row['customer_id']} | rank={row['order_rank']} | "
                    f"gap_days={row['days_since_prev_order']} | "
                    f"cust_avg={row['customer_avg_gap_days']}"
                )
            print("\nCohort summary:")
            for row in cohort_rows:
                print(
                    f"  cohort={row['cohort_month']} | "
                    f"customers={row['cohort_customers']} | "
                    f"repeat_orders={row['repeat_orders']} | "
                    f"avg_repeat_gap_days={row['avg_repeat_gap_days']}"
                )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
