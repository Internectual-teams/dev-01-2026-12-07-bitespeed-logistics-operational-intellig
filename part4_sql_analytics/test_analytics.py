"""Unit tests for part4_sql_analytics schema and data loader (DA-0002-W3-01)."""

import sqlite3
import unittest

from part4_sql_analytics.analytics_runner import (
    build_database,
    create_connection,
    get_table_counts,
    init_schema,
)


class TestSQLAnalyticsSchemaAndLoader(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = build_database()

    def tearDown(self) -> None:
        self.conn.close()

    def test_required_tables_created(self) -> None:
        rows = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table';"
        ).fetchall()
        table_names = {row["name"] for row in rows}
        self.assertTrue(
            {"customers", "orders", "order_events"}.issubset(table_names)
        )

    def test_foreign_keys_defined(self) -> None:
        orders_fks = self.conn.execute("PRAGMA foreign_key_list(orders);").fetchall()
        events_fks = self.conn.execute(
            "PRAGMA foreign_key_list(order_events);"
        ).fetchall()

        self.assertEqual(orders_fks[0]["table"], "customers")
        self.assertEqual(orders_fks[0]["from"], "customer_id")
        self.assertEqual(orders_fks[0]["to"], "customer_id")

        self.assertEqual(events_fks[0]["table"], "orders")
        self.assertEqual(events_fks[0]["from"], "order_id")
        self.assertEqual(events_fks[0]["to"], "order_id")

    def test_populates_at_least_40_orders(self) -> None:
        counts = get_table_counts(self.conn)
        self.assertGreaterEqual(counts["orders"], 40)
        self.assertGreater(counts["customers"], 0)
        self.assertGreaterEqual(counts["order_events"], counts["orders"] * 4)

    def test_positive_order_amount_check_constraint(self) -> None:
        for invalid_amount in (0.0, -10.5):
            with self.assertRaises(sqlite3.IntegrityError):
                self.conn.execute(
                    """
                    INSERT INTO orders (
                        order_id, customer_id, distance_km, driver_rating,
                        order_prep_time_min, peak_hour_flag, order_amount,
                        delivered_late, order_timestamp
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"BS-BAD-{invalid_amount}",
                        "C-1001",
                        3.0,
                        4.5,
                        15.0,
                        0,
                        invalid_amount,
                        0,
                        "2026-12-08 10:00:00",
                    ),
                )

    def test_foreign_key_constraint_enforced(self) -> None:
        conn = create_connection()
        try:
            init_schema(conn)
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO orders (
                        order_id, customer_id, distance_km, driver_rating,
                        order_prep_time_min, peak_hour_flag, order_amount,
                        delivered_late, order_timestamp
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "BS-ORPHAN",
                        "C-DOES-NOT-EXIST",
                        4.0,
                        4.2,
                        18.0,
                        0,
                        250.0,
                        0,
                        "2026-12-08 11:00:00",
                    ),
                )
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
