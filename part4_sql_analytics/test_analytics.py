"""Unit tests for part4_sql_analytics schema and data loader (DA-0002-W3-01)."""

import csv
import io
from contextlib import redirect_stdout
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd

from part4_sql_analytics.analytics_runner import (
    build_database,
    create_connection,
    export_funnel_summary,
    get_table_counts,
    init_schema,
    run_retention_queries,
    run_sql_analytics,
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
        self.assertGreaterEqual(counts["order_events"], counts["orders"])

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

    def test_retention_queries_order_rank_and_lag_intervals(self) -> None:
        results = run_retention_queries(self.conn)
        self.assertEqual(len(results), 3)

        order_rows = results[0]
        self.assertEqual(len(order_rows), 45)

        for row in order_rows:
            if row["order_rank"] == 1:
                self.assertIsNone(row["prev_order_timestamp"])
                self.assertIsNone(row["days_since_prev_order"])
            else:
                self.assertIsNotNone(row["prev_order_timestamp"])
                self.assertGreaterEqual(row["days_since_prev_order"], 0.0)
            self.assertIsNotNone(row["customer_avg_gap_days"])
            self.assertIsNotNone(row["cohort_avg_gap_days"])

    def test_retention_cohort_summary_average_gap(self) -> None:
        results = run_retention_queries(self.conn)
        cohort_rows = results[1]
        self.assertGreaterEqual(len(cohort_rows), 1)
        row = cohort_rows[0]
        self.assertEqual(row["cohort_month"], "2026-12")
        self.assertEqual(row["cohort_customers"], 20)
        self.assertEqual(row["total_orders"], 45)
        self.assertEqual(row["repeat_orders"], 25)
        self.assertGreater(row["avg_repeat_gap_days"], 0.0)

    def test_funnel_query_stages_and_conversion(self) -> None:
        results = run_retention_queries(self.conn)
        funnel_rows = results[2]
        stages = [row["stage"] for row in funnel_rows]
        self.assertEqual(stages, ["CREATED", "ASSIGNED", "PICKED_UP", "DELIVERED"])
        self.assertEqual(funnel_rows[0]["stage_count"], 45)
        self.assertEqual(funnel_rows[0]["conversion_from_created_pct"], 100.0)
        self.assertEqual(funnel_rows[0]["stage_dropoff_pct"], 0.0)

        for i in range(1, len(funnel_rows)):
            self.assertLessEqual(
                funnel_rows[i]["stage_count"], funnel_rows[i - 1]["stage_count"]
            )
            self.assertGreaterEqual(funnel_rows[i]["stage_dropoff_pct"], 0.0)

    def test_funnel_query_handles_zero_dropoff_and_empty_table(self) -> None:
        conn = create_connection()
        try:
            init_schema(conn)
            empty_funnel = run_retention_queries(conn)[2]
            for row in empty_funnel:
                self.assertEqual(row["stage_count"], 0)
                self.assertEqual(row["conversion_from_created_pct"], 0.0)
                self.assertEqual(row["stage_dropoff_pct"], 0.0)

            with conn:
                conn.execute(
                    "INSERT INTO customers VALUES ('C-1', 'Bengaluru', '2026-12-01 10:00:00')"
                )
                conn.execute(
                    "INSERT INTO orders VALUES ('BS-1', 'C-1', 2.0, 4.5, 10.0, 0, 200.0, 0, '2026-12-01 10:00:00')"
                )
                for stage in ("CREATED", "ASSIGNED", "PICKED_UP", "DELIVERED"):
                    conn.execute(
                        "INSERT INTO order_events (order_id, event_type, event_timestamp) VALUES (?, ?, ?)",
                        ("BS-1", stage, "2026-12-01 10:05:00"),
                    )

            zero_dropoff_funnel = run_retention_queries(conn)[2]
            for row in zero_dropoff_funnel:
                self.assertEqual(row["stage_count"], 1)
                self.assertEqual(row["conversion_from_created_pct"], 100.0)
                self.assertEqual(row["stage_dropoff_pct"], 0.0)
        finally:
            conn.close()

    def test_export_funnel_summary_creates_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_out = Path(tmp_dir) / "funnel_summary.csv"
            export_funnel_summary(self.conn, output_path=csv_out)
            self.assertTrue(csv_out.exists())
            with csv_out.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4)
            self.assertEqual(
                [r["stage"] for r in rows],
                ["CREATED", "ASSIGNED", "PICKED_UP", "DELIVERED"],
            )

    def test_run_sql_analytics_returns_dataframe_dict_and_prints_report(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            outputs = run_sql_analytics(export_funnel=False)

        self.assertIsInstance(outputs, dict)
        self.assertEqual(
            set(outputs.keys()),
            {"retention_orders", "cohort_summary", "funnel_summary"},
        )
        for df in outputs.values():
            self.assertIsInstance(df, pd.DataFrame)

        self.assertEqual(len(outputs["retention_orders"]), 45)
        self.assertEqual(len(outputs["cohort_summary"]), 1)
        self.assertEqual(len(outputs["funnel_summary"]), 4)

        report_text = buf.getvalue()
        self.assertIn("SQL ANALYTICS KPI REPORT", report_text)
        self.assertIn("Customer Cohort Retention", report_text)
        self.assertIn("Order Lifecycle Conversion Funnel", report_text)

    def test_run_sql_analytics_reuses_passed_connection(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            outputs = run_sql_analytics(conn=self.conn, export_funnel=False)
        self.assertEqual(len(outputs["retention_orders"]), 45)
        # Connection should remain open when passed by caller
        counts = get_table_counts(self.conn)
        self.assertEqual(counts["orders"], 45)


if __name__ == "__main__":
    unittest.main()
