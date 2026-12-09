"""Unit tests for part2_agentic_support.tools (AAI-0002-W3-01)."""

import json
import unittest

from part2_agentic_support.tools import (
    GEMINI_TOOLS,
    TOOL_REGISTRY,
    TOOL_SCHEMAS,
    calculate_refund,
    calculate_refund_schema,
    track_order,
    track_order_schema,
)


class TestTrackOrder(unittest.TestCase):
    def test_valid_order_id_returns_status_and_location(self) -> None:
        result = track_order("ORD-1042")
        self.assertIsInstance(result, dict)
        self.assertEqual(result["order_id"], "ORD-1042")
        self.assertIn("status", result)
        self.assertIn("location", result)
        self.assertIsInstance(result["status"], str)
        self.assertIsInstance(result["location"], str)
        self.assertTrue(len(result["status"]) > 0)
        self.assertTrue(len(result["location"]) > 0)

    def test_any_valid_string_order_id_supported(self) -> None:
        for order_id in ["A1", "  BS-999  ", "order_xyz_123"]:
            result = track_order(order_id)
            self.assertEqual(result["order_id"], order_id.strip())
            self.assertIn("status", result)
            self.assertIn("location", result)

    def test_blank_or_invalid_order_id_raises_value_error(self) -> None:
        for bad_id in ["", "   ", "\t\n", None, 123]:
            with self.assertRaises(ValueError):
                track_order(bad_id)  # type: ignore[arg-type]


class TestCalculateRefund(unittest.TestCase):
    def test_no_refund_at_or_below_30_minutes(self) -> None:
        for delay in (0, 15, 30):
            res = calculate_refund(500.0, delay)
            self.assertFalse(res["eligible"])
            self.assertEqual(res["refund_percentage"], 0)
            self.assertEqual(res["refund_amount"], 0.0)

    def test_fifty_percent_refund_between_31_and_60_minutes(self) -> None:
        for delay in (31, 45, 60):
            res = calculate_refund(450.0, delay)
            self.assertTrue(res["eligible"])
            self.assertEqual(res["refund_percentage"], 50)
            self.assertEqual(res["refund_amount"], 225.0)

    def test_full_refund_above_60_minutes(self) -> None:
        for delay in (61, 90, 120):
            res = calculate_refund(649.50, delay)
            self.assertTrue(res["eligible"])
            self.assertEqual(res["refund_percentage"], 100)
            self.assertEqual(res["refund_amount"], 649.50)

    def test_zero_order_amount_allowed(self) -> None:
        res = calculate_refund(0.0, 75)
        self.assertEqual(res["refund_amount"], 0.0)
        self.assertEqual(res["refund_percentage"], 100)

    def test_invalid_inputs_raise_value_error(self) -> None:
        invalid_cases = [
            (-100.0, 45),
            (-0.01, 70),
            (500.0, -1),
            (float("nan"), 45),
            (float("inf"), 45),
            (True, 45),
            (500.0, False),
            ("500", 45),
            (500.0, "45"),
        ]
        for amount, delay in invalid_cases:
            with self.assertRaises(ValueError):
                calculate_refund(amount, delay)  # type: ignore[arg-type]


class TestToolSchemas(unittest.TestCase):
    def test_schema_structure_matches_gemini_standard(self) -> None:
        for schema in (track_order_schema, calculate_refund_schema):
            self.assertIsInstance(schema, dict)
            self.assertIn("name", schema)
            self.assertIn("description", schema)
            self.assertIn("parameters", schema)

            params = schema["parameters"]
            self.assertEqual(params["type"], "OBJECT")
            self.assertIsInstance(params["properties"], dict)
            self.assertIsInstance(params["required"], list)

            for req in params["required"]:
                self.assertIn(req, params["properties"])

            # Ensure JSON serializability
            json.dumps(schema)

    def test_track_order_schema_fields(self) -> None:
        self.assertEqual(track_order_schema["name"], "track_order")
        props = track_order_schema["parameters"]["properties"]
        self.assertEqual(props["order_id"]["type"], "STRING")
        self.assertEqual(track_order_schema["parameters"]["required"], ["order_id"])

    def test_calculate_refund_schema_fields(self) -> None:
        self.assertEqual(calculate_refund_schema["name"], "calculate_refund")
        props = calculate_refund_schema["parameters"]["properties"]
        self.assertEqual(props["order_amount"]["type"], "NUMBER")
        self.assertEqual(props["delay_minutes"]["type"], "INTEGER")
        self.assertEqual(
            set(calculate_refund_schema["parameters"]["required"]),
            {"order_amount", "delay_minutes"},
        )

    def test_exports_and_registry(self) -> None:
        self.assertEqual(len(TOOL_SCHEMAS), 2)
        self.assertEqual(GEMINI_TOOLS, [{"function_declarations": TOOL_SCHEMAS}])
        self.assertIs(TOOL_REGISTRY["track_order"], track_order)
        self.assertIs(TOOL_REGISTRY["calculate_refund"], calculate_refund)


if __name__ == "__main__":
    unittest.main()

