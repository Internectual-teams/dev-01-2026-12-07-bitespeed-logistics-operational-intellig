"""Unit tests for part2_agentic_support.tools and support_agent."""

import json
from types import SimpleNamespace
import unittest

from part2_agentic_support.support_agent import (
    TOOL_DISPATCH_REGISTRY,
    dispatch_tool_call,
    process_tool_calls,
)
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
        self.assertIs(TOOL_DISPATCH_REGISTRY["track_order"], track_order)
        self.assertIs(TOOL_DISPATCH_REGISTRY["calculate_refund"], calculate_refund)


class TestDispatchToolCall(unittest.TestCase):
    def test_dispatch_track_order_success(self) -> None:
        result = dispatch_tool_call("track_order", {"order_id": "BS-9021"})
        self.assertEqual(result["order_id"], "BS-9021")
        self.assertIn("status", result)
        self.assertIn("location", result)
        self.assertIn("eta_minutes", result)

    def test_dispatch_calculate_refund_success_branches(self) -> None:
        no_refund = dispatch_tool_call(
            "calculate_refund", {"order_amount": 300.0, "delay_minutes": 20}
        )
        self.assertEqual(no_refund["refund_percentage"], 0)
        self.assertEqual(no_refund["refund_amount"], 0.0)

        half_refund = dispatch_tool_call(
            "calculate_refund", {"order_amount": 300.0, "delay_minutes": 45}
        )
        self.assertEqual(half_refund["refund_percentage"], 50)
        self.assertEqual(half_refund["refund_amount"], 150.0)

        full_refund = dispatch_tool_call(
            "calculate_refund", {"order_amount": 300.0, "delay_minutes": 75}
        )
        self.assertEqual(full_refund["refund_percentage"], 100)
        self.assertEqual(full_refund["refund_amount"], 300.0)

    def test_dispatch_unknown_tool_returns_structured_error(self) -> None:
        for bad_name in ("cancel_order", "", None, 42):
            result = dispatch_tool_call(bad_name, {})  # type: ignore[arg-type]
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["tool_name"], bad_name)
            self.assertIn("error", result)
            self.assertIn("Unknown tool", result["error"])

    def test_dispatch_non_dict_args_returns_structured_error(self) -> None:
        result = dispatch_tool_call("track_order", ["ORD-1"])  # type: ignore[arg-type]
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["tool_name"], "track_order")
        self.assertIn("dictionary", result["error"])

    def test_dispatch_invalid_tool_args_values_returns_structured_error(self) -> None:
        bad_id_res = dispatch_tool_call("track_order", {"order_id": "   "})
        self.assertEqual(bad_id_res["status"], "error")
        self.assertIn("non-empty", bad_id_res["error"])

        bad_amount_res = dispatch_tool_call(
            "calculate_refund", {"order_amount": -50.0, "delay_minutes": 40}
        )
        self.assertEqual(bad_amount_res["status"], "error")
        self.assertIn("negative", bad_amount_res["error"])

    def test_dispatch_missing_or_unexpected_kwargs_returns_structured_error(self) -> None:
        missing_res = dispatch_tool_call("track_order", {})
        self.assertEqual(missing_res["status"], "error")
        self.assertIn("error", missing_res)

        extra_res = dispatch_tool_call(
            "calculate_refund", {"order_amount": 100.0, "delay_minutes": 40, "extra": 1}
        )
        self.assertEqual(extra_res["status"], "error")
        self.assertIn("error", extra_res)


class TestProcessToolCalls(unittest.TestCase):
    def test_process_dict_and_object_and_malformed_calls(self) -> None:
        calls = [
            {"name": "track_order", "args": {"order_id": "BS-101"}},
            SimpleNamespace(
                name="calculate_refund",
                args={"order_amount": 200.0, "delay_minutes": 65},
            ),
            SimpleNamespace(name="track_order", args=None),
            {"name": "nonexistent_tool", "args": {}},
            "invalid_payload",
        ]
        results = process_tool_calls(calls)
        self.assertEqual(len(results), 5)

        self.assertEqual(results[0]["tool_name"], "track_order")
        self.assertEqual(results[0]["result"]["order_id"], "BS-101")

        self.assertEqual(results[1]["tool_name"], "calculate_refund")
        self.assertEqual(results[1]["result"]["refund_amount"], 200.0)

        self.assertEqual(results[2]["tool_name"], "track_order")
        self.assertEqual(results[2]["result"]["status"], "error")

        self.assertEqual(results[3]["tool_name"], "nonexistent_tool")
        self.assertEqual(results[3]["result"]["status"], "error")

        self.assertIsNone(results[4]["tool_name"])
        self.assertEqual(results[4]["result"]["status"], "error")


if __name__ == "__main__":
    unittest.main()

