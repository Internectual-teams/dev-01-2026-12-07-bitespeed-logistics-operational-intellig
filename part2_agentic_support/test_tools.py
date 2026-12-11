"""Unit tests for part2_agentic_support.tools and support_agent."""

import json
import logging
import os
import re
import tempfile
from types import SimpleNamespace
import unittest

from part2_agentic_support import support_agent
from part2_agentic_support.support_agent import (
    TOOL_DISPATCH_REGISTRY,
    dispatch_tool_call,
    execute_support_query,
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


class TestExecuteSupportQuery(unittest.TestCase):
    def test_tracking_query_detection_and_response_schema(self) -> None:
        res = execute_support_query("Where is my order BS-9021?")
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["actions_taken"], ["track_order"])
        self.assertIn("BS-9021", res["response"])
        self.assertIsInstance(res["execution_time_ms"], float)
        self.assertGreaterEqual(res["execution_time_ms"], 0.0)
        json.dumps(res)

    def test_refund_query_detection_and_calculation(self) -> None:
        res_full = execute_support_query(
            "My order of Rs 600 was delayed by 75 minutes, please calculate refund."
        )
        self.assertEqual(res_full["status"], "success")
        self.assertEqual(res_full["actions_taken"], ["calculate_refund"])
        self.assertIn("100%", res_full["response"])
        self.assertIn("600.00", res_full["response"])
        self.assertGreaterEqual(res_full["execution_time_ms"], 0.0)

        res_half = execute_support_query(
            "I want a refund for order amount 400 delayed 45 mins."
        )
        self.assertEqual(res_half["actions_taken"], ["calculate_refund"])
        self.assertIn("50%", res_half["response"])
        self.assertIn("200.00", res_half["response"])

        res_none = execute_support_query(
            "Can I get a refund on Rs 300 if it was delayed 20 minutes?"
        )
        self.assertEqual(res_none["actions_taken"], ["calculate_refund"])
        self.assertIn("No refund applicable", res_none["response"])

    def test_combined_tracking_and_refund_query(self) -> None:
        res = execute_support_query(
            "Track order ORD-555 and calculate refund for Rs 500 delayed 65 minutes."
        )
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["actions_taken"], ["track_order", "calculate_refund"])
        self.assertIn("ORD-555", res["response"])
        self.assertIn("500.00", res["response"])

    def test_no_tool_needed_query(self) -> None:
        res = execute_support_query("Hello, what are your customer support hours?")
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["actions_taken"], [])
        self.assertIsInstance(res["response"], str)
        self.assertGreaterEqual(res["execution_time_ms"], 0.0)

    def test_workspace_ask_helper_integration_and_schemas(self) -> None:
        captured = {}

        def mock_ask(prompt: str, system: str = "", json: bool = False) -> dict:
            captured["prompt"] = prompt
            captured["system"] = system
            captured["json"] = json
            return {
                "calls": [
                    {"name": "track_order", "args": {"order_id": "BS-777"}}
                ]
            }

        res = execute_support_query("Check my delivery", ask_fn=mock_ask)
        self.assertTrue(captured["json"])
        self.assertIn("track_order", captured["system"])
        self.assertIn("calculate_refund", captured["system"])
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["actions_taken"], ["track_order"])
        self.assertIn("BS-777", res["response"])

    def test_workspace_ask_json_string_and_fallback_on_error(self) -> None:
        def json_str_ask(prompt: str) -> str:
            return json.dumps(
                {
                    "tool_name": "calculate_refund",
                    "tool_args": {"order_amount": 800, "delay_minutes": 50},
                }
            )

        res = execute_support_query("Anything", ask_fn=json_str_ask)
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["actions_taken"], ["calculate_refund"])
        self.assertIn("400.00", res["response"])

        def failing_ask(*args, **kwargs):
            raise RuntimeError("API key unavailable")

        original_ask = support_agent.ask
        support_agent.ask = failing_ask
        try:
            fallback_res = execute_support_query("Where is order BS-404?")
            self.assertEqual(fallback_res["status"], "success")
            self.assertEqual(fallback_res["actions_taken"], ["track_order"])
            self.assertIn("BS-404", fallback_res["response"])
        finally:
            support_agent.ask = original_ask

    def test_blank_query_returns_error_payload(self) -> None:
        for bad_query in ("", "   ", None):
            res = execute_support_query(bad_query)  # type: ignore[arg-type]
            self.assertEqual(res["status"], "error")
            self.assertEqual(res["actions_taken"], [])
            self.assertIn("response", res)
            self.assertIn("execution_time_ms", res)


class TestResilientErrorHandlingAndLogging(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_log_file = support_agent.LOG_FILE
        self._temp_dir = tempfile.TemporaryDirectory()
        support_agent.LOG_FILE = os.path.join(self._temp_dir.name, "support_agent.log")

    def tearDown(self) -> None:
        logger = logging.getLogger("part2_agentic_support.support_agent")
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        support_agent.LOG_FILE = self._orig_log_file
        self._temp_dir.cleanup()

    def test_default_log_filename_is_support_agent_log(self) -> None:
        self.assertEqual(self._orig_log_file, "support_agent.log")

    def test_missing_keys_in_llm_payload_trigger_fallback_without_crash(self) -> None:
        malformed_payloads = [
            lambda q: "not valid json {{{",
            lambda q: {},
            lambda q: {"calls": [{}]},
            lambda q: {"function_call": {}},
            lambda q: {"calls": "invalid_type"},
            lambda q: {"name": "track_order"},
            lambda q: {"name": "track_order", "args": {"wrong_key": "x"}},
        ]
        for bad_ask in malformed_payloads:
            res = execute_support_query("Where is my order BS-8821?", ask_fn=bad_ask)
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["actions_taken"], ["track_order"])
            self.assertIn("BS-8821", res["response"])

    def test_invalid_refund_param_types_recover_via_fallback(self) -> None:
        def bad_refund_args(q: str) -> dict:
            return {
                "name": "calculate_refund",
                "args": {"order_amount": "five hundred", "delay_minutes": None},
            }

        res = execute_support_query(
            "Refund for Rs 700 delayed by 70 minutes", ask_fn=bad_refund_args
        )
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["actions_taken"], ["calculate_refund"])
        self.assertIn("700.00", res["response"])
        self.assertIn("100%", res["response"])

    def test_fenced_json_from_llm_parses_cleanly(self) -> None:
        def fenced_ask(q: str) -> str:
            return '```json\n{"calls": [{"name": "track_order", "args": {"order_id": "BS-300"}}]}\n```'

        res = execute_support_query("Track my order", ask_fn=fenced_ask)
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["actions_taken"], ["track_order"])
        self.assertIn("BS-300", res["response"])

    def test_readable_failure_message_when_tools_fail(self) -> None:
        res_unknown = execute_support_query(
            "Help me",
            ask_fn=lambda q: {"name": "cancel_order", "args": {}},
        )
        self.assertEqual(res_unknown["status"], "error")
        self.assertIn("Sorry, I couldn't complete", res_unknown["response"])

        res_negative = execute_support_query(
            "Refund Rs -200 delayed 45 minutes",
            ask_fn=lambda q: {
                "name": "calculate_refund",
                "args": {"order_amount": -200.0, "delay_minutes": 45},
            },
        )
        self.assertEqual(res_negative["status"], "error")
        self.assertIn("couldn't calculate your refund", res_negative["response"])

        # Simulate unexpected runtime failure inside a registered tool
        orig_fn = support_agent.TOOL_DISPATCH_REGISTRY["track_order"]
        support_agent.TOOL_DISPATCH_REGISTRY["track_order"] = lambda **kw: (_ for _ in ()).throw(
            RuntimeError("DB timeout")
        )
        try:
            res_runtime = execute_support_query("Where is order BS-999?")
            self.assertEqual(res_runtime["status"], "error")
            self.assertIn("couldn't track your order", res_runtime["response"])
        finally:
            support_agent.TOOL_DISPATCH_REGISTRY["track_order"] = orig_fn

    def test_error_diagnostics_written_to_log_with_timestamp(self) -> None:
        execute_support_query("Where is order BS-123?", ask_fn=lambda q: "{broken json")
        dispatch_tool_call("missing_tool", {})

        self.assertTrue(os.path.exists(support_agent.LOG_FILE))
        with open(support_agent.LOG_FILE, "r", encoding="utf-8") as fh:
            content = fh.read()

        self.assertIn("[ERROR]", content)
        self.assertIn("Failed to parse JSON", content)
        self.assertIn("Unknown tool 'missing_tool'", content)
        self.assertRegex(content, r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \[ERROR\]")

    def test_workspace_ask_retries_transient_error_and_recovers(self) -> None:
        attempts = {"count": 0}

        def flaky_ask(prompt: str, system: str = "", json: bool = False) -> dict:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("Gemini error 503: UNAVAILABLE")
            return {"calls": [{"name": "track_order", "args": {"order_id": "BS-503"}}]}

        res = execute_support_query("Track order", ask_fn=flaky_ask)
        self.assertEqual(attempts["count"], 2)
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["actions_taken"], ["track_order"])
        self.assertIn("BS-503", res["response"])


if __name__ == "__main__":
    unittest.main()

