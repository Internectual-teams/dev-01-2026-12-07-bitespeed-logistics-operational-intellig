"""Automated tool dispatcher and resilient support agent for BiteSpeed."""

import importlib
import json
import logging
import math
import os
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional

try:
    from ai import ask  # type: ignore # Workspace Gemini helper in portal sandbox
except ImportError:  # pragma: no cover - fallback when running locally/offline
    ask = None

try:
    from part2_agentic_support.tools import TOOL_SCHEMAS, calculate_refund, track_order
except ImportError:  # pragma: no cover - fallback when run inside folder
    _tools = importlib.import_module("tools")
    TOOL_SCHEMAS = _tools.TOOL_SCHEMAS
    calculate_refund = _tools.calculate_refund
    track_order = _tools.track_order

LOG_FILE = "support_agent.log"

TOOL_DISPATCH_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "track_order": track_order,
    "calculate_refund": calculate_refund,
}

_TOOL_REQUIRED_PARAMS: Dict[str, List[str]] = {
    schema["name"]: list(schema.get("parameters", {}).get("required", []))
    for schema in TOOL_SCHEMAS
    if isinstance(schema, dict) and "name" in schema
}

_TRACKING_KEYWORDS = (
    "track",
    "where",
    "status",
    "location",
    "eta",
    "locate",
    "find my order",
    "check order",
    "delivery update",
)
_REFUND_KEYWORDS = (
    "refund",
    "reimburse",
    "reimbursement",
    "compensation",
    "money back",
    "cashback",
)
_STOPWORD_IDS = {
    "is",
    "was",
    "are",
    "for",
    "of",
    "the",
    "my",
    "your",
    "a",
    "an",
    "status",
    "delayed",
    "late",
    "amount",
    "refund",
    "please",
    "now",
    "today",
}


def _log_error(message: str) -> None:
    """Write a timestamped error diagnostic entry to support_agent.log."""
    try:
        log_path = os.path.abspath(LOG_FILE)
        logger = logging.getLogger("part2_agentic_support.support_agent")
        logger.setLevel(logging.ERROR)
        logger.propagate = False

        needs_handler = True
        for handler in list(logger.handlers):
            if isinstance(handler, logging.FileHandler):
                if handler.baseFilename == log_path and os.path.exists(log_path):
                    needs_handler = False
                else:
                    logger.removeHandler(handler)
                    handler.close()

        if needs_handler:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setLevel(logging.ERROR)
            file_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            logger.addHandler(file_handler)

        logger.error(message)
        for handler in logger.handlers:
            handler.flush()
    except OSError:
        pass


def _error_response(tool_name: Any, message: str) -> Dict[str, Any]:
    """Build a consistent structured error payload for failed tool calls."""
    return {
        "status": "error",
        "tool_name": tool_name,
        "error": message,
    }


def dispatch_tool_call(tool_name: str, tool_args: dict) -> Dict[str, Any]:
    """Route a tool call by name to the matching support function in tools.py.

    Args:
        tool_name: Name of the tool emitted by the LLM (e.g. 'track_order').
        tool_args: Dictionary of keyword arguments for the target function.

    Returns:
        Dictionary returned by the executed tool on success, or a structured
        error dictionary if the tool name is unknown or execution fails.
    """
    if not isinstance(tool_name, str) or tool_name not in TOOL_DISPATCH_REGISTRY:
        available = ", ".join(sorted(TOOL_DISPATCH_REGISTRY))
        msg = f"Unknown tool '{tool_name}'. Available tools: {available}."
        _log_error(f"dispatch_tool_call failed: {msg}")
        return _error_response(tool_name, msg)

    if not isinstance(tool_args, dict):
        msg = "tool_args must be a dictionary of keyword arguments."
        _log_error(f"dispatch_tool_call({tool_name}) invalid args: {msg}")
        return _error_response(tool_name, msg)

    target_fn = TOOL_DISPATCH_REGISTRY[tool_name]
    try:
        return target_fn(**tool_args)
    except (TypeError, ValueError, KeyError) as exc:
        _log_error(
            f"dispatch_tool_call({tool_name}) argument error with {tool_args!r}: {exc}"
        )
        return _error_response(tool_name, str(exc))
    except Exception as exc:
        _log_error(
            f"dispatch_tool_call({tool_name}) unexpected execution error: {exc}"
        )
        return _error_response(tool_name, f"Tool execution error: {exc}")


def process_tool_calls(tool_calls: Iterable[Any]) -> List[Dict[str, Any]]:
    """Parse and execute a sequence of structured LLM tool call payloads.

    Supports both dictionary calls (``{'name': ..., 'args': ...}``) and
    SDK-style objects exposing ``.name`` and ``.args`` attributes.

    Args:
        tool_calls: Iterable of tool call payloads from a model response.

    Returns:
        List of execution results, one entry per tool call with tool_name and result.
    """
    results: List[Dict[str, Any]] = []
    for call in tool_calls:
        if isinstance(call, dict):
            name = call.get("name")
            args = call.get("args", {})
        elif hasattr(call, "name") and hasattr(call, "args"):
            name = getattr(call, "name")
            raw_args = getattr(call, "args")
            args = dict(raw_args) if raw_args is not None else {}
        else:
            _log_error(f"process_tool_calls received malformed payload: {call!r}")
            results.append(
                {
                    "tool_name": None,
                    "result": _error_response(None, "Malformed tool call payload."),
                }
            )
            continue

        output = dispatch_tool_call(name, args)
        results.append({"tool_name": name, "result": output})

    return results


def _extract_order_id(query: str) -> Optional[str]:
    """Extract an order ID such as 'BS-9021' or 'ORD-1042' from user text."""
    prefixed = re.search(r"\b([A-Za-z]{2,8}-\d+)\b", query)
    if prefixed:
        return prefixed.group(1).upper()

    labeled = re.search(
        r"(?:order(?:\s*(?:id|number|no\.?|#))?\s*[:#-]?\s*|#)([A-Za-z0-9_-]{2,})",
        query,
        flags=re.IGNORECASE,
    )
    if labeled:
        candidate = labeled.group(1).strip(".,?! ")
        if candidate.lower() not in _STOPWORD_IDS:
            return candidate
    return None


def _extract_refund_params(query: str) -> Dict[str, Any]:
    """Extract order_amount and delay_minutes from natural language text."""
    amount_match = re.search(
        r"(?:rs\.?|inr|₹|\$)\s*(-?\d+(?:\.\d+)?)", query, flags=re.IGNORECASE
    )
    if not amount_match:
        amount_match = re.search(
            r"(?:amount|total|bill|worth|price|paid|order\s+of)\s*(?:is|of|:|=)?\s*(-?\d+(?:\.\d+)?)",
            query,
            flags=re.IGNORECASE,
        )
    order_amount = float(amount_match.group(1)) if amount_match else 500.0

    delay_match = re.search(
        r"(?:delay(?:ed)?(?:\s+by)?|late(?:\s+by)?)\s*(-?\d+)\s*(?:min|mins|minutes|m\b)?",
        query,
        flags=re.IGNORECASE,
    )
    if not delay_match:
        delay_match = re.search(
            r"(-?\d+)\s*(?:min|mins|minutes)\b", query, flags=re.IGNORECASE
        )
    if delay_match:
        delay_minutes = int(delay_match.group(1))
    else:
        hour_match = re.search(
            r"(-?\d+)\s*(?:hr|hrs|hour|hours)\b", query, flags=re.IGNORECASE
        )
        delay_minutes = int(hour_match.group(1)) * 60 if hour_match else 45

    return {"order_amount": order_amount, "delay_minutes": delay_minutes}


def _extract_tool_calls_from_query(user_query: str) -> List[Dict[str, Any]]:
    """Determine tool calls deterministically from natural language intent."""
    lowered = user_query.lower()
    order_id = _extract_order_id(user_query)

    wants_refund = any(kw in lowered for kw in _REFUND_KEYWORDS) or bool(
        re.search(
            r"\b(?:delay(?:ed)?|late)\b.*-?\d+\s*(?:min|mins|minutes|hr|hour)",
            lowered,
        )
    )
    wants_tracking = any(kw in lowered for kw in _TRACKING_KEYWORDS) or (
        order_id is not None and not wants_refund
    )

    calls: List[Dict[str, Any]] = []
    if wants_tracking:
        calls.append(
            {
                "name": "track_order",
                "args": {"order_id": order_id or "ORD-0001"},
            }
        )
    if wants_refund:
        calls.append(
            {
                "name": "calculate_refund",
                "args": _extract_refund_params(user_query),
            }
        )
    return calls


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences around JSON responses."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_ask_response(raw_response: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalize structured LLM output from `ask` into candidate tool calls."""
    data = raw_response
    if isinstance(raw_response, str):
        try:
            data = json.loads(_strip_json_fences(raw_response))
        except (json.JSONDecodeError, TypeError) as exc:
            _log_error(f"Failed to parse JSON from AI response: {exc} | raw={raw_response!r}")
            return None

    if isinstance(data, list):
        if not data:
            return []
        valid_items = [item for item in data if isinstance(item, dict) and item.get("name")]
        if len(valid_items) != len(data):
            _log_error(f"Malformed tool call list entry in AI response: {data!r}")
            return None
        return valid_items

    if not isinstance(data, dict):
        _log_error(f"AI response is not a JSON object or list: {data!r}")
        return None

    for list_key in ("calls", "tool_calls"):
        if list_key in data:
            entries = data[list_key]
            if not isinstance(entries, list):
                _log_error(f"AI payload '{list_key}' is not a list: {entries!r}")
                return None
            if not entries:
                return []
            valid_entries = [
                c for c in entries if isinstance(c, dict) and isinstance(c.get("name"), str) and c.get("name")
            ]
            if len(valid_entries) != len(entries):
                _log_error(f"Missing 'name' key or invalid entry in '{list_key}': {entries!r}")
                return None
            return valid_entries

    if "function_call" in data:
        fc = data["function_call"]
        if isinstance(fc, dict) and isinstance(fc.get("name"), str) and fc.get("name"):
            return [{"name": fc["name"], "args": fc.get("args")}]
        _log_error(f"Malformed 'function_call' in AI payload: {data!r}")
        return None

    tool_name = data.get("tool_name") or data.get("name")
    if isinstance(tool_name, str):
        if tool_name.lower() in ("none", ""):
            return []
        has_args = "tool_args" in data or "args" in data
        tool_args = data.get("tool_args", data.get("args")) if has_args else None
        return [{"name": tool_name, "args": tool_args}]

    _log_error(f"Missing expected tool call keys in AI payload: {data!r}")
    return None


def _are_tool_args_valid(tool_name: str, args: Any) -> bool:
    """Validate that tool_args is a dict containing valid required parameters."""
    if not isinstance(args, dict):
        return False

    required = _TOOL_REQUIRED_PARAMS.get(tool_name, [])
    for key in required:
        if key not in args or args[key] is None:
            return False

    if tool_name == "track_order":
        order_id = args.get("order_id")
        return isinstance(order_id, str) and bool(order_id.strip())

    if tool_name == "calculate_refund":
        amount = args.get("order_amount")
        delay = args.get("delay_minutes")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            return False
        if math.isnan(amount) or math.isinf(amount) or amount < 0:
            return False
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
            return False
        return True

    return True


def _validate_and_recover_calls(
    planned_calls: List[Dict[str, Any]], user_query: str
) -> List[Dict[str, Any]]:
    """Validate LLM-provided tool call arguments, falling back on missing/bad keys."""
    recovered_calls: List[Dict[str, Any]] = []
    for call in planned_calls:
        name = call.get("name")
        args = call.get("args")

        if name not in TOOL_DISPATCH_REGISTRY:
            _log_error(f"LLM requested unknown tool '{name}' with args={args!r}")
            recovered_calls.append(
                {"name": name, "args": args if isinstance(args, dict) else {}}
            )
            continue

        if _are_tool_args_valid(name, args):
            recovered_calls.append({"name": name, "args": args})
            continue

        _log_error(
            f"Parameter extraction failed for tool '{name}' (args={args!r}); "
            "triggering fallback rule-based parameter extraction."
        )
        if name == "track_order":
            fallback_id = _extract_order_id(user_query)
            if fallback_id:
                recovered_calls.append(
                    {"name": "track_order", "args": {"order_id": fallback_id}}
                )
            elif isinstance(args, dict) and args:
                recovered_calls.append({"name": "track_order", "args": args})
            else:
                recovered_calls.append(
                    {"name": "track_order", "args": {"order_id": "ORD-0001"}}
                )
        elif name == "calculate_refund":
            # Preserve explicitly provided negative numbers so tool validation reports them
            if (
                isinstance(args, dict)
                and (
                    (isinstance(args.get("order_amount"), (int, float)) and not isinstance(args.get("order_amount"), bool) and args["order_amount"] < 0)
                    or (isinstance(args.get("delay_minutes"), int) and not isinstance(args.get("delay_minutes"), bool) and args["delay_minutes"] < 0)
                )
            ):
                recovered_calls.append({"name": "calculate_refund", "args": args})
            else:
                recovered_calls.append(
                    {"name": "calculate_refund", "args": _extract_refund_params(user_query)}
                )

    return recovered_calls


def _invoke_workspace_ask(
    ask_callable: Callable[..., Any],
    user_query: str,
    max_retries: int = 2,
) -> Optional[List[Dict[str, Any]]]:
    """Invoke the workspace `ask` helper with schemas and retry on transient errors."""
    system_prompt = (
        "You are BiteSpeed Hyperlocal's support router. Choose the appropriate "
        "tool(s) from the registered schemas and reply ONLY with JSON in the format "
        '{"calls": [{"name": "<tool_name>", "args": {...}}]}. '
        'If no tool applies, reply with {"calls": []}. '
        f"Registered tool schemas: {json.dumps(TOOL_SCHEMAS)}"
    )
    attempts = max(1, max_retries + 1)
    for attempt in range(1, attempts + 1):
        try:
            try:
                raw = ask_callable(user_query, system=system_prompt, json=True)
            except TypeError:
                raw = ask_callable(user_query)
            parsed = _parse_ask_response(raw)
            if parsed is not None:
                return parsed
            _log_error(
                f"Workspace ask returned unparseable payload on attempt {attempt}/{attempts}."
            )
        except Exception as exc:
            _log_error(
                f"Workspace ask helper failed on attempt {attempt}/{attempts}: {exc}"
            )
    return None


def _format_failure_message(tool_name: Any, error_detail: str) -> str:
    """Create a clear, end-user-readable failure message when a tool fails."""
    if tool_name == "track_order":
        return (
            f"I couldn't track your order right now ({error_detail}). "
            "Please double-check your order ID (for example, BS-9021) and try again."
        )
    if tool_name == "calculate_refund":
        return (
            f"I couldn't calculate your refund right now ({error_detail}). "
            "Please provide a valid non-negative order amount and delay in minutes."
        )
    return (
        f"Sorry, I couldn't complete that support action right now ({error_detail}). "
        "Please rephrase your request or reach out to BiteSpeed customer support."
    )


def _format_summary(executed_results: List[Dict[str, Any]]) -> str:
    """Create a concise human-readable summary from executed tool results."""
    if not executed_results:
        return (
            "No automated tracking or refund tool action was required for your "
            "query. Please share an order ID or delay details if you need help."
        )

    parts: List[str] = []
    for item in executed_results:
        name = item.get("tool_name")
        res = item.get("result", {})
        if res.get("status") == "error":
            parts.append(_format_failure_message(name, str(res.get("error", "Unknown error"))))
        elif name == "track_order":
            parts.append(
                f"Order {res['order_id']} is currently '{res['status']}' near "
                f"{res['location']} (ETA: {res['eta_minutes']} mins)."
            )
        elif name == "calculate_refund":
            if res.get("eligible"):
                parts.append(
                    f"Refund approved: {res['refund_percentage']}% "
                    f"(Rs {res['refund_amount']:.2f} on Rs {res['order_amount']:.2f}) "
                    f"for a {res['delay_minutes']} min delay."
                )
            else:
                parts.append(
                    f"No refund applicable for a {res['delay_minutes']} min delay "
                    f"on Rs {res['order_amount']:.2f}."
                )
        else:
            parts.append(json.dumps(res))

    return " ".join(parts)


def execute_support_query(
    user_query: str,
    ask_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Process a natural language support query through the resilient agent loop.

    Attempts to invoke the workspace `ask` helper (or `ask_fn`) with registered
    Gemini tool schemas, validates/recovers missing or malformed tool payload
    keys, falls back to rule-based parsing on AI/extraction failures, and logs
    timestamped diagnostics to `support_agent.log`.

    Args:
        user_query: Customer support message or request string.
        ask_fn: Optional override callable for the `ask` helper (useful in tests).

    Returns:
        Dictionary with keys `status`, `actions_taken`, `response`, and
        `execution_time_ms`.
    """
    start_time = time.perf_counter()

    if not isinstance(user_query, str) or not user_query.strip():
        _log_error(f"execute_support_query received invalid user_query: {user_query!r}")
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return {
            "status": "error",
            "actions_taken": [],
            "response": "Please provide a valid non-empty support question.",
            "execution_time_ms": elapsed_ms,
        }

    cleaned_query = user_query.strip()
    active_ask = ask_fn if ask_fn is not None else ask

    planned_calls: Optional[List[Dict[str, Any]]] = None
    if active_ask is not None:
        planned_calls = _invoke_workspace_ask(active_ask, cleaned_query)

    if planned_calls is None:
        planned_calls = _extract_tool_calls_from_query(cleaned_query)
    else:
        planned_calls = _validate_and_recover_calls(planned_calls, cleaned_query)

    executed = process_tool_calls(planned_calls)
    actions_taken = [
        item["tool_name"] for item in executed if isinstance(item.get("tool_name"), str)
    ]

    all_failed = bool(executed) and all(
        item.get("result", {}).get("status") == "error" for item in executed
    )
    overall_status = "error" if all_failed else "success"
    summary = _format_summary(executed)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

    return {
        "status": overall_status,
        "actions_taken": actions_taken,
        "response": summary,
        "execution_time_ms": elapsed_ms,
    }
