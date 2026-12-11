"""Automated tool dispatcher and support execution agent for BiteSpeed."""

import importlib
import json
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

TOOL_DISPATCH_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "track_order": track_order,
    "calculate_refund": calculate_refund,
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
        return _error_response(
            tool_name,
            f"Unknown tool '{tool_name}'. Available tools: {available}.",
        )

    if not isinstance(tool_args, dict):
        return _error_response(
            tool_name,
            "tool_args must be a dictionary of keyword arguments.",
        )

    target_fn = TOOL_DISPATCH_REGISTRY[tool_name]
    try:
        return target_fn(**tool_args)
    except (TypeError, ValueError) as exc:
        return _error_response(tool_name, str(exc))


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
        r"(?:rs\.?|inr|₹|\$)\s*(\d+(?:\.\d+)?)", query, flags=re.IGNORECASE
    )
    if not amount_match:
        amount_match = re.search(
            r"(?:amount|total|bill|worth|price|paid|order\s+of)\s*(?:is|of|:|=)?\s*(\d+(?:\.\d+)?)",
            query,
            flags=re.IGNORECASE,
        )
    order_amount = float(amount_match.group(1)) if amount_match else 500.0

    delay_match = re.search(
        r"(?:delay(?:ed)?(?:\s+by)?|late(?:\s+by)?)\s*(\d+)\s*(?:min|mins|minutes|m\b)?",
        query,
        flags=re.IGNORECASE,
    )
    if not delay_match:
        delay_match = re.search(
            r"(\d+)\s*(?:min|mins|minutes)\b", query, flags=re.IGNORECASE
        )
    if delay_match:
        delay_minutes = int(delay_match.group(1))
    else:
        hour_match = re.search(
            r"(\d+)\s*(?:hr|hrs|hour|hours)\b", query, flags=re.IGNORECASE
        )
        delay_minutes = int(hour_match.group(1)) * 60 if hour_match else 45

    return {"order_amount": order_amount, "delay_minutes": delay_minutes}


def _extract_tool_calls_from_query(user_query: str) -> List[Dict[str, Any]]:
    """Determine tool calls deterministically from natural language intent."""
    lowered = user_query.lower()
    order_id = _extract_order_id(user_query)

    wants_refund = any(kw in lowered for kw in _REFUND_KEYWORDS) or bool(
        re.search(r"\b(?:delay(?:ed)?|late)\b.*\d+\s*(?:min|mins|minutes|hr|hour)", lowered)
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


def _parse_ask_response(raw_response: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalize structured LLM output from `ask` into a list of tool calls."""
    data = raw_response
    if isinstance(raw_response, str):
        try:
            data = json.loads(raw_response)
        except json.JSONDecodeError:
            return None

    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict) and "name" in item]

    if not isinstance(data, dict):
        return None

    if "calls" in data and isinstance(data["calls"], list):
        return [c for c in data["calls"] if isinstance(c, dict) and "name" in c]
    if "tool_calls" in data and isinstance(data["tool_calls"], list):
        return [c for c in data["tool_calls"] if isinstance(c, dict) and "name" in c]

    if "function_call" in data and isinstance(data["function_call"], dict):
        fc = data["function_call"]
        if fc.get("name"):
            return [{"name": fc["name"], "args": fc.get("args", {})}]

    tool_name = data.get("tool_name") or data.get("name")
    if isinstance(tool_name, str):
        if tool_name.lower() in ("none", ""):
            return []
        tool_args = data.get("tool_args", data.get("args", {}))
        return [{"name": tool_name, "args": tool_args if isinstance(tool_args, dict) else {}}]

    return None


def _invoke_workspace_ask(
    ask_callable: Callable[..., Any], user_query: str
) -> Optional[List[Dict[str, Any]]]:
    """Invoke the workspace `ask` helper with registered Gemini tool schemas."""
    system_prompt = (
        "You are BiteSpeed Hyperlocal's support router. Choose the appropriate "
        "tool(s) from the registered schemas and reply ONLY with JSON in the format "
        '{"calls": [{"name": "<tool_name>", "args": {...}}]}. '
        'If no tool applies, reply with {"calls": []}. '
        f"Registered tool schemas: {json.dumps(TOOL_SCHEMAS)}"
    )
    try:
        try:
            raw = ask_callable(user_query, system=system_prompt, json=True)
        except TypeError:
            raw = ask_callable(user_query)
        return _parse_ask_response(raw)
    except Exception:
        return None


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
            parts.append(f"Tool '{name}' failed: {res.get('error')}")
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
    """Process a natural language support query through the agent tool loop.

    Attempts to invoke the workspace `ask` helper (or `ask_fn`) with registered
    Gemini tool schemas, falling back to deterministic intent/parameter parsing
    if `ask` is unavailable or returns an unparseable response.

    Args:
        user_query: Customer support message or request string.
        ask_fn: Optional override callable for the `ask` helper (useful in tests).

    Returns:
        Dictionary with keys `status`, `actions_taken`, `response`, and
        `execution_time_ms`.
    """
    start_time = time.perf_counter()

    if not isinstance(user_query, str) or not user_query.strip():
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return {
            "status": "error",
            "actions_taken": [],
            "response": "user_query must be a non-empty string.",
            "execution_time_ms": elapsed_ms,
        }

    cleaned_query = user_query.strip()
    active_ask = ask_fn if ask_fn is not None else ask

    planned_calls: Optional[List[Dict[str, Any]]] = None
    if active_ask is not None:
        planned_calls = _invoke_workspace_ask(active_ask, cleaned_query)

    if planned_calls is None:
        planned_calls = _extract_tool_calls_from_query(cleaned_query)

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
