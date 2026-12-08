"""Automated tool dispatcher and execution loop for BiteSpeed support agent."""

from typing import Any, Callable, Dict, Iterable, List

try:
    from part2_agentic_support.tools import calculate_refund, track_order
except ImportError:  # pragma: no cover - fallback when run inside folder
    from tools import calculate_refund, track_order

TOOL_DISPATCH_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "track_order": track_order,
    "calculate_refund": calculate_refund,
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

