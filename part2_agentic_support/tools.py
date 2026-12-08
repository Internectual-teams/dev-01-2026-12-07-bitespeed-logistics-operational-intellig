"""Support execution tools and Gemini API function schema declarations.

Provides deterministic order tracking and delay-based refund calculation
functions with strict input validation, alongside Gemini-compatible JSON
Schema declarations for structured tool calling.
"""

import hashlib
import math
from typing import Any, Dict, List

_MOCK_STATUSES: List[str] = [
    "Preparing at Kitchen",
    "Picked Up by Rider",
    "Out for Delivery",
    "Delayed in Transit",
    "Arriving Soon",
]

_MOCK_LOCATIONS: List[str] = [
    "Indiranagar Dark Kitchen, Bengaluru",
    "Koramangala 4th Block, Bengaluru",
    "HSR Layout Sector 2, Bengaluru",
    "Banjara Hills Road No. 12, Hyderabad",
    "Madhapur HITEC City, Hyderabad",
    "Jubilee Hills Checkpost, Hyderabad",
]


def track_order(order_id: str) -> Dict[str, Any]:
    """Look up the current delivery status and mock location for an order.

    Args:
        order_id: Non-blank string identifier for the customer order.

    Returns:
        Dictionary containing the normalized order_id, delivery status,
        current mock location, and estimated remaining minutes.

    Raises:
        ValueError: If order_id is not a string or is blank/whitespace-only.
    """
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("order_id must be a non-empty string.")

    normalized_id = order_id.strip()
    digest = int(hashlib.sha256(normalized_id.encode("utf-8")).hexdigest(), 16)

    status = _MOCK_STATUSES[digest % len(_MOCK_STATUSES)]
    location = _MOCK_LOCATIONS[(digest // len(_MOCK_STATUSES)) % len(_MOCK_LOCATIONS)]
    eta_minutes = 5 + (digest % 40)

    return {
        "order_id": normalized_id,
        "status": status,
        "location": location,
        "eta_minutes": eta_minutes,
    }


def calculate_refund(order_amount: float, delay_minutes: int) -> Dict[str, Any]:
    """Calculate customer refund eligibility and amount based on delivery delay.

    Policy:
        - delay_minutes > 60: 100% refund
        - delay_minutes > 30: 50% refund
        - delay_minutes <= 30: 0% refund (not eligible)

    Args:
        order_amount: Non-negative monetary value of the order.
        delay_minutes: Non-negative delivery delay duration in minutes.

    Returns:
        Dictionary with eligibility flag, order_amount, delay_minutes,
        refund_percentage, refund_amount, and explanation reason.

    Raises:
        ValueError: If order_amount or delay_minutes is invalid or negative.
    """
    if isinstance(order_amount, bool) or not isinstance(order_amount, (int, float)):
        raise ValueError("order_amount must be a numeric value.")
    if math.isnan(order_amount) or math.isinf(order_amount):
        raise ValueError("order_amount must be a finite number.")
    if order_amount < 0:
        raise ValueError("order_amount cannot be negative.")

    if isinstance(delay_minutes, bool) or not isinstance(delay_minutes, int):
        raise ValueError("delay_minutes must be an integer.")
    if delay_minutes < 0:
        raise ValueError("delay_minutes cannot be negative.")

    amount = float(order_amount)

    if delay_minutes > 60:
        refund_percentage = 100
        reason = "Full (100%) refund applied because delay exceeded 60 minutes."
    elif delay_minutes > 30:
        refund_percentage = 50
        reason = "Partial (50%) refund applied because delay exceeded 30 minutes."
    else:
        refund_percentage = 0
        reason = "No refund applicable for delays of 30 minutes or less."

    refund_amount = round(amount * (refund_percentage / 100.0), 2)

    return {
        "eligible": refund_percentage > 0,
        "order_amount": round(amount, 2),
        "delay_minutes": delay_minutes,
        "refund_percentage": refund_percentage,
        "refund_amount": refund_amount,
        "reason": reason,
    }


track_order_schema: Dict[str, Any] = {
    "name": "track_order",
    "description": (
        "Track a BiteSpeed Hyperlocal food delivery order by order ID to "
        "retrieve its current status, mock rider/kitchen location, and ETA."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "order_id": {
                "type": "STRING",
                "description": "Unique order identifier, e.g. 'ORD-1042'.",
            }
        },
        "required": ["order_id"],
    },
}

calculate_refund_schema: Dict[str, Any] = {
    "name": "calculate_refund",
    "description": (
        "Calculate the refund amount for a delayed order based on BiteSpeed "
        "policy: 50% refund if delay > 30 minutes, 100% refund if delay > 60 minutes."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "order_amount": {
                "type": "NUMBER",
                "description": "Total order amount in INR (must be non-negative).",
            },
            "delay_minutes": {
                "type": "INTEGER",
                "description": "Delivery delay in minutes beyond promised ETA (must be non-negative).",
            },
        },
        "required": ["order_amount", "delay_minutes"],
    },
}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    track_order_schema,
    calculate_refund_schema,
]

GEMINI_TOOLS: List[Dict[str, Any]] = [
    {"function_declarations": TOOL_SCHEMAS}
]

TOOL_REGISTRY: Dict[str, Any] = {
    "track_order": track_order,
    "calculate_refund": calculate_refund,
}

