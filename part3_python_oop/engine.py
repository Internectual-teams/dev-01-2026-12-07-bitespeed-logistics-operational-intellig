"""Core OOP order engine and external delay-prediction integration for BiteSpeed Hyperlocal."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class OrderStatus(str, Enum):
    """Lifecycle states for a BiteSpeed Hyperlocal delivery order."""

    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    PREPARING = "PREPARING"
    OUT_FOR_DELIVERY = "OUT_FOR_DELIVERY"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"


class InvalidOrderStateError(ValueError):
    """Raised when an order status transition or cancellation violates business rules."""


class OrderNotFoundError(KeyError):
    """Raised when an order ID does not exist in OrderManager."""


ALLOWED_TRANSITIONS: dict[OrderStatus, set[OrderStatus]] = {
    OrderStatus.PENDING: {OrderStatus.CONFIRMED, OrderStatus.CANCELLED},
    OrderStatus.CONFIRMED: {OrderStatus.PREPARING, OrderStatus.CANCELLED},
    OrderStatus.PREPARING: {OrderStatus.OUT_FOR_DELIVERY, OrderStatus.CANCELLED},
    OrderStatus.OUT_FOR_DELIVERY: {OrderStatus.DELIVERED},
    OrderStatus.DELIVERED: set(),
    OrderStatus.CANCELLED: set(),
}

CANCELLABLE_STATUSES: frozenset[OrderStatus] = frozenset(
    {OrderStatus.PENDING, OrderStatus.CONFIRMED, OrderStatus.PREPARING}
)


def predict_delay_risk(
    order_id: str,
    city: str,
    item_count: int,
    total_amount: float,
) -> float:
    """Call the external ML delay-scoring API to estimate delivery delay probability.

    In production this dispatches an HTTP request to the predictive ML service.
    Unit tests patch this function via ``unittest.mock.patch``.
    """
    base_risk = 0.25 if city.strip().lower() == "bengaluru" else 0.20
    size_factor = min(0.5, item_count * 0.05)
    value_factor = 0.05 if total_amount > 1000 else 0.0
    return round(min(1.0, base_risk + size_factor + value_factor), 2)


@dataclass
class OrderItem:
    """Represents a single line item in a food delivery order."""

    item_id: str
    name: str
    quantity: int
    unit_price: float

    def __post_init__(self) -> None:
        if not self.item_id.strip():
            raise ValueError("item_id must be a non-empty string.")
        if not self.name.strip():
            raise ValueError("name must be a non-empty string.")
        if self.quantity <= 0:
            raise ValueError("quantity must be greater than zero.")
        if self.unit_price < 0:
            raise ValueError("unit_price cannot be negative.")

    @property
    def subtotal(self) -> float:
        """Return the line-item subtotal rounded to 2 decimal places."""
        return round(self.quantity * self.unit_price, 2)


@dataclass
class Order:
    """Core order entity encapsulating items, pricing, and lifecycle state."""

    order_id: str
    customer_id: str
    city: str
    items: list[OrderItem] = field(default_factory=list)
    delivery_fee: float = 0.0
    discount: float = 0.0
    status: OrderStatus = OrderStatus.PENDING
    delay_risk_score: float | None = None
    cancellation_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.order_id.strip():
            raise ValueError("order_id must be a non-empty string.")
        if not self.customer_id.strip():
            raise ValueError("customer_id must be a non-empty string.")
        if not self.city.strip():
            raise ValueError("city must be a non-empty string.")
        if self.delivery_fee < 0:
            raise ValueError("delivery_fee cannot be negative.")
        if self.discount < 0:
            raise ValueError("discount cannot be negative.")

    def calculate_total(self) -> float:
        """Calculate total payable amount: sum(item subtotals) + delivery_fee - discount."""
        items_total = sum(item.subtotal for item in self.items)
        return max(0.0, round(items_total + self.delivery_fee - self.discount, 2))

    def update_status(self, new_status: OrderStatus) -> OrderStatus:
        """Transition order to ``new_status`` if allowed by lifecycle rules."""
        if not isinstance(new_status, OrderStatus):
            raise InvalidOrderStateError(f"Invalid order status: {new_status!r}")
        if new_status not in ALLOWED_TRANSITIONS[self.status]:
            raise InvalidOrderStateError(
                f"Cannot transition order {self.order_id} from {self.status.value} to {new_status.value}."
            )
        self.status = new_status
        return self.status

    def cancel(self, reason: str = "Customer requested cancellation") -> OrderStatus:
        """Cancel the order if it is in a cancellable state."""
        if self.status not in CANCELLABLE_STATUSES:
            raise InvalidOrderStateError(
                f"Cannot cancel order {self.order_id} in status {self.status.value}."
            )
        self.status = OrderStatus.CANCELLED
        self.cancellation_reason = reason
        return self.status


class OrderManager:
    """Manages active orders, lifecycle transitions, and ML delay-risk scoring."""

    def __init__(self) -> None:
        self._orders: dict[str, Order] = {}

    def create_order(
        self,
        order_id: str,
        customer_id: str,
        city: str,
        items: list[OrderItem],
        delivery_fee: float = 0.0,
        discount: float = 0.0,
    ) -> Order:
        """Create and register a new order."""
        if order_id in self._orders:
            raise ValueError(f"Order {order_id} already exists.")
        if not items:
            raise ValueError("Order must contain at least one OrderItem.")
        order = Order(
            order_id=order_id,
            customer_id=customer_id,
            city=city,
            items=list(items),
            delivery_fee=delivery_fee,
            discount=discount,
        )
        self._orders[order_id] = order
        return order

    def get_order(self, order_id: str) -> Order:
        """Retrieve an order by ID or raise ``OrderNotFoundError``."""
        try:
            return self._orders[order_id]
        except KeyError as exc:
            raise OrderNotFoundError(f"Order {order_id} not found.") from exc

    def update_order_status(self, order_id: str, new_status: OrderStatus) -> OrderStatus:
        """Update the status of an existing order."""
        order = self.get_order(order_id)
        return order.update_status(new_status)

    def cancel_order(
        self,
        order_id: str,
        reason: str = "Customer requested cancellation",
    ) -> OrderStatus:
        """Cancel an existing order if its current status allows cancellation."""
        order = self.get_order(order_id)
        return order.cancel(reason=reason)

    def list_orders_by_status(self, status: OrderStatus) -> list[Order]:
        """Return all orders currently in the given status."""
        return [order for order in self._orders.values() if order.status == status]

    def assess_delay_risk(self, order_id: str) -> float:
        """Fetch ML delay-risk score for an order and store it on the order."""
        order = self.get_order(order_id)
        item_count = sum(item.quantity for item in order.items)
        score = predict_delay_risk(
            order_id=order.order_id,
            city=order.city,
            item_count=item_count,
            total_amount=order.calculate_total(),
        )
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"Delay risk score must be between 0.0 and 1.0, got {score}.")
        order.delay_risk_score = score
        return score


def _score_order_delay_ml(
    *,
    distance_km: float,
    driver_rating: float,
    order_prep_time_min: float,
    peak_hour_flag: int,
) -> dict:
    """Call Part 1 ML predict_delay_risk with graceful fallback on sklearn version skew."""
    from part1_ml_delay.predict_service import (
        THRESHOLD,
        fallback_prediction,
        predict_delay_risk as ml_predict_delay_risk,
    )

    try:
        return ml_predict_delay_risk(
            distance_km=distance_km,
            driver_rating=driver_rating,
            order_prep_time_min=order_prep_time_min,
            peak_hour_flag=peak_hour_flag,
        )
    except AttributeError:
        prob = fallback_prediction(
            distance_km=distance_km,
            driver_rating=driver_rating,
            order_prep_time_min=order_prep_time_min,
            peak_hour_flag=peak_hour_flag,
        )
        return {
            "high_delay_risk": int(prob >= THRESHOLD),
            "delay_probability": round(float(prob), 2),
        }


def run_end_to_end_demo(verbose: bool = True) -> dict:
    """Run BiteSpeed end-to-end integration across Parts 1, 2, 3, and 4."""
    from part2_agentic_support import dispatch_tool_call, process_tool_calls
    from part4_sql_analytics import build_database, run_sql_analytics

    manager = OrderManager()
    sample_scenarios = [
        {
            "order_id": "ORD-BLR-9001",
            "customer_id": "CUST-101",
            "city": "Bengaluru",
            "items": [OrderItem("ITM-1", "Hyderabadi Dum Biryani", 2, 320.0)],
            "delivery_fee": 40.0,
            "discount": 50.0,
            "distance_km": 8.5,
            "driver_rating": 3.4,
            "order_prep_time_min": 35.0,
            "peak_hour_flag": 1,
            "delay_minutes": 45,
        },
        {
            "order_id": "ORD-HYD-8002",
            "customer_id": "CUST-202",
            "city": "Hyderabad",
            "items": [OrderItem("ITM-2", "Mutton Haleem", 1, 310.0)],
            "delivery_fee": 30.0,
            "discount": 0.0,
            "distance_km": 2.4,
            "driver_rating": 4.8,
            "order_prep_time_min": 14.0,
            "peak_hour_flag": 0,
            "delay_minutes": 10,
        },
    ]

    order_summaries = []
    for scenario in sample_scenarios:
        order = manager.create_order(
            order_id=scenario["order_id"],
            customer_id=scenario["customer_id"],
            city=scenario["city"],
            items=scenario["items"],
            delivery_fee=scenario["delivery_fee"],
            discount=scenario["discount"],
        )
        manager.update_order_status(order.order_id, OrderStatus.CONFIRMED)
        manager.update_order_status(order.order_id, OrderStatus.PREPARING)

        # Part 1: ML Delay Risk Prediction
        ml_result = _score_order_delay_ml(
            distance_km=scenario["distance_km"],
            driver_rating=scenario["driver_rating"],
            order_prep_time_min=scenario["order_prep_time_min"],
            peak_hour_flag=scenario["peak_hour_flag"],
        )
        order.delay_risk_score = ml_result["delay_probability"]

        # Part 2: Agentic Support Tool Loop
        tool_calls = [{"name": "track_order", "args": {"order_id": order.order_id}}]
        if ml_result["high_delay_risk"] == 1:
            tool_calls.append(
                {
                    "name": "calculate_refund",
                    "args": {
                        "delay_minutes": scenario["delay_minutes"],
                        "order_amount": order.calculate_total(),
                    },
                }
            )
        support_results = process_tool_calls(tool_calls)
        _ = dispatch_tool_call("track_order", {"order_id": order.order_id})

        order_summaries.append(
            {
                "order_id": order.order_id,
                "city": order.city,
                "status": order.status.value,
                "total_amount": order.calculate_total(),
                "ml_prediction": ml_result,
                "support_results": support_results,
            }
        )

    # Part 4: SQL Retention & Funnel Analytics
    conn = build_database(":memory:")
    try:
        analytics_results = run_sql_analytics(conn=conn, export_funnel=False)
    finally:
        conn.close()

    if verbose:
        print("=" * 72)
        print("BiteSpeed Hyperlocal - Part 3 End-to-End Integration Demo")
        print("=" * 72)
        for item in order_summaries:
            pred = item["ml_prediction"]
            print(
                f"[{item['order_id']}] {item['city']} | Total=INR {item['total_amount']:.2f} | "
                f"Status={item['status']} | HighRisk={pred['high_delay_risk']} "
                f"(p={pred['delay_probability']:.2f})"
            )
            for call in item["support_results"]:
                print(f"    -> SupportTool[{call['tool_name']}]: {call['result']}")
        print("=" * 72)

    return {
        "orders": order_summaries,
        "analytics": analytics_results,
    }


if __name__ == "__main__":
    run_end_to_end_demo(verbose=True)
