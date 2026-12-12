"""Pytest unit tests for BiteSpeed Hyperlocal Core Order Engine."""

from unittest.mock import patch

import pytest

from part3_python_oop.engine import (
    InvalidOrderStateError,
    Order,
    OrderItem,
    OrderManager,
    OrderNotFoundError,
    OrderStatus,
)


@pytest.fixture
def sample_items() -> list[OrderItem]:
    """Return a standard list of Bengaluru dark-kitchen order items."""
    return [
        OrderItem(item_id="ITEM-1", name="Hyderabadi Chicken Biryani", quantity=2, unit_price=280.0),
        OrderItem(item_id="ITEM-2", name="Mirchi Ka Salan", quantity=1, unit_price=95.5),
    ]


@pytest.fixture
def order_manager(sample_items: list[OrderItem]) -> OrderManager:
    """Return an OrderManager pre-populated with one pending Bengaluru order."""
    manager = OrderManager()
    manager.create_order(
        order_id="ORD-1001",
        customer_id="CUST-42",
        city="Bengaluru",
        items=sample_items,
        delivery_fee=35.0,
        discount=50.0,
    )
    return manager


def test_order_item_subtotal_and_validation() -> None:
    """Verify OrderItem computes subtotal accurately and rejects invalid inputs."""
    item = OrderItem(item_id="ITEM-10", name="Masala Dosa", quantity=3, unit_price=120.5)
    assert item.subtotal == 361.5

    with pytest.raises(ValueError, match="quantity must be greater than zero"):
        OrderItem(item_id="ITEM-11", name="Idli", quantity=0, unit_price=60.0)

    with pytest.raises(ValueError, match="unit_price cannot be negative"):
        OrderItem(item_id="ITEM-12", name="Vada", quantity=1, unit_price=-10.0)


def test_order_calculate_total_with_fee_and_discount(sample_items: list[OrderItem]) -> None:
    """Verify Order.calculate_total sums item subtotals, adds delivery_fee, and subtracts discount."""
    order = Order(
        order_id="ORD-2001",
        customer_id="CUST-1",
        city="Hyderabad",
        items=sample_items,
        delivery_fee=40.0,
        discount=55.5,
    )
    # (2 * 280.0 + 1 * 95.5) + 40.0 - 55.5 = 655.5 + 40.0 - 55.5 = 640.0
    assert order.calculate_total() == 640.0


def test_order_calculate_total_floors_at_zero(sample_items: list[OrderItem]) -> None:
    """Verify Order.calculate_total never returns a negative payable amount."""
    order = Order(
        order_id="ORD-2002",
        customer_id="CUST-2",
        city="Bengaluru",
        items=sample_items,
        delivery_fee=0.0,
        discount=5000.0,
    )
    assert order.calculate_total() == 0.0


def test_order_valid_lifecycle_transitions(sample_items: list[OrderItem]) -> None:
    """Verify an order can progress through the valid BiteSpeed delivery lifecycle."""
    order = Order(
        order_id="ORD-3001",
        customer_id="CUST-3",
        city="Bengaluru",
        items=sample_items,
    )
    assert order.status == OrderStatus.PENDING
    assert order.update_status(OrderStatus.CONFIRMED) == OrderStatus.CONFIRMED
    assert order.update_status(OrderStatus.PREPARING) == OrderStatus.PREPARING
    assert order.update_status(OrderStatus.OUT_FOR_DELIVERY) == OrderStatus.OUT_FOR_DELIVERY
    assert order.update_status(OrderStatus.DELIVERED) == OrderStatus.DELIVERED


def test_order_invalid_status_transitions_raise(sample_items: list[OrderItem]) -> None:
    """Verify skipping lifecycle stages or mutating terminal statuses raises InvalidOrderStateError."""
    order = Order(
        order_id="ORD-3002",
        customer_id="CUST-4",
        city="Hyderabad",
        items=sample_items,
    )

    with pytest.raises(InvalidOrderStateError, match="PENDING to DELIVERED"):
        order.update_status(OrderStatus.DELIVERED)

    order.update_status(OrderStatus.CONFIRMED)
    order.update_status(OrderStatus.PREPARING)
    order.update_status(OrderStatus.OUT_FOR_DELIVERY)
    order.update_status(OrderStatus.DELIVERED)

    with pytest.raises(InvalidOrderStateError, match="DELIVERED to CONFIRMED"):
        order.update_status(OrderStatus.CONFIRMED)


@pytest.mark.parametrize(
    "cancellable_status",
    [OrderStatus.PENDING, OrderStatus.CONFIRMED, OrderStatus.PREPARING],
)
def test_order_cancellation_succeeds_in_cancellable_states(
    sample_items: list[OrderItem],
    cancellable_status: OrderStatus,
) -> None:
    """Verify orders in PENDING, CONFIRMED, or PREPARING can be cancelled with a reason."""
    order = Order(
        order_id="ORD-4001",
        customer_id="CUST-5",
        city="Bengaluru",
        items=sample_items,
        status=cancellable_status,
    )

    result = order.cancel(reason="Kitchen out of stock")
    assert result == OrderStatus.CANCELLED
    assert order.status == OrderStatus.CANCELLED
    assert order.cancellation_reason == "Kitchen out of stock"


@pytest.mark.parametrize(
    "non_cancellable_status",
    [OrderStatus.OUT_FOR_DELIVERY, OrderStatus.DELIVERED, OrderStatus.CANCELLED],
)
def test_order_cancellation_blocked_for_delivered_or_dispatched_orders(
    sample_items: list[OrderItem],
    non_cancellable_status: OrderStatus,
) -> None:
    """Verify DELIVERED, OUT_FOR_DELIVERY, and CANCELLED orders cannot be cancelled."""
    order = Order(
        order_id="ORD-4002",
        customer_id="CUST-6",
        city="Hyderabad",
        items=sample_items,
        status=non_cancellable_status,
    )

    with pytest.raises(InvalidOrderStateError, match=non_cancellable_status.value):
        order.cancel(reason="Too late")

    assert order.status == non_cancellable_status


def test_order_manager_creation_lookup_and_filtering(
    order_manager: OrderManager,
    sample_items: list[OrderItem],
) -> None:
    """Verify OrderManager handles creation, duplicate/missing checks, and status filtering."""
    with pytest.raises(ValueError, match="already exists"):
        order_manager.create_order("ORD-1001", "CUST-42", "Bengaluru", sample_items)

    with pytest.raises(ValueError, match="at least one OrderItem"):
        order_manager.create_order("ORD-1002", "CUST-43", "Hyderabad", [])

    with pytest.raises(OrderNotFoundError, match="ORD-9999"):
        order_manager.get_order("ORD-9999")

    order_manager.create_order("ORD-1003", "CUST-44", "Hyderabad", sample_items)
    order_manager.update_order_status("ORD-1003", OrderStatus.CONFIRMED)

    pending_orders = order_manager.list_orders_by_status(OrderStatus.PENDING)
    confirmed_orders = order_manager.list_orders_by_status(OrderStatus.CONFIRMED)

    assert [o.order_id for o in pending_orders] == ["ORD-1001"]
    assert [o.order_id for o in confirmed_orders] == ["ORD-1003"]


def test_order_manager_cancel_order_delegation(order_manager: OrderManager) -> None:
    """Verify OrderManager.cancel_order cancels eligible orders and rejects delivered ones."""
    status = order_manager.cancel_order("ORD-1001", reason="Duplicate order")
    assert status == OrderStatus.CANCELLED
    assert order_manager.get_order("ORD-1001").cancellation_reason == "Duplicate order"

    with pytest.raises(InvalidOrderStateError, match="CANCELLED"):
        order_manager.cancel_order("ORD-1001")


@patch("part3_python_oop.engine.predict_delay_risk", return_value=0.82)
def test_order_manager_assess_delay_risk_calls_prediction_service(
    mock_predict,
    order_manager: OrderManager,
) -> None:
    """Verify OrderManager.assess_delay_risk invokes the external ML prediction API and stores score."""
    score = order_manager.assess_delay_risk("ORD-1001")

    assert score == 0.82
    assert order_manager.get_order("ORD-1001").delay_risk_score == 0.82
    mock_predict.assert_called_once_with(
        order_id="ORD-1001",
        city="Bengaluru",
        item_count=3,
        total_amount=640.5,
    )


@patch(
    "part3_python_oop.engine.predict_delay_risk",
    side_effect=ConnectionError("ML prediction service timeout"),
)
def test_order_manager_assess_delay_risk_handles_api_failure(
    mock_predict,
    order_manager: OrderManager,
) -> None:
    """Verify external prediction service failures propagate cleanly without corrupting order state."""
    with pytest.raises(ConnectionError, match="ML prediction service timeout"):
        order_manager.assess_delay_risk("ORD-1001")

    mock_predict.assert_called_once()
    assert order_manager.get_order("ORD-1001").delay_risk_score is None


def test_end_to_end_integration_demo_and_root_main() -> None:
    """Verify Parts 1, 2, 3, and 4 execute together end-to-end with zero errors."""
    import main as root_main
    from part3_python_oop.engine import run_end_to_end_demo

    result = run_end_to_end_demo(verbose=False)
    assert len(result["orders"]) == 2
    assert "cohort_summary" in result["analytics"]
    assert "funnel_summary" in result["analytics"]

    root_main.main()
