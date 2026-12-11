"""Unit tests for part3_python_oop.models (OrderItem and Order)."""

from dataclasses import is_dataclass

import pytest

from part3_python_oop.models import ALLOWED_STATUSES, Order, OrderItem


class TestOrderItem:
    def test_order_item_is_dataclass(self) -> None:
        assert is_dataclass(OrderItem)

    def test_valid_order_item_creation(self) -> None:
        item = OrderItem(item_id="ITM-1", name="Masala Dosa", price=120, qty=2)
        assert item.item_id == "ITM-1"
        assert item.name == "Masala Dosa"
        assert item.price == 120.0
        assert isinstance(item.price, float)
        assert item.qty == 2
        assert item.subtotal() == 240.0

    def test_zero_price_allowed_for_complimentary_item(self) -> None:
        item = OrderItem(item_id="ITM-FREE", name="Cutlery Pack", price=0.0, qty=1)
        assert item.subtotal() == 0.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"item_id": "", "name": "Dosa", "price": 100.0, "qty": 1},
            {"item_id": "   ", "name": "Dosa", "price": 100.0, "qty": 1},
            {"item_id": "ITM-1", "name": "", "price": 100.0, "qty": 1},
            {"item_id": "ITM-1", "name": "Dosa", "price": -10.0, "qty": 1},
            {"item_id": "ITM-1", "name": "Dosa", "price": True, "qty": 1},
            {"item_id": "ITM-1", "name": "Dosa", "price": 100.0, "qty": 0},
            {"item_id": "ITM-1", "name": "Dosa", "price": 100.0, "qty": -2},
            {"item_id": "ITM-1", "name": "Dosa", "price": 100.0, "qty": True},
        ],
    )
    def test_invalid_order_item_raises_value_error(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            OrderItem(**kwargs)


class TestOrder:
    def test_order_is_dataclass(self) -> None:
        assert is_dataclass(Order)

    def test_default_order_fields(self) -> None:
        order = Order(order_id="ORD-1", customer_id="CUST-1")
        assert order.items == []
        assert order.status == "CREATED"
        assert len(order) == 0
        assert order.calculate_total() == 0.0

    def test_len_returns_number_of_line_items(self) -> None:
        items = [
            OrderItem("I1", "Biryani", 250.0, 3),
            OrderItem("I2", "Raita", 40.0, 2),
        ]
        order = Order(order_id="ORD-2", customer_id="CUST-2", items=items)
        assert len(order) == 2

    def test_str_representation(self) -> None:
        items = [OrderItem("I1", "Idli", 50.0, 2)]
        order = Order(order_id="ORD-3", customer_id="CUST-9", items=items)
        rendered = str(order)
        assert "ORD-3" in rendered
        assert "CUST-9" in rendered
        assert "CREATED" in rendered
        assert "items=1" in rendered
        assert "100.00" in rendered

    def test_calculate_total_sums_price_times_qty(self) -> None:
        items = [
            OrderItem("I1", "Paneer Tikka", 199.99, 3),
            OrderItem("I2", "Naan", 45.5, 2),
        ]
        order = Order(order_id="ORD-4", customer_id="CUST-4", items=items)
        assert order.calculate_total() == 690.97

    def test_invalid_initial_status_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Invalid status"):
            Order(order_id="ORD-5", customer_id="CUST-5", status="PENDING")

    def test_invalid_items_type_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="OrderItem"):
            Order(order_id="ORD-6", customer_id="CUST-6", items=["not-an-item"])  # type: ignore[list-item]

    @pytest.mark.parametrize("status", ALLOWED_STATUSES)
    def test_all_allowed_statuses_accepted_at_init(self, status: str) -> None:
        order = Order(order_id="ORD-7", customer_id="CUST-7", status=status)
        assert order.status == status


class TestOrderStateTransitions:
    def test_valid_happy_path_created_dispatched_delivered(self) -> None:
        order = Order(order_id="ORD-10", customer_id="CUST-10")
        assert order.can_transition_to("DISPATCHED") is True
        order.transition_to("DISPATCHED")
        assert order.status == "DISPATCHED"

        assert order.can_transition_to("DELIVERED") is True
        order.transition_to("DELIVERED")
        assert order.status == "DELIVERED"

    @pytest.mark.parametrize("initial_status", ["CREATED", "DISPATCHED"])
    def test_valid_cancellation_from_active_states(self, initial_status: str) -> None:
        order = Order(order_id="ORD-11", customer_id="CUST-11", status=initial_status)
        order.transition_to("CANCELLED")
        assert order.status == "CANCELLED"

    @pytest.mark.parametrize(
        "start_status,target_status",
        [
            ("CREATED", "DELIVERED"),
            ("CREATED", "CREATED"),
            ("DISPATCHED", "CREATED"),
            ("DISPATCHED", "DISPATCHED"),
            ("DELIVERED", "CREATED"),
            ("DELIVERED", "DISPATCHED"),
            ("DELIVERED", "CANCELLED"),
            ("CANCELLED", "CREATED"),
            ("CANCELLED", "DISPATCHED"),
            ("CANCELLED", "DELIVERED"),
        ],
    )
    def test_invalid_state_transitions_raise_value_error(
        self, start_status: str, target_status: str
    ) -> None:
        order = Order(order_id="ORD-12", customer_id="CUST-12", status=start_status)
        assert order.can_transition_to(target_status) is False
        with pytest.raises(ValueError, match="Cannot transition"):
            order.transition_to(target_status)
        assert order.status == start_status

    def test_unknown_target_status_raises_value_error(self) -> None:
        order = Order(order_id="ORD-13", customer_id="CUST-13")
        with pytest.raises(ValueError, match="Invalid status"):
            order.transition_to("UNKNOWN")
