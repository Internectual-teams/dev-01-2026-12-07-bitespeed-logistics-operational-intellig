"""Unit tests for part3_python_oop OrderManager engine and Order models."""

import csv
from pathlib import Path

import pytest

from part3_python_oop import (
    DuplicateOrderError,
    Order,
    OrderItem,
    OrderManager,
    OrderNotFoundError,
    OrderStatus,
)


def _make_order(
    order_id: str = "ORD-BLR-1001",
    customer_id: str = "CUST-001",
    city: str = "Bengaluru",
    kitchen_id: str = "DK-IND-01",
    status: str = OrderStatus.CREATED.value,
) -> Order:
    return Order(
        order_id=order_id,
        customer_id=customer_id,
        city=city,
        kitchen_id=kitchen_id,
        items=[
            OrderItem(sku="SKU-BIR-01", name="Hyderabadi Dum Biryani", quantity=2, unit_price=249.50),
            OrderItem(sku="SKU-RAITA-01", name="Burhani Raita", quantity=1, unit_price=49.00),
        ],
        status=status,
        delivery_eta_minutes=28,
        created_at="2026-12-09T06:00:00+00:00",
    )


class TestEncapsulationAndDictionaryOps:
    """Verify private dictionary encapsulation and core dict operations."""

    def test_internal_order_map_is_private(self) -> None:
        manager = OrderManager()
        assert not hasattr(manager, "orders")
        assert not hasattr(manager, "_orders")
        # Double-underscore name mangling keeps __orders private
        assert hasattr(manager, "_OrderManager__orders")

    def test_add_and_get_order(self) -> None:
        manager = OrderManager()
        order = _make_order("ORD-BLR-1001")

        manager.add_order(order)

        assert len(manager) == 1
        assert "ORD-BLR-1001" in manager
        fetched = manager.get_order("ORD-BLR-1001")
        assert fetched is order
        assert fetched.total_amount == 548.00
        assert fetched.item_count == 3

    def test_add_duplicate_order_raises_error(self) -> None:
        manager = OrderManager()
        manager.add_order(_make_order("ORD-BLR-1001"))

        with pytest.raises(DuplicateOrderError, match="ORD-BLR-1001"):
            manager.add_order(_make_order("ORD-BLR-1001"))

    def test_add_non_order_raises_type_error(self) -> None:
        manager = OrderManager()

        with pytest.raises(TypeError, match="Expected an Order instance"):
            manager.add_order({"order_id": "ORD-INVALID"})  # type: ignore[arg-type]

    def test_list_orders_returns_copy(self) -> None:
        manager = OrderManager()
        order = _make_order("ORD-HYD-2001", city="Hyderabad", kitchen_id="DK-BANJARA-02")
        manager.add_order(order)

        orders_copy = manager.list_orders()
        orders_copy.clear()

        assert len(manager) == 1
        assert manager.get_order("ORD-HYD-2001") is order


class TestOrderLookupFailures:
    """Verify explicit failure handling when looking up missing orders."""

    def test_get_order_on_empty_manager_raises_not_found(self) -> None:
        manager = OrderManager()

        with pytest.raises(OrderNotFoundError, match="ORD-MISSING"):
            manager.get_order("ORD-MISSING")

    def test_get_order_unknown_id_raises_not_found(self) -> None:
        manager = OrderManager()
        manager.add_order(_make_order("ORD-BLR-1001"))

        assert "ORD-UNKNOWN" not in manager
        with pytest.raises(OrderNotFoundError, match="ORD-UNKNOWN"):
            manager.get_order("ORD-UNKNOWN")

    def test_cancel_missing_order_raises_not_found(self) -> None:
        manager = OrderManager()

        with pytest.raises(OrderNotFoundError, match="ORD-404"):
            manager.cancel_order("ORD-404")


class TestCancelOrder:
    """Verify status transition rules for cancel_order."""

    def test_cancel_order_succeeds_when_status_is_created(self) -> None:
        manager = OrderManager()
        order = _make_order("ORD-BLR-1001", status=OrderStatus.CREATED.value)
        manager.add_order(order)

        result = manager.cancel_order("ORD-BLR-1001")

        assert result is True
        assert manager.get_order("ORD-BLR-1001").status == "CANCELLED"

    @pytest.mark.parametrize(
        "non_created_status",
        [
            OrderStatus.CONFIRMED.value,
            OrderStatus.PREPARING.value,
            OrderStatus.DISPATCHED.value,
            OrderStatus.DELIVERED.value,
            OrderStatus.CANCELLED.value,
        ],
    )
    def test_cancel_order_does_not_update_when_status_is_not_created(
        self, non_created_status: str
    ) -> None:
        manager = OrderManager()
        order = _make_order("ORD-HYD-3001", city="Hyderabad", status=non_created_status)
        manager.add_order(order)

        result = manager.cancel_order("ORD-HYD-3001")

        assert result is False
        assert manager.get_order("ORD-HYD-3001").status == non_created_status


class TestCsvExport:
    """Verify orders_export.csv generation and shared contract compliance."""

    def test_export_to_csv_writes_contract_fields_and_rows(self, tmp_path: Path) -> None:
        manager = OrderManager()
        order_1 = _make_order("ORD-BLR-1001", customer_id="CUST-10", city="Bengaluru")
        order_2 = _make_order(
            "ORD-HYD-2002",
            customer_id="CUST-20",
            city="Hyderabad",
            kitchen_id="DK-MADHAPUR-03",
            status=OrderStatus.DISPATCHED.value,
        )
        manager.add_order(order_1)
        manager.add_order(order_2)
        manager.cancel_order("ORD-BLR-1001")

        csv_path = tmp_path / "orders_export.csv"
        written_path = manager.export_to_csv(csv_path)

        assert written_path == csv_path
        assert csv_path.exists()

        with csv_path.open(mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == list(OrderManager.CSV_CONTRACT_FIELDS)
            rows = list(reader)

        assert len(rows) == 2
        assert rows[0] == {
            "order_id": "ORD-BLR-1001",
            "customer_id": "CUST-10",
            "city": "Bengaluru",
            "kitchen_id": "DK-IND-01",
            "item_count": "3",
            "total_amount": "548.00",
            "status": "CANCELLED",
            "delivery_eta_minutes": "28",
            "created_at": "2026-12-09T06:00:00+00:00",
        }
        assert rows[1]["order_id"] == "ORD-HYD-2002"
        assert rows[1]["city"] == "Hyderabad"
        assert rows[1]["status"] == "DISPATCHED"

    def test_export_to_csv_empty_manager_writes_header_only(self, tmp_path: Path) -> None:
        manager = OrderManager()
        csv_path = tmp_path / "orders_export.csv"

        manager.export_to_csv(csv_path)

        with csv_path.open(mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == list(OrderManager.CSV_CONTRACT_FIELDS)
            assert list(reader) == []
