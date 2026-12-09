"""Core OrderManager engine using composition and private encapsulation."""

from __future__ import annotations

import csv
from pathlib import Path

from .models import DuplicateOrderError, Order, OrderNotFoundError, OrderStatus


class OrderManager:
    """Manages Order lifecycles and exports contract-compliant CSV reports.

    Uses composition to hold and coordinate Order instances inside a private
    dictionary mapping ``order_id`` -> ``Order``.
    """

    CSV_CONTRACT_FIELDS: tuple[str, ...] = (
        "order_id",
        "customer_id",
        "city",
        "kitchen_id",
        "item_count",
        "total_amount",
        "status",
        "delivery_eta_minutes",
        "created_at",
    )

    def __init__(self) -> None:
        self.__orders: dict[str, Order] = {}

    def add_order(self, order: Order) -> None:
        """Add a new Order to the internal order map.

        Raises:
            TypeError: If ``order`` is not an ``Order`` instance.
            DuplicateOrderError: If ``order.order_id`` already exists.
        """
        if not isinstance(order, Order):
            raise TypeError(f"Expected an Order instance, got {type(order).__name__}.")
        if order.order_id in self.__orders:
            raise DuplicateOrderError(
                f"Order with order_id '{order.order_id}' already exists."
            )
        self.__orders[order.order_id] = order

    def get_order(self, order_id: str) -> Order:
        """Retrieve an Order by its order_id.

        Raises:
            OrderNotFoundError: If ``order_id`` is not present in the manager.
        """
        try:
            return self.__orders[order_id]
        except KeyError as exc:
            raise OrderNotFoundError(f"Order '{order_id}' not found.") from exc

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order only if its current status is 'CREATED'.

        Returns:
            True if the order status was 'CREATED' and updated to 'CANCELLED';
            False if the order exists but is in another status.

        Raises:
            OrderNotFoundError: If ``order_id`` does not exist.
        """
        order = self.get_order(order_id)
        if order.status != OrderStatus.CREATED.value:
            return False
        order.status = OrderStatus.CANCELLED.value
        return True

    def list_orders(self) -> list[Order]:
        """Return a shallow list copy of all managed orders."""
        return list(self.__orders.values())

    def export_to_csv(self, filepath: str | Path = "orders_export.csv") -> Path:
        """Export all managed orders to a CSV file matching the shared contract."""
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open(mode="w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(self.CSV_CONTRACT_FIELDS))
            writer.writeheader()
            for order in self.__orders.values():
                writer.writerow(
                    {
                        "order_id": order.order_id,
                        "customer_id": order.customer_id,
                        "city": order.city,
                        "kitchen_id": order.kitchen_id,
                        "item_count": order.item_count,
                        "total_amount": f"{order.total_amount:.2f}",
                        "status": order.status,
                        "delivery_eta_minutes": order.delivery_eta_minutes,
                        "created_at": order.created_at,
                    }
                )

        return output_path

    def __len__(self) -> int:
        return len(self.__orders)

    def __contains__(self, order_id: object) -> bool:
        return order_id in self.__orders
