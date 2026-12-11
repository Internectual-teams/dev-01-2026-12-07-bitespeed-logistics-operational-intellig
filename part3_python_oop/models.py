"""Domain models and exceptions for BiteSpeed Hyperlocal order management."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class OrderStatus(str, Enum):
    """Lifecycle states for a BiteSpeed Hyperlocal delivery order."""

    CREATED = "CREATED"
    CONFIRMED = "CONFIRMED"
    PREPARING = "PREPARING"
    DISPATCHED = "DISPATCHED"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"


class OrderNotFoundError(LookupError):
    """Raised when an order ID cannot be found in the OrderManager."""


class DuplicateOrderError(ValueError):
    """Raised when attempting to add an order with an existing order_id."""


@dataclass(frozen=True)
class OrderItem:
    """Represents a single line item within a customer order."""

    sku: str
    name: str
    quantity: int
    unit_price: float

    def __post_init__(self) -> None:
        if not self.sku.strip():
            raise ValueError("Item SKU must not be empty.")
        if not self.name.strip():
            raise ValueError("Item name must not be empty.")
        if self.quantity <= 0:
            raise ValueError("Item quantity must be positive.")
        if self.unit_price < 0:
            raise ValueError("Item unit_price cannot be negative.")

    @property
    def subtotal(self) -> float:
        """Return total price for this line item."""
        return round(self.quantity * self.unit_price, 2)


@dataclass
class Order:
    """Represents a hyperlocal dark-kitchen order composed of OrderItems."""

    order_id: str
    customer_id: str
    city: str
    kitchen_id: str
    items: list[OrderItem] = field(default_factory=list)
    status: str = OrderStatus.CREATED.value
    delivery_eta_minutes: int = 30
    total_amount: float | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        if not self.order_id.strip():
            raise ValueError("order_id must not be empty.")
        if not self.customer_id.strip():
            raise ValueError("customer_id must not be empty.")
        if not self.city.strip():
            raise ValueError("city must not be empty.")
        if not self.kitchen_id.strip():
            raise ValueError("kitchen_id must not be empty.")
        if self.delivery_eta_minutes <= 0:
            raise ValueError("delivery_eta_minutes must be positive.")

        valid_statuses = {s.value for s in OrderStatus}
        if self.status not in valid_statuses:
            raise ValueError(
                f"Invalid status '{self.status}'. Must be one of {sorted(valid_statuses)}."
            )

        if self.total_amount is None:
            self.total_amount = round(sum(item.subtotal for item in self.items), 2)
        elif self.total_amount < 0:
            raise ValueError("total_amount cannot be negative.")

    @property
    def item_count(self) -> int:
        """Return total unit count across all items in the order."""
        return sum(item.quantity for item in self.items)
