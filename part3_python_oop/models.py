"""Order and OrderItem dataclasses and state transition domain models."""

from dataclasses import dataclass, field

ALLOWED_STATUSES: tuple[str, ...] = (
    "CREATED",
    "DISPATCHED",
    "CANCELLED",
    "DELIVERED",
)

VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    "CREATED": frozenset({"DISPATCHED", "CANCELLED"}),
    "DISPATCHED": frozenset({"DELIVERED", "CANCELLED"}),
    "CANCELLED": frozenset(),
    "DELIVERED": frozenset(),
}


@dataclass
class OrderItem:
    """Represents a single line item within a BiteSpeed food delivery order."""

    item_id: str
    name: str
    price: float
    qty: int

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("item_id must be a non-empty string.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")
        if isinstance(self.price, bool) or not isinstance(self.price, (int, float)) or self.price < 0:
            raise ValueError("price must be a non-negative number.")
        if isinstance(self.qty, bool) or not isinstance(self.qty, int) or self.qty <= 0:
            raise ValueError("qty must be a positive integer.")
        self.price = float(self.price)

    def subtotal(self) -> float:
        """Return the line-item total (price * qty)."""
        return round(self.price * self.qty, 2)


@dataclass
class Order:
    """Represents a customer order with item management and validated state transitions."""

    order_id: str
    customer_id: str
    items: list[OrderItem] = field(default_factory=list)
    status: str = "CREATED"

    def __post_init__(self) -> None:
        if not isinstance(self.order_id, str) or not self.order_id.strip():
            raise ValueError("order_id must be a non-empty string.")
        if not isinstance(self.customer_id, str) or not self.customer_id.strip():
            raise ValueError("customer_id must be a non-empty string.")
        if not isinstance(self.items, list) or not all(
            isinstance(item, OrderItem) for item in self.items
        ):
            raise TypeError("items must be a list of OrderItem instances.")
        if self.status not in ALLOWED_STATUSES:
            raise ValueError(
                f"Invalid status '{self.status}'. Allowed statuses: {ALLOWED_STATUSES}"
            )

    def __len__(self) -> int:
        """Return the number of line items in the order."""
        return len(self.items)

    def __str__(self) -> str:
        """Return a human-readable summary of the order."""
        return (
            f"Order({self.order_id} | customer={self.customer_id} | "
            f"status={self.status} | items={len(self)} | "
            f"total=INR {self.calculate_total():.2f})"
        )

    def calculate_total(self) -> float:
        """Sum price * qty across all items in the order."""
        return round(sum(item.price * item.qty for item in self.items), 2)

    def can_transition_to(self, new_status: str) -> bool:
        """Return True if transitioning from the current status to new_status is valid."""
        return new_status in VALID_TRANSITIONS.get(self.status, frozenset())

    def transition_to(self, new_status: str) -> None:
        """Validate and apply a status transition for this order."""
        if new_status not in ALLOWED_STATUSES:
            raise ValueError(
                f"Invalid status '{new_status}'. Allowed statuses: {ALLOWED_STATUSES}"
            )
        if not self.can_transition_to(new_status):
            raise ValueError(
                f"Cannot transition order '{self.order_id}' "
                f"from '{self.status}' to '{new_status}'."
            )
        self.status = new_status
