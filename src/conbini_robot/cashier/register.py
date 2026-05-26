"""
conbini.register
================
Handles the POS register: scanning items, managing the cart, and checkout.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from .items import Item, CATALOG, get_item
from .packing import pack, PackingResult


@dataclass
class CartLine:
    item: Item
    quantity: int = 1

    @property
    def subtotal(self) -> int:
        return self.item.price * self.quantity


class Register:
    """
    Simulates a convenience store POS register.

    Usage:
        reg = Register()
        reg.scan("milk")
        reg.scan("eggs")
        reg.scan("chips")
        result = reg.checkout()
        print(result.packing.explain())
    """

    def __init__(self):
        self._cart: List[CartLine] = []

    # ── Scanning ──────────────────────────────────────────────────────────────

    def scan(self, item_id: str, quantity: int = 1) -> Item:
        """
        Scan an item by ID. Adds it to the cart.
        Raises ValueError if the item_id is not in the catalog.
        """
        item = get_item(item_id)
        if item is None:
            raise ValueError(
                f"Item '{item_id}' not found in catalog. "
                f"Available IDs: {list(CATALOG.keys())}"
            )
        # Check if already in cart → increment quantity
        for line in self._cart:
            if line.item.id == item_id:
                line.quantity += quantity
                print(f"  [SCAN]  {item.icon} {item.name}  ×{line.quantity}  ¥{line.subtotal}")
                return item

        self._cart.append(CartLine(item=item, quantity=quantity))
        print(f"  [SCAN]  {item.icon} {item.name}  ×{quantity}  ¥{item.price * quantity}")
        return item

    def remove(self, item_id: str) -> None:
        """Remove an item from the cart entirely."""
        self._cart = [l for l in self._cart if l.item.id != item_id]

    def clear(self) -> None:
        """Empty the cart."""
        self._cart = []

    # ── Cart inspection ───────────────────────────────────────────────────────

    @property
    def cart(self) -> List[CartLine]:
        return list(self._cart)

    @property
    def total(self) -> int:
        return sum(line.subtotal for line in self._cart)

    @property
    def item_count(self) -> int:
        return sum(line.quantity for line in self._cart)

    def print_receipt(self) -> None:
        """Print an itemised receipt to stdout."""
        print("\n" + "─" * 40)
        print("  RECEIPT")
        print("─" * 40)
        for line in self._cart:
            name = f"{line.item.icon} {line.item.name}"
            price_str = f"¥{line.subtotal}"
            qty_str = f"×{line.quantity}" if line.quantity > 1 else "  "
            print(f"  {name:<28} {qty_str}  {price_str:>6}")
        print("─" * 40)
        print(f"  {'TOTAL':<33} ¥{self.total:>5}")
        print("─" * 40 + "\n")

    # ── Checkout ──────────────────────────────────────────────────────────────

    def checkout(self) -> "CheckoutResult":
        """
        Finalise the transaction.
        Returns a CheckoutResult with the receipt and packing plan.
        """
        if not self._cart:
            raise ValueError("Cart is empty — nothing to check out.")

        all_items = []
        for line in self._cart:
            all_items.extend([line.item] * line.quantity)

        packing = pack(all_items)

        result = CheckoutResult(
            cart=list(self._cart),
            total=self.total,
            packing=packing,
        )
        self.clear()
        return result


@dataclass
class CheckoutResult:
    cart: List[CartLine]
    total: int
    packing: PackingResult

    def summary(self) -> str:
        lines = []
        lines.append("\n" + "═" * 44)
        lines.append("  CHECKOUT SUMMARY")
        lines.append("═" * 44)
        for line in self.cart:
            name = f"{line.item.icon} {line.item.name}"
            lines.append(f"  {name:<30} ¥{line.subtotal:>5}")
        lines.append("─" * 44)
        lines.append(f"  {'TOTAL':<30} ¥{self.total:>5}")
        lines.append("═" * 44)
        lines.append("\n  PACKING PLAN:")
        lines.append(self.packing.explain())
        return "\n".join(lines)
