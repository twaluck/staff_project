"""
conbini — Japanese Convenience Store Staff Simulator
=====================================================
A Python library that simulates a Japanese conbini (convenience store) staff member.

Features
--------
- Greeting customers (Japanese style)
- POS register: scan items, manage cart, checkout
- Smart packing: weight, temperature, and fragility rules
- AI-powered natural language via Anthropic SDK (optional)

Quick start
-----------
    from conbini import ConbiniStaff, Register, CATALOG, list_catalog

    # See what items are available
    list_catalog()

    # Set up staff and register
    staff = ConbiniStaff(name="Yuki", use_ai=False)   # use_ai=True needs ANTHROPIC_API_KEY
    reg   = Register()

    # Customer walks in
    print(staff.greet())

    # Scan items
    reg.scan("milk")
    reg.scan("eggs")
    reg.scan("chips")
    reg.scan("bento")
    reg.scan("icecream")

    # Checkout
    result = reg.checkout()
    print(result.summary())                    # receipt + packing plan
    print(staff.announce_checkout(result))     # staff speech
"""

from .items import Item, Category, TempType, CATALOG, get_item, list_catalog
from .packing import pack, PackingResult, Bag, BagLayer
from .register import Register, CartLine, CheckoutResult
from .staff import ConbiniStaff

__all__ = [
    # Items
    "Item", "Category", "TempType", "CATALOG", "get_item", "list_catalog",
    # Packing
    "pack", "PackingResult", "Bag", "BagLayer",
    # Register
    "Register", "CartLine", "CheckoutResult",
    # Staff
    "ConbiniStaff",
]

__version__ = "1.0.0"
