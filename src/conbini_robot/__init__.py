"""
conbini_robot — Humanoid robot for Japanese convenience stores.

Subpackages
-----------
- perception: vision + audio + fusion
- product_kb: product knowledge base (JAN + visual embeddings)
- dialog: bilingual dialog engine and TTS
- cashier: register / packing / staff simulation
- stocking: shelf stocking logic (TBD)
- robot_control: low-level motion and actions
"""
__version__ = "0.2.0"

# Convenience re-exports from cashier (preserves historical `from conbini_robot import ConbiniStaff`)
from .cashier import (
    Item, Category, TempType, CATALOG, get_item, list_catalog,
    pack, PackingResult, Bag, BagLayer,
    Register, CartLine, CheckoutResult,
    ConbiniStaff,
)

__all__ = [
    "Item", "Category", "TempType", "CATALOG", "get_item", "list_catalog",
    "pack", "PackingResult", "Bag", "BagLayer",
    "Register", "CartLine", "CheckoutResult",
    "ConbiniStaff",
]
