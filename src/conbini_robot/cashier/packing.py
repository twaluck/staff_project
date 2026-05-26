"""
conbini.packing
===============
Rule-based engine that decides how to pack grocery items into bags.

Packing rules (highest priority first):
  1. Temperature separation  — frozen / hot / cold+room go into separate bags
  2. Bottom of bag           — heavy items first (stable base)
  3. Middle of bag           — medium items
  4. Top of bag              — fragile items (eggs, tofu, pudding)
  5. Very top / separate bag — crushable light items (bread, chips)
  6. Extra care note         — fragile items always get a verbal warning
"""

from dataclasses import dataclass, field
from typing import List, Dict
from .items import Item, Category, TempType


# ── Layer constants (lower number = closer to the bottom) ────────────────────

LAYER_BOTTOM   = 1
LAYER_MIDDLE   = 2
LAYER_TOP      = 3
LAYER_VERY_TOP = 4   # crushables go here

LAYER_LABELS = {
    LAYER_BOTTOM:   "Bottom  (heavy, stable base)",
    LAYER_MIDDLE:   "Middle  (medium weight)",
    LAYER_TOP:      "Top     (fragile / delicate)",
    LAYER_VERY_TOP: "Very top (crushable / light)",
}


@dataclass
class BagLayer:
    layer: int
    items: List[Item] = field(default_factory=list)

    @property
    def label(self) -> str:
        return LAYER_LABELS[self.layer]


@dataclass
class Bag:
    name: str                          # e.g. "Bag 1 (Cold/Room)"
    layers: Dict[int, BagLayer] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def add(self, item: Item) -> None:
        layer_num = _assign_layer(item)
        if layer_num not in self.layers:
            self.layers[layer_num] = BagLayer(layer=layer_num)
        self.layers[layer_num].items.append(item)

    def sorted_layers(self) -> List[BagLayer]:
        """Return layers from bottom (1) to top (4)."""
        return [self.layers[k] for k in sorted(self.layers)]

    def is_empty(self) -> bool:
        return all(not l.items for l in self.layers.values())


@dataclass
class PackingResult:
    bags: List[Bag]
    tips: List[str]

    def explain(self) -> str:
        """Return a human-readable packing explanation."""
        lines = []
        for bag in self.bags:
            lines.append(f"\n  ┌─ {bag.name} {'─' * max(0, 40 - len(bag.name))}┐")
            for layer in bag.sorted_layers():
                if not layer.items:
                    continue
                items_str = "  |  ".join(
                    f"{it.icon} {it.name} ({it.weight}g)" for it in layer.items
                )
                lines.append(f"  │  [{layer.label}]")
                lines.append(f"  │    → {items_str}")
            if bag.warnings:
                for w in bag.warnings:
                    lines.append(f"  │  ⚠  {w}")
            lines.append(f"  └{'─' * 44}┘")
        if self.tips:
            lines.append("\n  Tips:")
            for tip in self.tips:
                lines.append(f"    • {tip}")
        return "\n".join(lines)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _assign_layer(item: Item) -> int:
    """Decide which vertical layer an item belongs in."""
    # Crushable light items always go very top
    if item.category == Category.LIGHT:
        return LAYER_VERY_TOP
    # Fragile items go on top
    if item.category == Category.FRAGILE:
        return LAYER_TOP
    # Heavy items form the base
    if item.category == Category.HEAVY:
        return LAYER_BOTTOM
    # Medium items fill the middle
    return LAYER_MIDDLE


def _temp_group(item: Item) -> str:
    """Group items by temperature compatibility."""
    if item.temp == TempType.FROZEN:
        return "frozen"
    if item.temp == TempType.HOT:
        return "hot"
    return "cold_room"   # cold + room are fine together


# ── Public API ────────────────────────────────────────────────────────────────

def pack(items: List[Item]) -> PackingResult:
    """
    Given a list of purchased items, return a PackingResult that shows
    which bag and layer each item belongs in, plus helpful tips.
    """
    if not items:
        return PackingResult(bags=[], tips=["No items to pack."])

    # 1. Separate by temperature group
    groups: Dict[str, List[Item]] = {"frozen": [], "hot": [], "cold_room": []}
    for item in items:
        groups[_temp_group(item)].append(item)

    bags: List[Bag] = []
    tips: List[str] = []

    bag_names = {
        "cold_room": "Bag 1 — Cold / Room temp",
        "hot":       "Bag 2 — Hot foods (separate bag!)",
        "frozen":    "Bag 3 — Frozen items (separate bag!)",
    }

    for group_key in ("cold_room", "hot", "frozen"):
        group_items = groups[group_key]
        if not group_items:
            continue

        bag = Bag(name=bag_names[group_key])

        for item in group_items:
            bag.add(item)

        # Per-bag warnings
        fragile_items = [it for it in group_items if it.category == Category.FRAGILE]
        for fi in fragile_items:
            bag.warnings.append(
                f"Handle with care: {fi.icon} {fi.name} — place upright, nothing on top"
            )

        bags.append(bag)

    # 2. Generate global tips
    has_hot    = bool(groups["hot"])
    has_frozen = bool(groups["frozen"])
    has_fragile = any(it.category == Category.FRAGILE for it in items)
    has_crushable = any(it.category == Category.LIGHT for it in items)
    heavy_items = [it for it in items if it.category == Category.HEAVY]

    if has_hot:
        tips.append("Hot foods are in a separate bag — they must not touch cold/frozen items.")
    if has_frozen:
        tips.append("Frozen items go last into their own bag to minimise melt time.")
    if has_fragile:
        tips.append("Fragile items (eggs, tofu) are placed on top — never put anything on them.")
    if has_crushable:
        tips.append("Crushable items (bread, chips) always go on the very top or in a separate bag.")
    if heavy_items:
        total_heavy = sum(it.weight for it in heavy_items)
        tips.append(
            f"Heavy base: {', '.join(it.name for it in heavy_items)} "
            f"({total_heavy}g total) — packed at the bottom for stability."
        )

    return PackingResult(bags=bags, tips=tips)
