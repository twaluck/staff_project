"""
conbini.items
=============
Item catalog and data model for the convenience store.
Each item has a name, price, weight (grams), temperature type, and category.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class TempType(str, Enum):
    FROZEN  = "frozen"   # Ice cream, frozen foods
    COLD    = "cold"     # Refrigerated items
    HOT     = "hot"      # Heated foods (oden, steamed buns)
    ROOM    = "room"     # Ambient temperature


class Category(str, Enum):
    HEAVY    = "heavy"    # Cans, bottles, bento (>300g)
    MEDIUM   = "medium"   # Onigiri, sandwiches (100–300g)
    FRAGILE  = "fragile"  # Eggs, tofu, delicate packaging
    LIGHT    = "light"    # Bread, chips, candy (<100g)


@dataclass
class Item:
    id: str
    name: str
    name_jp: str
    price: int             # yen
    weight: int            # grams
    category: Category
    temp: TempType
    icon: str = ""

    def __str__(self):
        return f"{self.icon} {self.name} (¥{self.price}, {self.weight}g, {self.temp.value}, {self.category.value})"


# ── Default catalog ─────────────────────────────────────────────────────────

CATALOG: dict[str, Item] = {
    i.id: i for i in [
        # Heavy
        Item("milk",       "Milk 1L",          "牛乳",          198,  1000, Category.HEAVY,   TempType.COLD,   "🥛"),
        Item("water",      "Water 500ml",       "お水",          110,   500, Category.HEAVY,   TempType.ROOM,   "💧"),
        Item("beer",       "Beer can",          "ビール缶",       238,   350, Category.HEAVY,   TempType.COLD,   "🍺"),
        Item("canned_coffee", "Canned coffee",  "缶コーヒー",     130,   250, Category.HEAVY,   TempType.ROOM,   "🥫"),
        Item("bento",      "Bento box",         "お弁当",         550,   450, Category.HEAVY,   TempType.HOT,    "🍱"),
        Item("ramen_cup",  "Cup ramen",         "カップラーメン", 220,   100, Category.MEDIUM,  TempType.ROOM,   "🍜"),

        # Medium
        Item("onigiri",    "Onigiri",           "おにぎり",       120,   110, Category.MEDIUM,  TempType.COLD,   "🍙"),
        Item("sandwich",   "Sandwich",          "サンドイッチ",   280,   130, Category.MEDIUM,  TempType.COLD,   "🥪"),
        Item("hotdog",     "Hot dog",           "ホットドッグ",   150,   120, Category.MEDIUM,  TempType.HOT,    "🌭"),
        Item("steamed_bun","Steamed bun",       "肉まん",         130,    80, Category.MEDIUM,  TempType.HOT,    "🥟"),
        Item("oden",       "Oden (3 pieces)",   "おでん",         330,   250, Category.MEDIUM,  TempType.HOT,    "🍢"),

        # Fragile
        Item("eggs",       "Eggs 6-pack",       "卵6個",          230,   300, Category.FRAGILE, TempType.COLD,   "🥚"),
        Item("tofu",       "Silken tofu",       "絹ごし豆腐",      88,   350, Category.FRAGILE, TempType.COLD,   "🫙"),
        Item("pudding",    "Pudding cup",       "プリン",         148,   100, Category.FRAGILE, TempType.COLD,   "🍮"),
        Item("chips",      "Potato chips",      "ポテチ",         110,    60, Category.FRAGILE, TempType.ROOM,   "🥔"),  # crush-risk

        # Light
        Item("bread",      "Bread rolls",       "パン",           148,    80, Category.LIGHT,   TempType.ROOM,   "🍞"),
        Item("candy",      "Candy bag",         "お菓子",         198,    50, Category.LIGHT,   TempType.ROOM,   "🍬"),
        Item("tissue",     "Pocket tissue",     "ポケットティッシュ", 88, 30, Category.LIGHT,   TempType.ROOM,   "🧻"),

        # Frozen
        Item("icecream",   "Ice cream",         "アイス",         180,   100, Category.MEDIUM,  TempType.FROZEN, "🍦"),
        Item("frozen_meal","Frozen meal",       "冷凍食品",       380,   250, Category.HEAVY,   TempType.FROZEN, "❄️"),
    ]
}


def get_item(item_id: str) -> Optional[Item]:
    """Return an Item by ID, or None if not found."""
    return CATALOG.get(item_id)


def list_catalog() -> None:
    """Pretty-print all items in the catalog."""
    print("\n── Catalog ─────────────────────────────────────────────────────")
    for item in CATALOG.values():
        print(f"  [{item.id:<15}]  {item}")
    print("─" * 65)
