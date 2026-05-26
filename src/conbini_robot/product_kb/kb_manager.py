"""
kb_manager.py
=============
CRUD operations over the product KB (SQLite file at deployment/configs/product_kb.sqlite).
"""
import sqlite3
from pathlib import Path

class ProductKB:
    def __init__(self, db_path: str | Path = "deployment/configs/product_kb.sqlite"):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(str(self.db_path))

    def lookup_by_jan(self, jan_code: str) -> dict | None:
        raise NotImplementedError

    def lookup_by_embedding(self, embedding) -> dict | None:
        raise NotImplementedError

    def upsert(self, record: dict) -> None:
        raise NotImplementedError
