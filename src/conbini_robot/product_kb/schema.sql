-- Product KB schema (SQLite with sqlite-vss for vector search)
CREATE TABLE IF NOT EXISTS products (
    jan_code         TEXT PRIMARY KEY,
    name_ja          TEXT NOT NULL,
    name_en          TEXT,
    category         TEXT NOT NULL,
    subcategory      TEXT,
    price_yen        INTEGER NOT NULL,
    age_restricted   INTEGER DEFAULT 0,
    allergens_ja     TEXT,           -- JSON array
    allergens_en     TEXT,           -- JSON array
    calories_kcal    INTEGER,
    shelf_location   TEXT,           -- e.g., 'A3-S2'
    visual_embedding BLOB,           -- 512-d float32 CLIP embedding
    stock_qty        INTEGER DEFAULT 0,
    restock_threshold INTEGER DEFAULT 0,
    image_path       TEXT,
    last_synced_at   TEXT            -- ISO timestamp
);

CREATE INDEX IF NOT EXISTS idx_products_category     ON products(category);
CREATE INDEX IF NOT EXISTS idx_products_subcategory  ON products(subcategory);
CREATE INDEX IF NOT EXISTS idx_products_shelf        ON products(shelf_location);

-- vss virtual table for nearest-neighbour search over visual_embedding
-- (enabled by loading sqlite-vss at connection time)
