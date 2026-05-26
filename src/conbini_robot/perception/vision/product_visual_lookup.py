"""
product_visual_lookup.py
========================
Given a cropped product region, compute CLIP embedding and return the nearest SKU
from the product KB's `visual_embedding` column.
"""
class ProductVisualLookup:
    def __init__(self, kb):
        self.kb = kb

    def lookup(self, crop_image):
        raise NotImplementedError
