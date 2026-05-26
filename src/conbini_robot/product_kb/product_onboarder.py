"""
product_onboarder.py
====================
30-second new-product flow:
  1. Scan JAN barcode
  2. Query JICFS/IFDB master for name/category/allergens
  3. Capture 4 packaging photos, compute CLIP embedding
  4. Ask staff for shelf location via gesture
  5. Insert into local KB, queue for POS sync
"""
