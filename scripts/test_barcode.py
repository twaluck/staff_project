"""Quick test: scan a barcode and look it up in the product KB."""
from conbini_robot.product_kb.kb_manager import ProductKB
from conbini_robot.product_kb.barcode_reader import BarcodeReader

def main():
    kb = ProductKB()
    reader = BarcodeReader()
    jan = reader.read_from_scanner()
    print("Scanned:", jan, "→", kb.lookup_by_jan(jan))

if __name__ == "__main__":
    main()
