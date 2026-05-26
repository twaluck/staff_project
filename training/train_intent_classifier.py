#!/usr/bin/env python3
"""
train_intent_classifier.py
==========================
Fine-tunes a small multilingual DistilBERT on the conbini intent set:
  find_product, product_details, payment_method, bag_request,
  age_check, restroom, help_staff, emergency.

Training data: a CSV with columns `utterance, language, intent, slots_json`.
The slots head is a simple sequence-labelling layer.

Usage:
    python training/train_intent_classifier.py --data data/intents.csv --epochs 10
"""

from __future__ import annotations
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "models" / "trained" / "intent_classifier"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default=str(ROOT / "data" / "intents.csv"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()

    print(f"[TODO] Fine-tune distilbert-base-multilingual-cased on {args.data}")
    print(f"[TODO] Save to {OUT_DIR}")
    print("This is a stub. Implement once you have a labelled intent CSV.")


if __name__ == "__main__":
    main()
