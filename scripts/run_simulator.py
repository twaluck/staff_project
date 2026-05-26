#!/usr/bin/env python3
"""
main.py — Interactive demo for the Conbini Staff Simulator
===========================================================
Run:
    python main.py                 # interactive mode (rule-based, no API key needed)
    python main.py --ai            # AI-powered mode (needs ANTHROPIC_API_KEY)
    python main.py --demo          # run a pre-scripted demo and exit
"""

import sys
import os

# Allow running from project root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from conbini_robot import ConbiniStaff, Register, CATALOG, list_catalog


# ── Demo script ───────────────────────────────────────────────────────────────

def run_demo(use_ai: bool = False):
    """Run a scripted demo shopping trip."""
    print("\n" + "═" * 50)
    print("  CONBINI STAFF SIMULATOR — Demo")
    print("═" * 50)

    staff = ConbiniStaff(name="Yuki", use_ai=use_ai)
    reg   = Register()

    # Customer enters
    print("\n[Customer walks in]\n")
    greeting = staff.greet()
    print(f"  {staff.name}: {greeting}\n")

    # Scan a realistic basket
    print("[Customer brings items to the register]\n")
    for item_id in ["milk", "eggs", "bento", "chips", "icecream", "onigiri", "hotdog"]:
        reg.scan(item_id)

    # Checkout
    print()
    result = reg.checkout()

    # Print receipt + packing plan
    print(result.summary())

    # Staff speech
    print("\n[Staff speaks]\n")
    speech = staff.announce_checkout(result)
    print(f"  {staff.name}: {speech}\n")

    # Packing explanation
    print("\n[Staff explains packing rules]\n")
    explanation = staff.explain_packing(result)
    print(f"  {staff.name}: {explanation}\n")

    print("═" * 50)
    print("  Demo complete!")
    print("═" * 50 + "\n")


# ── Interactive mode ──────────────────────────────────────────────────────────

HELP_TEXT = """
Commands:
  list              — show all available items
  scan <id>         — scan an item (e.g.  scan milk)
  scan <id> <qty>   — scan multiple (e.g.  scan eggs 2)
  cart              — show current cart
  remove <id>       — remove an item from cart
  clear             — clear the cart
  checkout          — pay and get packing plan
  greet             — trigger customer greeting
  ask <question>    — ask the staff a question
  help              — show this help
  quit              — exit
"""

def run_interactive(use_ai: bool = False):
    print("\n" + "═" * 50)
    print("  CONBINI STAFF SIMULATOR — Interactive")
    print("  Type 'help' for commands, 'quit' to exit")
    print("═" * 50)

    staff = ConbiniStaff(name="Yuki", use_ai=use_ai)
    reg   = Register()

    print(f"\n  {staff.name}: ", end="")
    print(staff.greet(), "\n")

    while True:
        try:
            raw = input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not raw:
            continue

        parts = raw.split(maxsplit=2)
        cmd = parts[0].lower()

        if cmd in ("quit", "exit", "q"):
            print(f"\n  {staff.name}: ありがとうございました！またお越しくださいませ！")
            break

        elif cmd == "help":
            print(HELP_TEXT)

        elif cmd == "list":
            list_catalog()

        elif cmd == "scan":
            if len(parts) < 2:
                print("  Usage: scan <item_id> [quantity]")
                continue
            item_id = parts[1]
            qty = int(parts[2]) if len(parts) > 2 else 1
            try:
                reg.scan(item_id, qty)
            except ValueError as e:
                print(f"  Error: {e}")

        elif cmd == "cart":
            if not reg.cart:
                print("  Cart is empty.")
            else:
                print(f"\n  Cart ({reg.item_count} items):")
                for line in reg.cart:
                    print(f"    {line.item.icon} {line.item.name:<22} ×{line.quantity}  ¥{line.subtotal}")
                print(f"    {'─'*35}")
                print(f"    {'Total':<26} ¥{reg.total}\n")

        elif cmd == "remove":
            if len(parts) < 2:
                print("  Usage: remove <item_id>")
            else:
                reg.remove(parts[1])
                print(f"  Removed '{parts[1]}' from cart.")

        elif cmd == "clear":
            reg.clear()
            print("  Cart cleared.")

        elif cmd == "checkout":
            try:
                result = reg.checkout()
            except ValueError as e:
                print(f"  {e}")
                continue
            print(result.summary())
            print(f"\n  {staff.name}: {staff.announce_checkout(result)}\n")

        elif cmd == "greet":
            print(f"\n  {staff.name}: {staff.greet()}\n")

        elif cmd == "ask":
            if len(parts) < 2:
                print("  Usage: ask <your question>")
            else:
                question = raw[4:].strip()
                print(f"\n  {staff.name}: {staff.answer(question)}\n")

        else:
            print(f"  Unknown command: '{cmd}'. Type 'help' for a list of commands.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    use_ai  = "--ai"   in sys.argv
    do_demo = "--demo" in sys.argv

    if use_ai and not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "\n  ERROR: --ai flag requires ANTHROPIC_API_KEY environment variable.\n"
            "  Export it first:\n"
            "    export ANTHROPIC_API_KEY=sk-ant-...\n"
            "  Or run without --ai for rule-based mode (no API key needed).\n"
        )
        sys.exit(1)

    if do_demo:
        run_demo(use_ai=use_ai)
    else:
        run_interactive(use_ai=use_ai)
