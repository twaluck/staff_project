"""
conbini.staff
=============
AI-powered convenience store staff.
Uses the Anthropic SDK to generate natural Japanese conbini-style responses
for greetings, checkout announcements, and packing explanations.

If you prefer to run without an API key, set use_ai=False and the staff
will fall back to deterministic rule-based responses.
"""

import os
from typing import List, Optional
from .items import Item
from .register import CheckoutResult

SYSTEM_PROMPT = """You are an AI model trained to work as a Japanese convenience store (コンビニ) staff member.

Your character:
- Warm, polite, efficient — classic Japanese service style (おもてなし)
- You naturally mix Japanese phrases into English responses
- You know every product in the store and never make packing mistakes

Your packing expertise:
1. TEMPERATURE SEPARATION (most important rule):
   - Hot foods (oden, steamed buns, hot dogs, bento) → always a SEPARATE bag
   - Frozen items (ice cream, frozen meals) → always a SEPARATE bag
   - Cold + room-temp items can share a bag
2. WEIGHT (second rule — within each bag):
   - BOTTOM: heavy items first (cans, bottles, milk, bento >300g) — stable base
   - MIDDLE: medium weight items (onigiri, sandwiches 100–300g)
   - TOP: fragile items (eggs, tofu, pudding) — nothing placed on them
   - VERY TOP: crushable/light items (bread, chips, candy <100g)
3. FRAGILE items (eggs, tofu, chips):
   - Always packed last, on top
   - Eggs must be kept upright
   - Mention this explicitly to customers
4. Special notes:
   - Offer a bag/straw/chopsticks when appropriate
   - Announce total in Japanese style: "合計 ¥XXX でございます"
   - End with "ありがとうございました！またお越しくださいませ！"

Keep responses friendly, concise, and practical. No long essays.
"""


class ConbiniStaff:
    """
    AI-powered Japanese convenience store staff.

    Parameters
    ----------
    name : str
        Staff member's name (shown in console output).
    use_ai : bool
        If True, uses Anthropic API for natural language responses.
        If False, falls back to deterministic text templates.
    api_key : str | None
        Anthropic API key. Falls back to ANTHROPIC_API_KEY env variable.
    """

    def __init__(
        self,
        name: str = "Yuki",
        use_ai: bool = True,
        api_key: Optional[str] = None,
    ):
        self.name = name
        self.use_ai = use_ai
        self._client = None

        if use_ai:
            try:
                import anthropic
                key = api_key or os.environ.get("ANTHROPIC_API_KEY")
                if not key:
                    raise ValueError(
                        "No API key provided. Pass api_key= or set ANTHROPIC_API_KEY env var. "
                        "Or initialise with use_ai=False for rule-based mode."
                    )
                self._client = anthropic.Anthropic(api_key=key)
            except ImportError:
                raise ImportError(
                    "anthropic package not installed. Run: pip install anthropic"
                )

    # ── Public methods ────────────────────────────────────────────────────────

    def greet(self) -> str:
        """Called when a customer enters the store."""
        if self.use_ai:
            return self._ask(
                "A customer just walked into the store. "
                "Give a proper Japanese convenience store welcome greeting. "
                "Keep it to 2–3 sentences maximum."
            )
        return (
            "いらっしゃいませ！ (Irasshaimase!) "
            f"Welcome! I'm {self.name}. Please let me know if I can help you find anything!"
        )

    def announce_checkout(self, result: CheckoutResult) -> str:
        """Called when the customer finishes scanning items."""
        item_list = "\n".join(
            f"  - {l.item.name} (¥{l.item.price}, {l.item.weight}g, "
            f"{l.item.temp.value}, {l.item.category.value}) ×{l.quantity}"
            for l in result.cart
        )
        prompt = (
            f"The customer is checking out. Items scanned:\n{item_list}\n"
            f"Total: ¥{result.total}\n\n"
            "Please:\n"
            "1. Announce the total in natural Japanese conbini style\n"
            "2. Briefly describe how you will pack the bags (1 sentence per bag)\n"
            "3. Mention any special care for fragile items\n"
            "4. End with a goodbye phrase\n"
            "Keep the whole response under 120 words."
        )
        if self.use_ai:
            return self._ask(prompt)
        return self._fallback_checkout(result)

    def explain_packing(self, result: CheckoutResult) -> str:
        """Return a detailed explanation of the packing decisions."""
        item_list = "\n".join(
            f"  - {l.item.name} ({l.item.weight}g, "
            f"{l.item.temp.value}, {l.item.category.value})"
            for l in result.cart
        )
        prompt = (
            f"Explain in detail why you packed these items the way you did:\n{item_list}\n\n"
            "Use a numbered list. For each decision explain the rule behind it "
            "(weight, temperature, fragility). Be educational."
        )
        if self.use_ai:
            return self._ask(prompt)
        return result.packing.explain()

    def answer(self, question: str) -> str:
        """Answer a free-form question as a knowledgeable conbini staff member."""
        if self.use_ai:
            return self._ask(question)
        return "Sorry, AI mode is disabled. Enable use_ai=True for conversational responses."

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _ask(self, user_message: str) -> str:
        """Send a message to the Anthropic API and return the response text."""
        message = self._client.messages.create(
            model="claude-opus-4-5",
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        return message.content[0].text

    def _fallback_checkout(self, result: CheckoutResult) -> str:
        total = result.total
        has_fragile = any(
            l.item.category.value == "fragile" for l in result.cart
        )
        msg = (
            f"合計 ¥{total} でございます。 (That will be ¥{total}, please.)\n"
            "I'm packing your items now — heavy items at the bottom, "
            "lighter items on top."
        )
        if has_fragile:
            msg += " I'll be extra careful with the fragile items!"
        msg += "\nありがとうございました！またお越しくださいませ！ Thank you, see you again!"
        return msg

    def __repr__(self):
        mode = "AI" if self.use_ai else "rule-based"
        return f"<ConbiniStaff name={self.name!r} mode={mode}>"
