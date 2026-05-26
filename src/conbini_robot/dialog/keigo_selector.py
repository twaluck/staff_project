"""Pick sonkeigo / teineigo / plain tier based on customer profile."""

_AGE_TIER: dict[str, str] = {
    "child":   "teineigo",   # always polite regardless of age
    "adult":   "teineigo",
    "elderly": "sonkeigo",
}


def pick_tier(age_bracket: str, formality_hint: str | None = None) -> str:
    """
    Returns one of: 'sonkeigo', 'teineigo', 'plain'.
    formality_hint ('formal' / 'casual') overrides the age-based default.
    """
    if formality_hint == "formal":
        return "sonkeigo"
    if formality_hint == "casual":
        return "plain"
    return _AGE_TIER.get(age_bracket, "teineigo")
