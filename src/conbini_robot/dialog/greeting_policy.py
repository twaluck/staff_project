"""Deterministic bilingual greeting choice based on customer age bracket + time of day + language confidence."""
from pathlib import Path

import yaml

_TEMPLATES_PATH = Path(__file__).parent / "dialog_templates.yaml"
_LANG_THRESHOLD = 0.6   # minimum confidence to commit to one language


def _load_greetings() -> dict:
    with open(_TEMPLATES_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)["greeting"]


_GREETINGS = _load_greetings()


def _pick_template(age_bracket: str, time_of_day: str) -> dict:
    if age_bracket == "child":
        return _GREETINGS["child"]
    if age_bracket == "elderly" and time_of_day == "morning":
        return _GREETINGS["elderly_morning"]
    if time_of_day == "morning":
        return _GREETINGS["morning"]
    return _GREETINGS["default"]


def choose_greeting(age_bracket: str, time_of_day: str, lang_conf: dict) -> str:
    """
    Return the greeting phrase for this customer.

    age_bracket : 'child' | 'adult' | 'elderly'
    time_of_day : 'morning' | 'day' | 'evening' | 'night'
    lang_conf   : {'ja': 0.8, 'en': 0.2} from language_id module
                  Pass {} when language is unknown (triggers bilingual fallback).
    """
    dominant = max(lang_conf, key=lang_conf.get) if lang_conf else None
    confident = dominant is not None and lang_conf[dominant] >= _LANG_THRESHOLD

    if not confident:
        tmpl = _GREETINGS["uncertain_language"]
        return f"{tmpl['ja']} / {tmpl['en']}"

    tmpl = _pick_template(age_bracket, time_of_day)
    return tmpl[dominant]
