"""
world_state.py
==============
Single time-aligned world model updated at 10 Hz. Consumed by the dialog engine.
"""
import time
from dataclasses import dataclass, field


@dataclass
class WorldState:
    active_customers: list = field(default_factory=list)
    last_speech_event: dict | None = None
    last_sound_event: dict | None = None
    held_product: str | None = None
    robot_pose: str = "idle"
    time_of_day: str = "day"

    def update(self, event: dict) -> None:
        t = event.get("type")
        if t == "person_detected":
            self._upsert_customer(event)
        elif t in ("speech_recognized", "intent_detected"):
            self.last_speech_event = event
        elif t == "sound_event":
            self.last_sound_event = event
        elif t == "product_held":
            self.held_product = event.get("sku")
        elif t == "product_released":
            self.held_product = None

    def prune_stale(self, max_age_s: float = 1.0) -> None:
        """Remove customers whose last detection is older than max_age_s."""
        now = time.monotonic()
        self.active_customers = [
            c for c in self.active_customers
            if now - c.get("_last_seen", 0) <= max_age_s
        ]

    def has_customer(self) -> bool:
        return len(self.active_customers) > 0

    def _upsert_customer(self, event: dict) -> None:
        entry = {**event, "_last_seen": time.monotonic()}
        track_id = event.get("track_id", -1)
        for i, c in enumerate(self.active_customers):
            if c.get("track_id") == track_id:
                self.active_customers[i] = entry
                return
        self.active_customers.append(entry)
