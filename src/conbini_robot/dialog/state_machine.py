"""
state_machine.py
================
8 robot states: IDLE, GREETING, LISTENING, ASSISTING, CASHIERING, ALERTING, STOCKING, HANDOFF.
See docs/design Section 9.
"""
import time
from enum import Enum


class State(str, Enum):
    IDLE       = "idle"
    GREETING   = "greeting"
    LISTENING  = "listening"
    ASSISTING  = "assisting"
    CASHIERING = "cashiering"
    ALERTING   = "alerting"
    STOCKING   = "stocking"
    HANDOFF    = "handoff"


_EMERGENCY_SOUNDS = {"shouting", "child_crying", "broken_glass"}


class StateMachine:
    GREET_HOLD_S      = 1.0    # stay in GREETING this long before moving to LISTENING
    IDLE_TIMEOUT_S    = 3.0    # return to IDLE if no customer detected for this long
    LISTEN_TIMEOUT_S  = 20.0   # give up waiting for speech after this long
    ALERT_CLEAR_S     = 30.0   # auto-clear ALERTING if no acknowledgement
    GREETING_COOLDOWN_S = 300.0  # don't re-greet the same person for 5 minutes

    def __init__(self):
        self.state = State.IDLE
        self._state_entered_at = time.monotonic()
        self._last_customer_t  = 0.0
        self._greeted_tracks: dict[int, float] = {}  # track_id → time of last greeting

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def tick(self, world_state) -> State:
        """
        Called once per frame (~10 Hz). Reads WorldState, returns the new state.
        Callers should act on state *transitions* (old != new) rather than the
        raw state value so they don't repeat actions every tick.
        """
        now = time.monotonic()

        if world_state.has_customer():
            self._last_customer_t = now

        customer_gone = (now - self._last_customer_t) > self.IDLE_TIMEOUT_S
        age_in_state  = now - self._state_entered_at

        # Emergency overrides every other state
        if self._is_emergency(world_state):
            return self._transition(State.ALERTING)

        if self.state == State.IDLE:
            # Only greet customers who haven't been greeted recently
            if self._has_new_customers(world_state):
                return self._transition(State.GREETING)

        elif self.state == State.GREETING:
            if customer_gone:
                return self._transition(State.IDLE)
            if age_in_state >= self.GREET_HOLD_S:
                return self._transition(State.LISTENING)

        elif self.state == State.LISTENING:
            if customer_gone or age_in_state >= self.LISTEN_TIMEOUT_S:
                return self._transition(State.IDLE)
            intent = self._latest_intent(world_state)
            if intent in ("find_product", "product_details"):
                return self._transition(State.ASSISTING)
            if intent == "age_check":
                return self._transition(State.HANDOFF)
            if intent == "emergency":
                return self._transition(State.ALERTING)

        elif self.state == State.ASSISTING:
            if customer_gone:
                return self._transition(State.IDLE)

        elif self.state == State.CASHIERING:
            if customer_gone:
                return self._transition(State.IDLE)

        elif self.state == State.ALERTING:
            if age_in_state >= self.ALERT_CLEAR_S:
                return self._transition(State.IDLE)

        elif self.state == State.HANDOFF:
            if customer_gone:
                return self._transition(State.IDLE)

        return self.state

    def mark_greeted(self, world_state) -> None:
        """Record that all current customers have been greeted. Call from _on_transition(GREETING)."""
        now = time.monotonic()
        for c in world_state.active_customers:
            self._greeted_tracks[c.get("track_id", -1)] = now

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _has_new_customers(self, world_state) -> bool:
        """True if at least one active customer has not been greeted within GREETING_COOLDOWN_S."""
        now = time.monotonic()
        return any(
            now - self._greeted_tracks.get(c.get("track_id", -1), 0) > self.GREETING_COOLDOWN_S
            for c in world_state.active_customers
        )

    def _transition(self, new_state: State) -> State:
        self.state = new_state
        self._state_entered_at = time.monotonic()
        return self.state

    @staticmethod
    def _is_emergency(world_state) -> bool:
        ev = world_state.last_sound_event
        return ev is not None and ev.get("label") in _EMERGENCY_SOUNDS

    @staticmethod
    def _latest_intent(world_state) -> str | None:
        ev = world_state.last_speech_event
        return ev.get("intent") if ev else None
