"""Async event bus connecting perception producers to the decision engine."""
from collections.abc import Callable


class EventBus:
    def __init__(self):
        self._handlers: list[Callable[[dict], None]] = []

    def publish(self, event: dict) -> None:
        for handler in self._handlers:
            handler(event)

    def subscribe(self, handler: Callable[[dict], None]) -> None:
        self._handlers.append(handler)
