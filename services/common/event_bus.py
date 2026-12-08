"""Typed event bus abstraction.

Modules publish ModuleSignal events without calling sibling modules directly.
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Callable, DefaultDict, List

from .schemas import ModuleSignal

SignalHandler = Callable[[ModuleSignal], None]


class EventBus(ABC):
    @abstractmethod
    def publish_signal(self, signal: ModuleSignal) -> None:
        """Publish a module signal event."""

    @abstractmethod
    def subscribe(self, topic: str, handler: SignalHandler) -> None:
        """Subscribe a handler to a signal topic ('*' for all modules)."""


class MemoryEventBus(EventBus):
    """In-process synchronous event bus for Phase 0/1 local runs and tests."""

    def __init__(self) -> None:
        self._subscribers: DefaultDict[str, List[SignalHandler]] = defaultdict(list)
        self.published_history: List[ModuleSignal] = []

    def subscribe(self, topic: str, handler: SignalHandler) -> None:
        self._subscribers[topic].append(handler)

    def publish_signal(self, signal: ModuleSignal) -> None:
        self.published_history.append(signal)
        for handler in self._subscribers.get(signal.module, []):
            handler(signal)
        for handler in self._subscribers.get("*", []):
            handler(signal)
