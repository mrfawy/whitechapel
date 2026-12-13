from collections.abc import Hashable
from typing import Generic, TypeVar

from whitechapel.core.plugins import loadPlugins

K = TypeVar("K", bound=Hashable)
T = TypeVar("T")


class Registry(Generic[K, T]):
    """What every registry of plugins shares (games: core/game_registry.py,
    scripted policies: core/policy_registry.py, kinds of network:
    agents/networks/network_registry.py): items by key, a key taken once, and
    lookups that see every installed plugin. Each registry is a subclass with
    its own decorator (`register`, whose arguments are its own) and its own
    lookups, and one instance its plugins register with.

    A lookup first imports every installed plugin package (core/plugins.py), so
    whatever they register is there, whichever was imported before."""

    def __init__(self, kind: str):
        self.kind = kind  # what it holds, for its messages: "game", "policy", "network"
        self._items: dict[K, T] = {}

    def add(self, key: K, item: T) -> None:
        """`item` under `key`; a key taken is an error."""
        if key in self._items:
            raise ValueError(f"a {self.kind} is already registered as {key!r}")
        self._items[key] = item

    def get(self, key: K) -> T:
        """What is registered under `key`; ValueError naming the registered keys if nothing is."""
        loadPlugins()
        if key not in self._items:
            known = ", ".join(sorted(map(str, self._items))) or "none"
            raise ValueError(f"no {self.kind} {key!r}; the registered ones are {known}")
        return self._items[key]

    def registeredKeys(self) -> list[K]:
        """Every key registered, in the order they were."""
        loadPlugins()
        return list(self._items)
