from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

from whitechapel.core.plugins import loadPlugins

K = TypeVar("K", bound=Hashable)
T = TypeVar("T")


class Registry(Generic[K, T]):
    """The plugins of one kind (games, policies, ...), each registered under a
    key by a decorator on its class, so its name lives on it:

        GAMES = Registry[str, Callable[[], Game]]("game")

        @GAMES.register("whitechapel")
        class WhitechapelGame: ...

    A lookup first imports every installed plugin package (core/plugins.py), so
    whatever they register is there, whichever was imported before."""

    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[K, T] = {}

    def register(self, key: K) -> Callable[[T], T]:
        """A decorator: the class is the `kind` registered under `key`; a key taken is an error."""

        def register(item: T) -> T:
            if key in self._items:
                raise ValueError(f"a {self.kind} is already registered as {key!r}")
            self._items[key] = item
            return item

        return register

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
