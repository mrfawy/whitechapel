import importlib
from collections.abc import Hashable
from importlib.metadata import entry_points
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
T = TypeVar("T")


class Registry(Generic[K, T]):
    """What every registry of plugins shares (games: core/game_registry.py,
    scripted policies: core/policy_registry.py, kinds of network:
    agents/networks/network_registry.py, Whitechapel's reward shapers:
    env/rl/shaping/shaper_registry.py, kinds of selection:
    train/selection/selector_registry.py, probes: telemetry/probe_registry.py;
    the ones by side and name share core/side_registry.py): items by key, a
    key taken once, and lookups that see every installed plugin. Each registry is a subclass with
    its own decorator (`register`, whose arguments are its own) and its own
    lookups, and one instance its plugins register with.

    Its plugins are found through `group`, an entry-point group: each installed
    package that has items of this kind names, in its pyproject.toml, the
    module whose import registers them,

        [project.entry-points."whitechapel.games"]
        toy = "whitechapel.toy.toy_game"

    and the registry imports those modules at its first lookup, once, so
    whatever they register is there, whichever was imported before. A registry
    imports only its own group's modules: finding a kind of network imports no
    game."""

    def __init__(self, kind: str, group: str):
        self.kind = kind  # what it holds, for its messages: "game", "policy", "network"
        self.group = group
        self._items: dict[K, T] = {}
        self._scanned = False  # its group's modules imported: the installed packages don't change while it runs

    def add(self, key: K, item: T) -> None:
        """`item` under `key`; a key taken is an error."""
        if key in self._items:
            raise ValueError(f"a {self.kind} is already registered as {key!r}")
        self._items[key] = item

    def get(self, key: K) -> T:
        """What is registered under `key`; ValueError naming the registered keys if nothing is."""
        self._scan()
        if key not in self._items:
            known = ", ".join(sorted(map(str, self._items))) or "none"
            raise ValueError(f"no {self.kind} {key!r}; the registered ones are {known}")
        return self._items[key]

    def registeredKeys(self) -> list[K]:
        """Every key registered, in the order they were."""
        self._scan()
        return list(self._items)

    def _scan(self) -> None:
        """Import the modules the installed packages name in its group, the first time."""
        if self._scanned:
            return
        for entry in entry_points(group=self.group):
            importlib.import_module(entry.value)
        self._scanned = True
