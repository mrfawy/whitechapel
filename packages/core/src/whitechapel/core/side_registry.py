from typing import TypeVar

from whitechapel.core.registry import Registry
from whitechapel.core.side import Side

T = TypeVar("T")  # a class, or anything hashable


class SideRegistry(Registry[tuple[str, str], T]):
    """A registry of a game's items by side and name, each under its side's
    value and its name: the scripted policies (core/policy_registry.py) and
    Whitechapel's reward shapers (env/rl/shaping/shaper_registry.py). One item
    has one name, whatever sides it is registered for. Each subclass has its
    own decorator, which registers through `addNamed`, and makes its items its
    own way."""

    missingHint = ""  # what a lookup of a name nobody registered says after the registered names

    def __init__(self, kind: str, group: str):
        super().__init__(kind, group)
        self._names: dict[T, str] = {}

    def addNamed(self, side: Side, name: str, item: T) -> None:
        """`item` for `side` under `name`. A name taken on that side is an
        error, and so is a second name for one item."""
        if self._names.get(item, name) != name:
            raise ValueError(f"{item} is registered as {self._names[item]!r}: one {self.kind}, one name")
        self.add((side.value, name), item)
        self._names[item] = name

    def lookup(self, side: Side, name: str) -> T:
        """What is registered for `side` under `name`; ValueError naming the side's names if nothing is."""
        if name not in self.names(side):
            known = ", ".join(self.names(side)) or "none"
            raise ValueError(f"no {side.value} {self.kind} {name!r}; the registered ones are {known}{self.missingHint}")
        return self.get((side.value, name))

    def names(self, side: Side) -> list[str]:
        """The names registered for `side`, sorted."""
        return sorted(name for value, name in self.registeredKeys() if value == side.value)

    def nameOf(self, item: T) -> str | None:
        """The name an item is registered under; None if it isn't."""
        return self._names.get(item)
