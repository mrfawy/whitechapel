"""The kinds of selector, by name (doc/selectors.md). A Selector subclass
registers itself, and a selection's config names its kind (`selector = "shaper"`):

    @SELECTORS.register("shaper")
    class ShaperSelector(Selector): ...

    kind = SELECTORS.selector("shaper")

A package names the modules that register its kinds in the
"whitechapel.selectors" entry points (core/registry.py): the train package,
whitechapel.train.selection's shaper_selector and network_selector."""

from collections.abc import Callable
from typing import TypeVar

from whitechapel.core.registry import Registry
from whitechapel.train.selection.selector import Selector

SelectorClass = TypeVar("SelectorClass", bound=type[Selector])

SELECTORS_GROUP = "whitechapel.selectors"


class SelectorRegistry(Registry[str, type[Selector]]):
    """The kinds of selector, each a Selector subclass under its name."""

    def __init__(self):
        super().__init__("selector", SELECTORS_GROUP)

    def register(self, name: str) -> Callable[[SelectorClass], SelectorClass]:
        """A class decorator: the class is the kind of selector called `name`."""

        def register(cls: SelectorClass) -> SelectorClass:
            self.add(name, cls)
            return cls

        return register

    def selector(self, name: str) -> type[Selector]:
        """The kind of selector registered as `name`."""
        return self.get(name)

    def names(self) -> list[str]:
        """Every registered kind's name, sorted."""
        return sorted(self.registeredKeys())


SELECTORS = SelectorRegistry()
