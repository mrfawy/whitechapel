"""The reward shapers, by side and name (doc/rl-review.md R5). A shaper class
registers itself, once per side it shapes, and a run's RewardConfig names one
per side (`[<side>.rewards] shaper`, the flags `--jack-rewards-shaper` and
`--police-rewards-shaper`):

    @SHAPERS.register(Side.police, "formation")
    class PoliceFormation(Shaper): ...

    shaper = SHAPERS.make(Side.police, "formation")

The env package names the module that registers them in the
"whitechapel.shapers" entry points (core/registry.py)."""

from collections.abc import Callable
from typing import TypeVar

from whitechapel.core.side import Side
from whitechapel.core.side_registry import SideRegistry
from whitechapel.env.rl.shaping.shaper import Shaper

ShaperClass = TypeVar("ShaperClass", bound=type[Shaper])

SHAPERS_GROUP = "whitechapel.shapers"


class ShaperRegistry(SideRegistry[type[Shaper]]):
    """The shapers, each under its side's value and its name, made with no
    arguments. One class has one name, whatever sides it shapes."""

    def __init__(self):
        super().__init__("shaper", SHAPERS_GROUP)

    def register(self, side: Side, name: str) -> Callable[[ShaperClass], ShaperClass]:
        """A class decorator: the class shapes `side`'s rewards under `name`."""

        def register(cls: ShaperClass) -> ShaperClass:
            self.addNamed(side, name, cls)
            return cls

        return register

    def make(self, side: Side, name: str) -> Shaper:
        """The shaper registered for `side` under `name`."""
        return self.lookup(side, name)()


SHAPERS = ShaperRegistry()
