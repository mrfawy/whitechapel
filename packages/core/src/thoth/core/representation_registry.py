"""The representations of every game, by side and name: what a side's actor
sees and how its choices are numbered (ACTOR_REPRESENTATIONS), and what its
critic reads in training (CRITIC_REPRESENTATIONS). A game registers its own
as "default" for each side, and may register others; a run names them
(`[<side>.actor] representation`, `[<side>.critic] representation`), and a
checkpoint records them:

    @ACTOR_REPRESENTATIONS.register(Side.police, "default")
    class PoliceRepresentation: ...

    actor = ACTOR_REPRESENTATIONS.make(Side.police, "history")

A package names the modules that register them in the
"thoth.actor_representations" and "thoth.critic_representations" entry points
(core/registry.py). A registered class is made with no arguments; a
symmetric game's are registered for the side its players are kept as, and
read from either seat."""

from collections.abc import Callable
from typing import Any, TypeVar

from thoth.core.side import Side
from thoth.core.side_registry import SideRegistry

RepresentationClass = TypeVar("RepresentationClass", bound=Callable[[], Any])


class RepresentationRegistry(SideRegistry[Callable[[], Any]]):
    """One kind of representation, each class under its side's value and its
    name (core/side_registry.py)."""

    def register(self, side: Side, name: str) -> Callable[[RepresentationClass], RepresentationClass]:
        """A class decorator: the class represents `side` under `name`. A name taken
        on that side is an error, and so is a second name for one class."""

        def register(cls: RepresentationClass) -> RepresentationClass:
            self.addNamed(side, name, cls)
            return cls

        return register

    def make(self, side: Side, name: str) -> Any:
        """The representation registered for `side` under `name`."""
        return self.lookup(side, name)()


ACTOR_REPRESENTATIONS = RepresentationRegistry("actor representation", "thoth.actor_representations")
CRITIC_REPRESENTATIONS = RepresentationRegistry("critic representation", "thoth.critic_representations")
