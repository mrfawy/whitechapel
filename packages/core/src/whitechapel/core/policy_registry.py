"""The scripted policies of every game, by side and name (doc/rl-review.md R6.2).

A game's policy class registers itself, once per side it can play, and is then
made by name: a config file or a flag names it, and `agents.makePolicy` makes
it (a checkpoint, a `.pt`, is loaded instead):

    @POLICIES.register(Side.police, "heuristic")
    class HeuristicPolice(ScriptedPolicy[GameView]): ...

    @POLICIES.register(Side.jack, "random")
    @POLICIES.register(Side.police, "random")
    class RandomPolicy(ScriptedPolicy[GameView]): ...

    police = POLICIES.make(Side.police, "heuristic")

A package names the module that registers its policies in the
"whitechapel.policies" entry points (core/registry.py).
Being registered says only that a policy can be made; which ones a league plays,
copies or measures against is in its config (each side's teacher, pool and
benchmark). A registered class is made with its side as its one argument, and is
named by the name it is registered under."""

from collections.abc import Callable
from typing import TypeVar

from whitechapel.core.policy import Policy
from whitechapel.core.registry import Registry
from whitechapel.core.side import Side

PolicyClass = TypeVar("PolicyClass", bound=Callable[..., Policy])  # made with its side


POLICIES_GROUP = "whitechapel.policies"


class PolicyRegistry(Registry[tuple[str, str], Callable[..., Policy]]):
    """The scripted policies, each under its side's value and its name. One
    class has one name, whatever sides it plays."""

    def __init__(self):
        super().__init__("policy", POLICIES_GROUP)
        self._names: dict[Callable[..., Policy], str] = {}

    def register(self, side: Side, name: str) -> Callable[[PolicyClass], PolicyClass]:
        """A class decorator: the class plays `side` under `name`. A name taken on
        that side is an error, and so is a second name for one class."""

        def register(cls: PolicyClass) -> PolicyClass:
            if self._names.get(cls, name) != name:
                raise ValueError(f"{cls} is registered as {self._names[cls]!r}: one policy, one name")
            self.add((side.value, name), cls)
            self._names[cls] = name
            return cls

        return register

    def make(self, side: Side, name: str) -> Policy:
        """The policy registered for `side` under `name`, made for that side."""
        if name not in self.names(side):
            known = ", ".join(self.names(side)) or "none"
            raise ValueError(
                f"no {side.value} policy {name!r}; the registered ones are {known}, or give a checkpoint .pt"
            )
        return self.get((side.value, name))(side)

    def names(self, side: Side) -> list[str]:
        """The names registered for `side`, sorted."""
        return sorted(name for value, name in self.registeredKeys() if value == side.value)

    def nameOf(self, cls: Callable[..., Policy]) -> str | None:
        """The name a policy class is registered under; None if it isn't."""
        return self._names.get(cls)


POLICIES = PolicyRegistry()
