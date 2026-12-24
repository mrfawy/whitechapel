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
from whitechapel.core.side import Side
from whitechapel.core.side_registry import SideRegistry

PolicyClass = TypeVar("PolicyClass", bound=Callable[..., Policy])  # made with its side


POLICIES_GROUP = "whitechapel.policies"


class PolicyRegistry(SideRegistry[Callable[..., Policy]]):
    """The scripted policies, each under its side's value and its name
    (core/side_registry.py). One class has one name, whatever sides it plays."""

    missingHint = ", or give a checkpoint .pt"

    def __init__(self):
        super().__init__("policy", POLICIES_GROUP)

    def register(self, side: Side, name: str) -> Callable[[PolicyClass], PolicyClass]:
        """A class decorator: the class plays `side` under `name`. A name taken on
        that side is an error, and so is a second name for one class."""

        def register(cls: PolicyClass) -> PolicyClass:
            self.addNamed(side, name, cls)
            return cls

        return register

    def make(self, side: Side, name: str) -> Policy:
        """The policy registered for `side` under `name`, made for that side."""
        return self.lookup(side, name)(side)


POLICIES = PolicyRegistry()
