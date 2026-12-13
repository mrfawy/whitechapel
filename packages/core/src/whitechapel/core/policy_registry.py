"""The scripted policies of every game, by side and name (doc/rl-review.md R6.2).

A game's policy class registers itself with a decorator, once per side it can
play, and is then made by name: a config file or a flag names it, and
`agents.makePolicy` makes it (a checkpoint, a `.pt`, is loaded instead):

    @registerPolicy(Side.police, "heuristic")
    class HeuristicPolice(ScriptedPolicy[GameView]): ...

    @registerPolicy(Side.jack, "random")
    @registerPolicy(Side.police, "random")
    class RandomPolicy(ScriptedPolicy[GameView]): ...

The registry is a Registry (core/registry.py), filled as the installed plugins
are imported. Being registered says only that a policy can be made; which ones a
league plays, copies or measures against is in its config (each side's
teacher, pool and benchmark). A registered class is made with its side as its
one argument, and is named by the name it is registered under."""

from collections.abc import Callable
from typing import TypeVar

from whitechapel.core.policy import Policy
from whitechapel.core.registry import Registry
from whitechapel.core.side import Side

Maker = TypeVar("Maker", bound=Callable[..., Policy])  # a policy class, made with its side

POLICIES: Registry[tuple[str, str], Callable[..., Policy]] = Registry("policy")  # by (side value, name)
_NAMES: dict[Callable[..., Policy], str] = {}  # each registered class's name (core/scripted_policy.py reads it)


def registerPolicy(side: Side, name: str) -> Callable[[Maker], Maker]:
    """A class decorator: the class plays `side` under `name`. A name taken on
    that side is an error, and so is a second name for one class."""

    def register(cls: Maker) -> Maker:
        if _NAMES.get(cls, name) != name:
            raise ValueError(f"{cls} is registered as {_NAMES[cls]!r}: one policy, one name")
        POLICIES.register((side.value, name))(cls)
        _NAMES[cls] = name
        return cls

    return register


def registeredPolicy(side: Side, name: str) -> Policy:
    """The policy registered for `side` under `name`, made for that side."""
    if name not in registeredNames(side):
        known = ", ".join(registeredNames(side)) or "none"
        raise ValueError(f"no {side.value} policy {name!r}; the registered ones are {known}, or give a checkpoint .pt")
    return POLICIES.get((side.value, name))(side)


def registeredName(cls: Callable[..., Policy]) -> str | None:
    """The name a policy class is registered under; None if it isn't."""
    return _NAMES.get(cls)


def registeredNames(side: Side) -> list[str]:
    """The names registered for `side`, sorted."""
    return sorted(name for value, name in POLICIES.registeredKeys() if value == side.value)
