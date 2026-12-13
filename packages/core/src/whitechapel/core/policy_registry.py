"""The scripted policies of every game, by side and name (doc/rl-review.md R6.2).

A game's policy class registers itself with a decorator, once per side it can
play, and is then made by name: a config file or a flag names it, and
`agents.makePolicy` makes it (a checkpoint, a `.pt`, is loaded instead):

    @registerPolicy(Side.police, "heuristic")
    class HeuristicPolice(Policy): ...

    @registerPolicy(Side.jack, "random")
    @registerPolicy(Side.police, "random")
    class RandomPolicy(Policy): ...

The registry is global and fills as each game's policies are imported: a game's
package imports them, so loading the game registers them. Being registered says
only that a policy can be made; which ones a league plays, copies or measures
against is in its config (each side's teacher, pool and benchmark). A registered
class is made with its side as its one argument."""

from collections.abc import Callable
from typing import TypeVar

from whitechapel.core.policy import Policy
from whitechapel.core.side import Side

Maker = TypeVar("Maker", bound=Callable[..., Policy])  # a policy class, made with its side

_POLICIES: dict[tuple[str, str], Callable[..., Policy]] = {}
_NAMES: dict[Callable[..., Policy], str] = {}  # each registered class's name (core/scripted_policy.py reads it)


def registerPolicy(side: Side, name: str) -> Callable[[Maker], Maker]:
    """A class decorator: the class plays `side` under `name`. A name taken on
    that side is an error: two policies can't answer to one name."""

    def register(cls: Maker) -> Maker:
        key = (side.value, name)
        if key in _POLICIES:
            raise ValueError(f"a {side.value} policy is already registered as {name!r}")
        if _NAMES.get(cls, name) != name:
            raise ValueError(f"{cls} is registered as {_NAMES[cls]!r}: one policy, one name")
        _POLICIES[key] = cls
        _NAMES[cls] = name
        return cls

    return register


def registeredPolicy(side: Side, name: str) -> Policy:
    """The policy registered for `side` under `name`, made for that side."""
    make = _POLICIES.get((side.value, name))
    if make is None:
        known = ", ".join(registeredNames(side)) or "none"
        raise ValueError(f"no {side.value} policy {name!r}; the registered ones are {known}, or give a checkpoint .pt")
    return make(side)


def registeredName(cls: Callable[..., Policy]) -> str | None:
    """The name a policy class is registered under; None if it isn't."""
    return _NAMES.get(cls)


def registeredNames(side: Side) -> list[str]:
    """The names registered for `side`, sorted."""
    return sorted(name for value, name in _POLICIES if value == side.value)
