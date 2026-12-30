"""The oracles of every game: a seat's perfect player, by side.

An oracle measures how far an agent is from the best play there is; it never
trains one. It is kept apart from the scripted policies (core/policy_registry.py)
for that reason: every teacher, opponent, pool and benchmark member is made
from `POLICIES` (agents/make_policy.py), so no config can name an oracle, and
only the oracle's measurement (train/oracle/) asks this registry. A game's oracle
class registers itself for each seat it plays, one oracle a seat:

    @ORACLES.register(Side.red, "solver")
    @ORACLES.register(Side.yellow, "solver")
    class SolverOracle(ScriptedPolicy[ConnectFourEnv]): ...

    oracle = ORACLES.oracle(Side.yellow)  # None: the seat has none

A package names the module that registers its oracles in the "thoth.oracles"
entry points (core/registry.py)."""

from collections.abc import Callable
from typing import TypeVar

from thoth.core.policy import Policy
from thoth.core.side import Side
from thoth.core.side_registry import SideRegistry

OracleClass = TypeVar("OracleClass", bound=Callable[..., Policy])  # made with its side

ORACLES_GROUP = "thoth.oracles"


class OracleRegistry(SideRegistry[Callable[..., Policy]]):
    """The oracles, each under its side's value and its name (core/side_registry.py),
    at most one a seat: an agent's measurement never has to choose between two."""

    def __init__(self):
        super().__init__("oracle", ORACLES_GROUP)
        self._seats: set[str] = set()

    def register(self, side: Side, name: str) -> Callable[[OracleClass], OracleClass]:
        """A class decorator: the class is `side`'s oracle, under `name`. A seat
        with an oracle already is an error, and so is a second name for one class."""

        def register(cls: OracleClass) -> OracleClass:
            if side.value in self._seats:
                raise ValueError(f"{side.value} has an oracle already: one oracle a seat")
            self.addNamed(side, name, cls)
            self._seats.add(side.value)
            return cls

        return register

    def oracle(self, side: Side) -> Policy | None:
        """The seat's oracle, made for it; None if the seat has none."""
        names = self.names(side)
        return self.lookup(side, names[0])(side) if names else None

    def nameFor(self, side: Side) -> str | None:
        """The name of the seat's oracle; None if the seat has none."""
        names = self.names(side)
        return names[0] if names else None


ORACLES = OracleRegistry()
